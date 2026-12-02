"""The own-cell skip on the dual model's global head (`model.decoder.own_cell_skip`, 2026-12-02).

Added so the dual model's transformer can be exactly the transformer-only model's (benchmark_plan.md, "B5 matched"): the global
head is ``W_g h_global + W_o x_own``, ``x_own`` what ``GlobalModule.own_cell_input`` reads (``raw``: the cell's genes, the masked
batch in training, the clean one at inference). Pinned here:

* **off / at the start** -- the option adds only ``W_o`` (zeros, no random draw), so a model starts as without it;
* **the skip** -- with ``W_o`` set, the global half moves by exactly ``W_o x_own`` of the masked batch, the local half not at all;
* **the parts** -- ``context`` and ``own_cell`` (as a GlobalModel's) sum to the global half; under the additive decoder
  ``local``, ``global`` and ``own_cell`` do;
* **no leakage** -- a hidden entry reaches neither half; a visible one reaches the global half through the skip;
* **inference** -- ``get_model_output`` adds ``W_o`` times the clean input of the kept cells;
* **the trainer** -- a dual model passes the trainer's check; a single-decoder CombinedModule still has no skip to add.
"""

import types

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from torch_geometric.data import Data

from tests.test_additive_decoder import G, E, _batch
from tests.test_additive_decoder import _cfg as _dual_cfg


def _cfg(skip=True, read="raw", additive=False):
    cfg = _dual_cfg(additive=additive, weights=(0.5, 0.5))
    cfg.model.decoder.own_cell_skip = skip
    cfg.model.decoder.own_cell_skip_input = read if skip else "embedding"
    return cfg


def _module(skip=True, read="raw", additive=False, seed=0):
    from interscale.module.combined_module import DualDecoderCombinedModule

    torch.manual_seed(seed)
    return DualDecoderCombinedModule(
        cfg=_cfg(skip, read, additive),
        n_input=G,
        n_output=G,
        n_embed=E,
        decoder_type=None,
        dropout_decoder=0.0,
        decoder_hidden_dims=[16],
        mask_percentage=0.3,
        mask_strategy="gene",
    ).eval()


def _stir(module, seed=1):
    """Every parameter nonzero (fresh decoders, norms and the zero-started W_o are degenerate)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=gen))


def _halves(out):
    n = len(out.y_pred) // 2
    return out.y_pred[:n], out.y_pred[n:]


# --------------------------------------------------------------------------- off / at the start


def test_the_option_adds_only_a_zero_weight_and_starts_as_without_it():
    plain, skip = _module(skip=False), _module(skip=True)
    extra = set(skip.state_dict()) - set(plain.state_dict())
    assert extra == {"global_module.own_skip_weight"}
    assert torch.count_nonzero(skip.state_dict()["global_module.own_skip_weight"]) == 0
    assert all(torch.equal(plain.state_dict()[k], skip.state_dict()[k]) for k in plain.state_dict())
    assert skip.own_cell_skip and not plain.own_cell_skip and skip.own_cell_skip_input == "raw"
    batch = _batch()
    with torch.no_grad():
        a, b = plain._common_step(batch, "regression", "node"), skip._common_step(batch, "regression", "node")
    assert torch.equal(a.y_pred, b.y_pred)
    assert a.parts is None  # off: nothing new is handed over


# --------------------------------------------------------------------------- the skip


def test_the_global_half_moves_by_the_skip_of_the_masked_input_and_the_local_half_not_at_all():
    module = _module()
    _stir(module)
    weight = module.global_module.own_skip_weight.detach().clone()
    batch = _batch()
    with torch.no_grad():
        on = module._common_step(batch, "regression", "node")
        module.global_module.own_skip_weight.zero_()
        off = module._common_step(batch, "regression", "node")
        masked, _, _ = module._common_step_masking(batch)
    idx = on.views[0].padded_node_idx
    expected = torch.nn.functional.linear(masked.x.float()[idx], weight)
    local_on, global_on = _halves(on)
    local_off, global_off = _halves(off)
    assert torch.equal(local_on, local_off)
    assert torch.allclose(global_on - global_off, expected, atol=1e-5)
    assert expected.abs().max() > 1e-3  # the check is not vacuous


def test_the_parts_are_named_as_a_global_models_and_sum_to_the_global_half():
    module = _module()
    _stir(module)
    with torch.no_grad():
        out = module._common_step(_batch(), "regression", "node")
    parts = out.parts["global"]
    assert set(parts) == {"context", "own_cell"}
    assert torch.allclose(parts["context"] + parts["own_cell"], _halves(out)[1], atol=1e-6)


def test_under_the_additive_decoder_local_global_and_own_cell_sum_to_the_global_half():
    module = _module(additive=True)
    _stir(module)
    with torch.no_grad():
        out = module._common_step(_batch(), "regression", "node")
    parts = out.parts["global"]
    assert set(parts) == {"local", "global", "own_cell"}
    assert torch.allclose(parts["local"] + parts["global"] + parts["own_cell"], _halves(out)[1], atol=1e-6)
    assert torch.equal(parts["local"], _halves(out)[0])


# --------------------------------------------------------------------------- no leakage


def test_a_hidden_entry_reaches_neither_half_and_a_visible_one_reaches_the_global_half():
    module = _module()
    _stir(module)
    batch = _batch()
    with torch.no_grad():
        base = module._common_step(batch, "regression", "node").y_pred
        hidden = batch.clone()
        hidden.x = torch.where(batch.gene_mask, batch.x + 5.0, batch.x)
        moved_hidden = module._common_step(hidden, "regression", "node").y_pred
        visible = batch.clone()
        visible.x = torch.where(batch.gene_mask, batch.x, batch.x + 5.0)
        moved_visible = module._common_step(visible, "regression", "node").y_pred
    assert torch.equal(base, moved_hidden)
    assert not torch.allclose(base, moved_visible, atol=1e-4)


# --------------------------------------------------------------------------- inference


def test_inference_adds_the_skip_of_the_clean_input_of_the_kept_cells(monkeypatch):
    import random

    from anndata import AnnData

    import interscale.model.combined_model as combined_model
    from interscale.model.combined_model import CombinedModel

    n, genes = 12, 4
    rng = np.random.default_rng(0)
    adata = AnnData(X=rng.integers(0, 10, size=(n, genes)).astype(np.float32))
    adata.obs["sample"] = pd.Categorical(["s1"] * n)
    adata.obs["split"] = pd.Categorical(["train"] * (n - 2) + ["val"] * 2)
    adata.obsm["spatial"] = rng.random((n, 2))
    CombinedModel._setup_anndata(
        adata=adata, layer_key=None, sample_key_list=["sample"], prediction_task="regression", view_registry=False
    )
    cfg = _cfg()
    cfg.model.global_component.parameters.max_seq_len = 8  # fewer tokens than cells: a subsample
    torch.manual_seed(0)
    model = CombinedModel(adata, cfg=cfg)
    model.module.eval()
    model.is_trained_ = True
    _stir(model.module)
    weight = model.module.global_module.own_skip_weight.detach().clone()

    graph = Data(
        x=torch.tensor(adata.X),
        edge_index=torch.tensor([list(range(n - 1)), list(range(1, n))]),
        obs_names=torch.arange(1, n + 1),
    )
    monkeypatch.setattr(combined_model, "prepare_a2d_dataset", lambda cfg: lambda adata: [[graph], None])
    monkeypatch.setattr(combined_model, "attach_positional_inputs", lambda pyg, cfg: None)
    saved = {}
    monkeypatch.setattr(model, "save_evaluation_results", lambda adata, prefix, **out: saved.update(out) or adata)

    preds = {}
    for name, w in (("on", weight), ("off", torch.zeros_like(weight))):
        with torch.no_grad():
            model.module.global_module.own_skip_weight.copy_(w)
        random.seed(0)  # the same subsample both times
        model.get_model_output(adata.copy())
        preds[name] = saved["y_pred_global_df"].to_numpy(dtype=float)

    kept = ~np.isnan(preds["on"]).any(axis=1)
    assert kept.sum() == 8
    expected = torch.nn.functional.linear(torch.tensor(adata.X)[torch.as_tensor(np.flatnonzero(kept))], weight).numpy()
    assert np.allclose(preds["on"][kept] - preds["off"][kept], expected, atol=1e-4)
    assert np.abs(expected).max() > 1e-3


def test_the_token_form_is_refused_for_a_dual_model():
    """A dual model's tokens are the GCN's output, which mixes in the neighbours: no token of the cell's own to skip."""
    with pytest.raises(ValueError, match="own_cell_skip_input raw"):
        _module(read="embedding")


# --------------------------------------------------------------------------- the trainer


def test_a_dual_model_passes_the_trainers_check_and_a_model_without_the_skip_does_not():
    from interscale.train._training import NodeMaskingTrainingPlan

    dual = types.SimpleNamespace(_cfg=_cfg(), module=_module())
    NodeMaskingTrainingPlan._refuse_unsupported_options(dual)
    none = types.SimpleNamespace(_cfg=_cfg(), module=types.SimpleNamespace())
    with pytest.raises(ValueError, match="own_cell_skip"):
        NodeMaskingTrainingPlan._refuse_unsupported_options(none)
