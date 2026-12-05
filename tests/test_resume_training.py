"""Chained jobs: a run stopped on its time budget and resumed from its last state (`optim.max_time_h`, `optim.resume`; train()).

Pinned here:
- **The budget stops at an epoch's end, min_epochs notwithstanding,** and leaves the whole training state (`<run>last.ckpt`) and the
  marker (`<run>unfinished.json`); nothing is validated, restored or saved as final.
- **A resumed run continues where the state ends:** its weights at the start of the fit are the saved ones, it trains only the epochs
  left, then removes the marker and saves the final model.
- **Off by default:** neither key set, no last state, no marker. A staged schedule and a run without `model.save` are refused.
"""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

G = 8


def _setup(tmp_path, *, n_epochs=4, max_time_h=0.0, resume=False, save=True, schedule="joint"):
    import scanpy as sc
    from anndata import AnnData

    from interscale.config import load_config
    from interscale.geome_dataloader import GraphAnnDataModule
    from interscale.model.combined_model import CombinedModel
    from interscale.tl import prepare_geome_dataset

    rng = np.random.default_rng(0)
    samples = ["s1", "s2", "s3", "s4"]
    n = 40 * len(samples)
    coords = rng.uniform(0, 100, size=(n, 2))
    latent = np.stack([np.sin(coords[:, 0] / 12), np.cos(coords[:, 1] / 9)], axis=1)
    X = np.abs(latent @ rng.normal(size=(2, G)) + rng.normal(scale=0.3, size=(n, G))).astype(np.float32) + 0.05
    adata = AnnData(X=X)
    adata.obsm["spatial"] = coords
    adata.obs["sample"] = pd.Categorical(np.repeat(samples, 40))
    adata.obs["split"] = pd.Categorical([{"s1": "train", "s2": "train", "s3": "val", "s4": "test"}[s] for s in adata.obs["sample"]])
    adata.layers["log1p_norm"] = np.log1p(adata.X)
    h5ad = tmp_path / "resume.h5ad"
    adata.write_h5ad(h5ad)
    out = tmp_path / "out"
    path = tmp_path / "resume.yaml"
    path.write_text(
        "model:\n  n_embed: 8\n  local_component:\n    name: GCN\n"
        "  global_component:\n    name: self-attn-transformer\n    parameters:\n      max_seq_len: 64\n"
        "      num_layers: 1\n      n_heads: 2\n"
        f"  decoder:\n    type: linear\n    dual_decoder: True\n  save: {str(out) + '/' if save else 'null'}\n"
        "optim:\n  loss: SCELoss\n  sce_gamma: 1.0\n  lr: 0.01\n  seed: 42\n  accelerator: cpu\n"
        f"  n_epochs: {n_epochs}\n  lr_warmup: 1\n  min_epochs: 3\n  early_stopping: False\n  schedule: {schedule}\n"
        f"  max_time_h: {max_time_h}\n  resume: {resume}\n"
        f"dataset:\n  h5ad_data: {h5ad}\n  name: resumetest\n  prediction_task: regression\n  prediction_level: node\n"
        "  layer_key: log1p_norm\n  sample_key: ['sample']\n  mask_strategy: node\n  mask_percentage: 0.3\n"
        "  batch_size: 2\n  evaluate_test: False\n  spatial_neigbors_kwargs:\n    radius: 25\n    library_key: sample\n"
    )
    cfg = load_config(str(path))
    adata = sc.read_h5ad(cfg.dataset.h5ad_data)
    CombinedModel._setup_anndata(adata=adata, prediction_task="regression", layer_key="log1p_norm", sample_key_list=["sample"], prediction_obs=None)
    model = CombinedModel(adata, cfg=cfg)
    pyg, _ = prepare_geome_dataset(adata, cfg)
    dm = GraphAnnDataModule(datas=pyg, num_workers=0, batch_size=2, mask_percentage=0.3, mask_strategy="node", learning_type="node")
    return model, dm, cfg, out


@pytest.fixture
def epochs_written(monkeypatch):
    """The epoch of every LastCheckpoint write, and the module's weights when each fit starts."""
    from interscale.train import _utils

    seen = {"epochs": [], "start": []}
    write = _utils.LastCheckpoint.on_train_epoch_end

    def record(self, trainer, pl_module):
        seen["epochs"].append(int(trainer.current_epoch))
        write(self, trainer, pl_module)

    def start(self, trainer, pl_module):
        seen["start"].append({k: v.detach().clone() for k, v in pl_module.state_dict().items()})

    monkeypatch.setattr(_utils.LastCheckpoint, "on_train_epoch_end", record)
    monkeypatch.setattr(_utils.LastCheckpoint, "on_train_start", start, raising=False)
    return seen


def test_the_budget_stops_after_an_epoch_and_a_resumed_run_finishes_the_rest(tmp_path, epochs_written):
    model, dm, cfg, out = _setup(tmp_path, n_epochs=4, max_time_h=1e-9, resume=True)
    model.train(max_epochs=cfg.optim.n_epochs, datamodule=dm, early_stopping=False, wandb_use=False)

    # stopped after epoch 0 although min_epochs is 3; the state and the marker are there, no final model
    assert epochs_written["epochs"] == [0]
    assert model.training_finished_ is False and not getattr(model, "is_trained_", False)
    last = list(out.glob("*last.ckpt"))
    markers = list(out.glob("*unfinished.json"))
    assert len(last) == 1 and len(markers) == 1
    assert json.loads(markers[0].read_text())["epochs_done"] == 1
    assert not list(out.glob("*.pt"))
    saved = torch.load(last[0], map_location="cpu", weights_only=False)
    assert int(saved["epoch"]) == 0 and saved["optimizer_states"] and saved["lr_schedulers"]

    # a new process, the same run with a budget it does not reach: it starts from the saved weights and trains epochs 1-3
    model2, dm2, cfg2, _ = _setup(tmp_path, n_epochs=4, max_time_h=10.0, resume=True)
    model2.train(max_epochs=cfg2.optim.n_epochs, datamodule=dm2, early_stopping=False, wandb_use=False)
    assert epochs_written["epochs"] == [0, 1, 2, 3]
    at_start = epochs_written["start"][1]
    for key, value in saved["state_dict"].items():
        torch.testing.assert_close(at_start[key], value, msg=f"{key} was not restored")
    assert model2.training_finished_ is True and model2.is_trained_
    assert not list(out.glob("*unfinished.json"))
    assert list(out.glob("*.pt"))
    assert int(torch.load(last[0], map_location="cpu", weights_only=False)["epoch"]) == 3


def test_off_by_default_no_state_and_no_marker(tmp_path, epochs_written):
    model, dm, cfg, out = _setup(tmp_path, n_epochs=2)
    model.train(max_epochs=cfg.optim.n_epochs, datamodule=dm, early_stopping=False, wandb_use=False)
    assert epochs_written["epochs"] == []
    assert not list(out.glob("*last.ckpt")) and not list(out.glob("*unfinished.json"))
    assert model.training_finished_ is True


def test_without_a_save_folder_it_is_refused(tmp_path):
    model, dm, cfg, _ = _setup(tmp_path, n_epochs=2, max_time_h=1.0, save=False)
    with pytest.raises(ValueError, match="model.save"):
        model.train(max_epochs=cfg.optim.n_epochs, datamodule=dm, early_stopping=False, wandb_use=False)


def test_a_staged_schedule_is_refused(tmp_path):
    model, dm, cfg, _ = _setup(tmp_path, n_epochs=4, resume=True, schedule="local_then_global")
    with pytest.raises(ValueError, match="one phase only"):
        model.train(max_epochs=cfg.optim.n_epochs, datamodule=dm, early_stopping=False, wandb_use=False)
