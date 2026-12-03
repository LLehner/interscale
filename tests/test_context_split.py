"""The local / global split of a transformer-only model by restricted context (``evaluation.context_split``, 2026-12-03).

Pinned here:

* **the mask** -- ``restrict_to_neighbourhood`` opens a cell query's neighbours within ``n_hops`` only, closes CLS for it, gives an
  empty row its own key, leaves the CLS row and padding alone, keeps what the mask already blocked; ``context_hops`` None changes
  nothing;
* **locality, bit for bit** -- with one hop per layer a 2-layer encoder's local prediction of a cell does not move when a cell 3
  hops away changes, and moves when one 2 hops away does; the own pass moves with no other cell; with the slide mean as the centre
  (``center_qk``) the far change leaks into the local pass, with the fixed centre it does not;
* **the parts** -- full - local is the decoder applied to the embedding difference (the own-cell skip cancels), so own + near + far
  is the full prediction; every gene is read once, in the fold that hid it; no global generator is touched;
* **the dual model** -- its two heads, as ``_model_heads`` gives them;
* **InterScale's ranks** -- ``Rank Difference`` = local rank - global rank of the per-gene R², as ``calculate_gene_ranks``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from interscale.evaluation import context_split as cs
from interscale.evaluation.gene_ranking import gene_folds, hide_genes
from interscale.tl import attn_mask_diagonal, restrict_to_neighbourhood

CPU = torch.device("cpu")


def _vk():
    spec = importlib.util.spec_from_file_location("vk", Path(__file__).with_name("test_visible_keys_backends.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(vk, *, center_qk=True, skip=True):
    """The final transformer-only recipe at toy width: window + Fourier biases, centred q/k, raw own-cell skip, channel masks."""
    cfg = vk._config("dense", visible=False, center_qk=center_qk)
    params = cfg.model.global_component.parameters
    params.pe.bias = ["distance", "fourier"]
    cfg.dataset.mask_strategy = "gene"
    cfg.dataset.mask_percentage = 1.0
    cfg.dataset.mask_channel_fraction = 0.25
    if skip:
        cfg.model.decoder.own_cell_skip = True
        cfg.model.decoder.own_cell_skip_input = "raw"
    return vk._stir(vk._build(cfg)).eval()


def _graphs(vk):
    graphs = [vk._lattice(6, seed=6), vk._lattice(5, seed=5)]
    for g in graphs:
        g.mask = torch.zeros(g.num_nodes, dtype=torch.bool)
    return graphs


def _hops(graph, source):
    """Graph distance (hops) from ``source`` to every node."""
    n = int(graph.num_nodes)
    adj = [[] for _ in range(n)]
    for a, b in graph.edge_index.t().tolist():
        adj[a].append(b)
    dist = [-1] * n
    dist[source], frontier = 0, [source]
    while frontier:
        nxt = []
        for a in frontier:
            for b in adj[a]:
                if dist[b] < 0:
                    dist[b] = dist[a] + 1
                    nxt.append(b)
        frontier = nxt
    return np.asarray(dist)


def _local_pred(module, graph, receiver, fold, hops, centres):
    from torch_geometric.data import Batch

    masked = hide_genes([graph], fold)[0]
    with torch.no_grad(), cs.restricted_context(module, hops, centres):
        out = module._common_step(Batch.from_data_list([masked]), "regression", "node")
    idx = out.view.padded_node_idx.tolist()
    return out.y_pred[idx.index(receiver)].clone()


# ----------------------------------------------------------------------------------------------- the mask


def test_the_restriction_opens_the_neighbours_only_closes_cls_and_leaves_cls_row_and_padding():
    vk = _vk()
    g = vk._lattice(3, seed=0)  # 9 cells, 4-neighbour lattice
    batch = torch.zeros(9, dtype=torch.long)
    index_nodes = [list(range(9))]
    heads = 2
    base = attn_mask_diagonal(batch, index_nodes, heads, CPU)
    out = restrict_to_neighbourhood(base, g.edge_index, batch, index_nodes, heads, n_hops=1).view(1, heads, 10, 10)
    d1 = torch.zeros(9, 9, dtype=torch.bool)
    d1[g.edge_index[0], g.edge_index[1]] = True
    assert torch.equal(~out[0, 0, :9, :9], d1)  # open exactly at the 1-hop neighbours, the diagonal still blocked
    assert out[0, :, :9, 9].all()  # CLS closed for every cell query
    assert not out[0, :, 9, :].any()  # the CLS row untouched
    none = restrict_to_neighbourhood(base, g.edge_index, batch, index_nodes, heads, n_hops=0).view(1, heads, 10, 10)
    assert torch.equal(~none[0, 0, :9, :], torch.cat([torch.eye(9, dtype=torch.bool), torch.zeros(9, 1, dtype=torch.bool)], 1))


def test_padding_rows_are_untouched_and_kept_cells_are_laid_out_left_padded():
    vk = _vk()
    graphs = [vk._lattice(3, seed=0), vk._lattice(2, seed=1)]
    from torch_geometric.data import Batch

    b = Batch.from_data_list(graphs)
    index_nodes = [list(range(9)), list(range(4))]
    base = attn_mask_diagonal(b.batch, index_nodes, 1, CPU)
    out = restrict_to_neighbourhood(base, b.edge_index, b.batch, index_nodes, 1, n_hops=1)
    assert torch.equal(out[1, :5], base[1, :5])  # the second graph's five padding rows
    assert out[1, 5:9, 9].all() and not out[1, 9].any()
    assert (~out[1, 5:9, 5:9]).sum() == 8  # a 2 x 2 lattice: 4 cells, 2 neighbours each


def test_no_restriction_changes_nothing():
    from torch_geometric.data import Batch

    vk = _vk()
    module = _model(vk)
    graph = hide_genes(_graphs(vk)[:1], [0, 1])[0]
    with torch.no_grad():
        a = module._common_step(Batch.from_data_list([graph]), "regression", "node").y_pred
        with cs.restricted_context(module, None):
            b = module._common_step(Batch.from_data_list([graph]), "regression", "node").y_pred
    assert torch.equal(a, b)
    assert cs._encoder(module).context_hops is None


# ----------------------------------------------------------------------------------------------- locality


def test_the_local_pass_reads_the_two_hop_field_bit_for_bit_with_the_fixed_centre():
    vk = _vk()
    module = _model(vk)
    graphs = _graphs(vk)
    graph, receiver, fold = graphs[0], 14, [0, 1]
    dist = _hops(graph, receiver)
    centres = cs.centre_means(module, hide_genes(graphs, fold), device=CPU)
    base = _local_pred(module, graph, receiver, fold, 1, centres)
    for d, should_move in ((3, False), (4, False), (2, True), (1, True)):
        other = graph.clone()
        cell = int(np.flatnonzero(dist == d)[0])
        other.x = graph.x.clone()
        other.x[cell] += 3.0
        moved = _local_pred(module, other, receiver, fold, 1, centres)
        assert torch.equal(base, moved) != should_move, f"a cell {d} hops away: moved={not torch.equal(base, moved)}"


def test_the_slide_mean_as_centre_leaks_the_far_cell_into_the_local_pass():
    vk = _vk()
    module = _model(vk)
    graph, receiver, fold = _graphs(vk)[0], 14, [0, 1]
    far = int(np.flatnonzero(_hops(graph, receiver) == 4)[0])
    other = graph.clone()
    other.x = graph.x.clone()
    other.x[far] += 3.0
    assert not torch.equal(_local_pred(module, graph, receiver, fold, 1, None), _local_pred(module, other, receiver, fold, 1, None))


def test_the_own_pass_moves_with_no_other_cell():
    vk = _vk()
    module = _model(vk)
    graphs = _graphs(vk)
    graph, receiver, fold = graphs[0], 14, [0, 1]
    centres = cs.centre_means(module, hide_genes(graphs, fold), device=CPU)
    base = _local_pred(module, graph, receiver, fold, 0, centres)
    other = graph.clone()
    other.x = graph.x.clone()
    other.x[np.flatnonzero(_hops(graph, receiver) == 1)] += 3.0
    assert torch.equal(base, _local_pred(module, other, receiver, fold, 0, centres))
    other.x[receiver] += 3.0  # its own visible genes do move it
    assert not torch.equal(base, _local_pred(module, other, receiver, fold, 0, centres))


# ----------------------------------------------------------------------------------------------- the parts


def test_the_far_part_is_the_decoder_on_the_embedding_difference_and_every_gene_is_read_once():
    vk = _vk()
    module = _model(vk)
    graphs = _graphs(vk)
    folds = gene_folds(vk.G, 0.25, partitions=1, seed=0)
    state = torch.random.get_rng_state()
    p = cs.collect_passes(module, graphs, [f"g{k}" for k in range(vk.G)], hops=1, folds=folds, device=CPU, train_graphs=graphs)
    assert torch.equal(state, torch.random.get_rng_state())
    assert p.kind == "transformer" and np.isfinite(p.pred["full"]).all() and np.isfinite(p.true).all()
    assert sorted(np.concatenate(folds).tolist()) == list(range(vk.G)) and (p.fold_of >= 0).all()
    w = p.weight["full"]
    for gi in range(vk.G):
        f = p.fold_of[gi]
        far = (p.z["full"][f] - p.z["local"][f]) @ w[gi]
        assert np.allclose(p.pred["full"][:, gi] - p.pred["local"][:, gi], far, atol=1e-5)
    split = cs.parts(p)
    assert np.allclose(split["own"] + split["near"] + split["far"], p.pred["full"])
    shares = cs.part_shares(p)
    assert np.allclose(shares.sum(axis=1), 1.0)
    assert not np.allclose(p.pred["local"], p.pred["full"])  # the restriction does something on a stirred model


def test_the_dual_model_gives_its_two_heads():
    from torch_geometric.data import Batch

    from interscale.evaluation.masked_probing import _model_heads

    vk = _vk()
    module = _dual(vk)
    graphs = _graphs(vk)
    folds = [np.arange(vk.G // 2), np.arange(vk.G // 2, vk.G)]
    p = cs.collect_passes(module, graphs, [f"g{k}" for k in range(vk.G)], hops=1, folds=folds, device=CPU)
    assert p.kind == "dual" and set(p.pred) == {"local", "full"}
    with torch.no_grad():
        out = module._common_step(Batch.from_data_list(hide_genes(graphs[:1], folds[0])), "regression", "node")
    heads, _, _ = _model_heads(module, out)
    n = graphs[0].num_nodes
    assert np.allclose(p.pred["local"][:n, folds[0]], heads["local"].numpy()[:, folds[0]], atol=1e-6)
    assert np.allclose(p.pred["full"][:n, folds[0]], heads["global"].numpy()[:, folds[0]], atol=1e-6)
    loadings = cs.standardised_loadings(p)
    assert set(loadings) == {"local", "full"} and loadings["local"].shape == p.weight["local"].shape


def _dual(vk):
    import pandas as pd
    from anndata import AnnData

    from interscale.config import _validate
    from interscale.config.local_component_config import get_local_component_cfg
    from interscale.model.combined_model import CombinedModel

    cfg = vk._config("dense", visible=False)
    cfg.model.local_component.name = "GCN"
    cfg = get_local_component_cfg(cfg, "GCN")
    cfg.model.decoder.dual_decoder = True
    cfg.dataset.mask_strategy = "gene"
    cfg.dataset.mask_percentage = 1.0
    cfg.dataset.mask_channel_fraction = 0.25
    _validate(cfg)
    adata = AnnData(X=np.random.default_rng(0).integers(0, 10, size=(40, vk.G)).astype(np.float32))
    adata.var_names = [f"g{k}" for k in range(vk.G)]
    adata.obs["sample"] = pd.Categorical(["s1"] * 40)
    adata.obs["split"] = pd.Categorical(["train"] * 38 + ["val"] * 2)
    adata.obsm["spatial"] = np.random.default_rng(0).uniform(0, 500, (40, 2))
    CombinedModel._setup_anndata(adata=adata, layer_key=None, sample_key_list=["sample"], prediction_task="regression", view_registry=False)
    torch.manual_seed(0)
    return vk._stir(CombinedModel(adata, cfg=cfg).module).eval()


# ----------------------------------------------------------------------------------------------- InterScale's ranks


def test_the_rank_table_is_interscales_on_the_two_readings():
    from scipy.stats import rankdata

    rng = np.random.default_rng(0)
    n, genes = 200, [f"g{k}" for k in range(6)]
    true = rng.normal(size=(n, 6))
    local = true * np.array([0.9, 0.1, 0.5, 0.0, 0.7, 0.3]) + rng.normal(scale=0.5, size=(n, 6))
    full = true * np.array([0.9, 0.9, 0.6, 0.8, 0.7, 0.3]) + rng.normal(scale=0.5, size=(n, 6))
    p = cs.ContextPasses(genes=genes, pred={"local": local, "full": full}, true=true, graph=np.zeros(n, int), z={},
                         fold_of=np.zeros(6, int), weight={}, kind="dual")  # fmt: skip
    table = cs.gene_ranks(p, score="r2_raw")
    r2 = lambda a: [1 - ((true[:, k] - a[:, k]) ** 2).sum() / ((true[:, k] - true[:, k].mean()) ** 2).sum() for k in range(6)]  # noqa: E731
    assert np.allclose(table["Local Rank"], rankdata(r2(local))) and np.allclose(table["Global Rank"], rankdata(r2(full)))
    assert np.allclose(table["Rank Difference"], table["Local Rank"] - table["Global Rank"])
    assert table["Rank Difference"].idxmin() in ("g1", "g3")  # the genes the slide adds most to rank lower locally
