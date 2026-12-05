"""A local / global split of a transformer-only model, read like InterScale's dual model (``_gene_rank_analysis``,
``_gene_loadings``), 2026-12-03.

The dual model splits by module: the GCN head reads the cell's ``L``-hop neighbourhood, the transformer head the whole
slide, and InterScale ranks every gene by each head's reconstruction (``calculate_gene_ranks``: R² ranks and their
difference) and reads each head's standardised decoder loadings (``gene_loadings``). A transformer-only model has one
head, but its attention can be restricted at evaluation time, which gives it the same two readings from one set of
weights:

* ``local``: every cell query reads only the cells within ``hops`` hops of it on the dataset's graph, at every layer
  (``tl.masking.restrict_to_neighbourhood``; CLS closed as a key). An ``L``-layer encoder with one hop per layer then
  reads exactly the ``L``-hop receptive field of an ``L``-layer GCN on the same graph: the dual's local head.
* ``full``: the model as trained: the dual's global head.
* ``own``: no other cell (a query attends to its own token only): the cell alone.

Under ``attention.center_qk`` queries and keys are centred on each sequence's mean token, which would bring the whole
slide back into a restricted pass; the restricted passes centre on a fixed mean instead (``centre_means``: each layer's
sequence mean averaged over the training graphs, under the same hidden genes), so the ``local`` pass depends on the
``L``-hop neighbourhood and constants only (tested bit for bit).

Because the decoder is linear (``y = W z + b`` plus the own-cell skip, the same in every pass), the full prediction is a
sum of parts, exactly: ``own = W z_own + b + skip``, ``near = W (z_local - z_own)``, ``far = W (z_full - z_local)``. So
beyond the dual's reading (two predictions of every gene, ranked) the split is additive, which the dual's two heads
are not. Read every quantity against the untrained twin: the restricted passes are an input the model never saw (its
softmax renormalises over fewer keys), and a part's size is a fact about this model, not a test of a planted truth.

Everything is read on gene folds (each gene hidden in every cell once: the input of a channel-masked model).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

PASSES = ("full", "local", "own")


# --------------------------------------------------------------------------------------------- the restriction


def _encoder(module):
    """The one dense self-attention encoder (``TransformerNodeEncoderHook``) of ``module``; refused otherwise."""
    from interscale.module.global_modules.transformer_encoder import TransformerNodeEncoderHook

    found = [m for m in module.modules() if isinstance(m, TransformerNodeEncoderHook)]
    if len(found) != 1:
        raise ValueError(f"context_split reads a model with one transformer encoder; this one has {len(found)}.")
    enc = found[0]
    if enc.hierarchy is not None or enc.context_only != "none" or enc.attention_kind not in ("dense", "topk", "entmax", "fused"):
        raise ValueError(
            "context_split restricts the dense self-attention mask (or the fused attention's, as allowed pairs): not with the "
            f"hierarchy, the context query or attention.kind {enc.attention_kind!r}."
        )
    pooling = getattr(module, "pooling", None)
    if pooling is not None and getattr(pooling, "kind", "none") != "none":
        raise ValueError("context_split reads one token per cell: not with pooled tokens.")
    return enc


def _layers(enc) -> list:
    from interscale.module.global_modules.transformer_encoder_layer import CustomTransformerEncoderLayer

    return [m for m in enc.modules() if isinstance(m, CustomTransformerEncoderLayer)]


@contextmanager
def restricted_context(module, hops: int | None, centres: list | None = None):
    """``module``'s encoder reads only the cells within ``hops`` hops (0: none; None: unrestricted) for the block, each
    centring layer on ``centres[l]`` (``[E]``; None: the sequence mean, as trained). Everything is restored after."""
    enc = _encoder(module)
    layers = _layers(enc)
    saved = (enc.context_hops, [layer.center_mean for layer in layers])
    enc.context_hops = hops
    if centres is not None:
        centring = [layer for layer in layers if layer.center_qk]
        if len(centres) != len(centring):
            raise ValueError(f"{len(centres)} centres for {len(centring)} centring layers.")
        for layer, centre in zip(centring, centres, strict=True):
            layer.center_mean = centre
    try:
        yield
    finally:
        enc.context_hops = saved[0]
        for layer, mean in zip(layers, saved[1], strict=True):
            layer.center_mean = mean


def centre_means(module, graphs, *, device) -> list | None:
    """Per centring layer, the mean over ``graphs`` (one sequence each, unrestricted passes, the graphs' own masks) of the
    sequence mean its queries and keys are centred on; None for a model without ``center_qk``."""
    enc = _encoder(module)
    layers = [layer for layer in _layers(enc) if layer.center_qk]
    if not layers:
        return None
    for layer in layers:
        layer.record_center, layer.center_record = True, []
    try:
        with torch.no_grad():
            for graph in graphs:
                batch = _one(graph, device)
                module._common_step(batch, "regression", "node")
        return [torch.cat(layer.center_record, dim=0).mean(dim=0) for layer in layers]
    finally:
        for layer in layers:
            layer.record_center, layer.center_record = False, []


def _one(graph, device):
    from torch_geometric.data import Batch

    return Batch.from_data_list([graph]).to(device)


# --------------------------------------------------------------------------------------------- the passes


@dataclass
class ContextPasses:
    """Held-out predictions and embeddings of every pass over the graphs, each gene read in the fold that hid it.

    ``pred[name]`` ``[N, G]`` (NaN where a cell was not read); ``true`` ``[N, G]``; ``graph`` ``[N]``; ``z[name]`` ``[F, N, E]``
    the embedding the linear decoder read, per fold; ``fold_of`` ``[G]``; ``weight`` ``{name: [G, E]}`` the decoder of each
    embedding (one decoder for every pass of a transformer-only model, the head's own for a dual model); ``kind``
    ``transformer`` (passes full / local / own) or ``dual`` (local = the GCN head, full = the transformer head).
    """

    genes: list
    pred: dict
    true: np.ndarray
    graph: np.ndarray
    z: dict
    fold_of: np.ndarray
    weight: dict
    kind: str
    settings: dict = field(default_factory=dict)


def _is_dual(module) -> bool:
    from interscale.module.combined_module import DualDecoderCombinedModule

    return isinstance(module, DualDecoderCombinedModule)


def _step_rows(module, batch, dual: bool):
    """``{head: [n, G]}``, ``true``, ``entry_mask``, ``idx`` (row -> cell of the graph), ``{head: z [n, E]}`` of one step."""
    from interscale.evaluation.dimensions import _embedding_rows
    from interscale.evaluation.masked_probing import _model_heads
    from interscale.module.base._step_output import gather_tokens

    out = module._common_step(batch, "regression", "node")
    heads, y_true, entry_mask = _model_heads(module, out)
    view = out.view
    idx = view.padded_node_idx if view.padded_node_idx is not None else torch.arange(batch.num_nodes, device=batch.x.device)
    if dual:
        z = {"local": view.local_embedding[idx], "full": gather_tokens(view.global_embedding, view.src_padding_mask)}
        preds = {"local": heads["local"], "full": heads["global"]}
    else:
        z = {"full": _embedding_rows(module, out)}
        preds = {"full": heads["global"]}
    return preds, y_true, entry_mask, idx, z


def collect_passes(module, graphs, genes, *, hops: int, folds, device, train_graphs=None, centre: str = "fixed") -> ContextPasses:
    """Every pass of ``module`` over ``graphs`` (one graph per step), fold by fold of ``folds`` (gene index arrays; each fold
    hidden in every cell, ``gene_ranking.hide_genes``), kept at each fold's genes.

    A transformer-only model: the passes ``full``, ``local`` (``hops`` hops per layer) and ``own``; ``centre`` ``fixed``
    centres the restricted passes on ``centre_means`` over ``train_graphs`` under the same fold (needs them), ``sequence``
    keeps the slide mean (the leak the fixed centre removes; for comparison). A dual model: one pass, its two heads
    (``local`` = GCN head, ``full`` = transformer head). Eval mode, no gradient, no global generator touched.
    """
    from interscale.evaluation.dimensions import decoder_weights
    from interscale.evaluation.gene_ranking import hide_genes
    from interscale.evaluation.online_probes import _rng_untouched

    dual = _is_dual(module)
    if not dual:
        _encoder(module)
        if centre not in ("fixed", "sequence"):
            raise ValueError(f"centre must be 'fixed' or 'sequence', got {centre!r}.")
        if centre == "fixed" and train_graphs is None:
            raise ValueError("centre='fixed' needs train_graphs (the graphs the fixed centre is averaged over).")
    n_genes = len(genes)
    sizes = [int(g.num_nodes) for g in graphs]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    n = int(starts[-1])
    names = ("local", "full") if dual else PASSES
    pred = {name: np.full((n, n_genes), np.nan) for name in names}
    true = np.full((n, n_genes), np.nan)
    z: dict = {}
    fold_of = np.full(n_genes, -1)
    weight = (
        {"local": decoder_weights(module.local_module)[0], "full": decoder_weights(module.global_module)[0]}
        if dual
        else dict.fromkeys(PASSES, decoder_weights(module)[0])
    )
    was_training = module.training
    module.eval()
    try:
        with _rng_untouched(device), torch.no_grad():
            for f, fold in enumerate(folds):
                fold = np.asarray(fold, dtype=np.int64)
                fold_of[fold] = f
                masked = hide_genes(graphs, fold)
                centres = None
                if not dual and centre == "fixed":
                    centres = centre_means(module, hide_genes(train_graphs, fold), device=device)
                plan = [("full", None, None)] if dual else [("full", None, None), ("local", int(hops), centres), ("own", 0, centres)]
                for name, h, c in plan:
                    zs: dict = {}
                    for g, graph in enumerate(masked):
                        batch = _one(graph, device)
                        if dual:
                            preds, y_true, entry, idx, zz = _step_rows(module, batch, dual)
                        else:
                            with restricted_context(module, h, c):
                                preds, y_true, entry, idx, zz = _step_rows(module, batch, dual)
                        rows = starts[g] + idx.cpu().numpy()
                        hidden = entry.bool().cpu().numpy()
                        if not hidden[:, fold].all():
                            raise RuntimeError("a fold's gene was not hidden in every kept cell.")
                        # a dual model's step gives both heads; a transformer-only model's one head is this pass
                        for head, value in preds.items():
                            pred[head if dual else name][np.ix_(rows, fold)] = value.double().cpu().numpy()[:, fold]
                        true[np.ix_(rows, fold)] = y_true.double().cpu().numpy()[:, fold]
                        for head, value in zz.items():
                            key = head if dual else name
                            zs.setdefault(key, np.full((n, value.shape[1]), np.nan))[rows] = value.double().cpu().numpy()
                    for head, value in zs.items():
                        z.setdefault(head, []).append(value)
    finally:
        module.train(was_training)
    return ContextPasses(
        genes=[str(g) for g in genes],
        pred=pred,
        true=true,
        graph=np.repeat(np.arange(len(graphs)), sizes),
        z={k: np.stack(v) for k, v in z.items()},
        fold_of=fold_of,
        weight=weight,
        kind="dual" if dual else "transformer",
        settings={"hops": int(hops), "folds": len(folds), "centre": centre if not dual else None},
    )


# --------------------------------------------------------------------------------------------- the readings


def parts(p: ContextPasses) -> dict:
    """A transformer-only model's exact parts ``{own, near, far}`` ``[N, G]`` (they sum to ``pred['full']``)."""
    if p.kind != "transformer":
        raise ValueError("the additive parts are a transformer-only model's (a dual model's heads do not add up).")
    return {"own": p.pred["own"], "near": p.pred["local"] - p.pred["own"], "far": p.pred["full"] - p.pred["local"]}


def _per_gene(pred: np.ndarray, true: np.ndarray, graph: np.ndarray):
    """Per gene over the read cells: R² (InterScale's ``_predict_gene_r2``) and Pearson r, both within graphs pooled:
    prediction and truth centred within each graph first, so a slide's offset is not counted (graph-centred), and raw."""
    r2, r2_raw, r = [], [], []
    for gi in range(true.shape[1]):
        ok = np.isfinite(pred[:, gi]) & np.isfinite(true[:, gi])
        y, yhat, gr = true[ok, gi], pred[ok, gi], graph[ok]
        if len(y) < 3 or y.var() == 0:
            r2.append(np.nan), r2_raw.append(np.nan), r.append(np.nan)
            continue
        r2_raw.append(1.0 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        yc = y - pd.Series(y).groupby(gr).transform("mean").to_numpy()
        pc = yhat - pd.Series(yhat).groupby(gr).transform("mean").to_numpy()
        denom = (yc**2).sum()
        r2.append(1.0 - ((yc - pc) ** 2).sum() / denom if denom > 0 else np.nan)
        r.append(float(np.corrcoef(yc, pc)[0, 1]) if pc.std() > 0 and yc.std() > 0 else np.nan)
    return np.asarray(r2), np.asarray(r2_raw), np.asarray(r)


def gene_ranks(p: ContextPasses, *, score: str = "r2") -> pd.DataFrame:
    """InterScale's ``calculate_gene_ranks`` on the two readings: per gene the score of ``local`` and ``full`` (``score``:
    ``r2`` within graphs, ``r2_raw`` = InterScale's own, ``r``), ranked (``rankdata``, average: rank 1 = the worst predicted),
    ``Rank Difference`` = local rank - global rank and ``Avg Rank``, the columns of InterScale's table, so its plot
    (``interscale.pl.gene_ranks``) draws this one. Mind the sign: negative = the local reading ranks the gene LOWER than the
    full one (it gains from the rest of the slide), positive = it ranks higher locally. InterScale's ``calculate_gene_ranks``
    and ``pl.gene_ranks`` print / colour the smallest differences as "local-driven", which with ``rankdata``'s order are the
    genes the local head predicts worst relative to the global one (upstream at 5f87a57; flagged 2026-12-03).
    A transformer-only model adds ``own`` and each part's variance share (``parts``)."""
    from scipy.stats import rankdata

    table = pd.DataFrame(index=pd.Index(p.genes, name="gene"))
    for name in p.pred:
        r2, r2_raw, r = _per_gene(p.pred[name], p.true, p.graph)
        table[f"{name}_r2"], table[f"{name}_r2_raw"], table[f"{name}_r"] = r2, r2_raw, r
    col_l, col_g = f"local_{score}", f"full_{score}"
    table["Local Rank"] = rankdata(np.nan_to_num(table[col_l], nan=-np.inf), method="average")
    table["Global Rank"] = rankdata(np.nan_to_num(table[col_g], nan=-np.inf), method="average")
    table["Rank Difference"] = table["Local Rank"] - table["Global Rank"]
    table["Avg Rank"] = (table["Local Rank"] + table["Global Rank"]) / 2
    if p.kind == "transformer":
        table = table.join(part_shares(p))
    return table


def part_shares(p: ContextPasses) -> pd.DataFrame:
    """Per gene the share of the full prediction's variance (within graphs, over the read cells) each part carries: the
    covariance of the part with the full prediction over its variance, so the shares sum to 1 (negative: a part that
    works against the rest)."""
    split = parts(p)
    full = p.pred["full"]
    rows = {}
    for name, part in split.items():
        shares = []
        for gi in range(full.shape[1]):
            ok = np.isfinite(full[:, gi]) & np.isfinite(part[:, gi])
            f = full[ok, gi] - pd.Series(full[ok, gi]).groupby(p.graph[ok]).transform("mean").to_numpy()
            q = part[ok, gi] - pd.Series(part[ok, gi]).groupby(p.graph[ok]).transform("mean").to_numpy()
            var = (f**2).sum()
            shares.append((q * f).sum() / var if var > 0 else np.nan)
        rows[f"share_{name}"] = shares
    return pd.DataFrame(rows, index=pd.Index(p.genes, name="gene"))


def standardised_loadings(p: ContextPasses) -> dict:
    """InterScale's ``gene_loadings`` for each reading: ``S[g, k] = W[g, k] sd(z_k) / sd(x_g)``, the spreads over the read
    cells of the fold that hid gene ``g``. A transformer-only model: ``local`` (z_local, as the dual's local head), ``far``
    (z_full - z_local: what the rest of the slide adds, through the same decoder), ``full``; a dual model: ``local`` (its
    GCN head) and ``full`` (its transformer head). ``{name: [G, E]}``."""
    if p.kind == "transformer":
        embeddings = {"local": p.z["local"], "far": p.z["full"] - p.z["local"], "full": p.z["full"]}
    else:
        embeddings = {"local": p.z["local"], "full": p.z["full"]}
    out = {}
    for name, z in embeddings.items():
        w = p.weight["full" if name == "far" else name]
        s = np.zeros_like(w)
        for gi in range(len(p.genes)):
            f = p.fold_of[gi]
            rows = np.isfinite(p.true[:, gi]) & np.isfinite(z[f]).all(axis=1)
            sd_x = np.nanstd(p.true[rows, gi])
            if sd_x > 0:
                s[gi] = w[gi] * z[f][rows].std(axis=0) / sd_x
        out[name] = s
    return out
