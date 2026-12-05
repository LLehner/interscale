# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

InterScale is a Python package for multi-scale cell interaction analysis in spatial transcriptomics data. It combines a local, graph-based component (cell-neighborhood scale) with a global, transformer-based component (whole-sample scale) into a single trainable model. It is built on top of `geome`/PyTorch Geometric, AnnData, scanpy/squidpy, `scvi-tools` (for AnnData registration/data management), and `lightning`/`pytorch_lightning` for training.

For the scientific motivation, model design rationale, and terminology behind this architecture (from the InterScale preprint — Drummer, Jiménez et al., bioRxiv 2026), see [`.claude/background.md`](.claude/background.md). Read it before working on model/module architecture, loss functions, or the interpretability/evaluation pipeline — it explains _why_ the local/global split and dual-decoder design exist, not just what the code does.

The three-week roadmap (2026-10-19 to 2026-11-08) is in [`.claude/roadmap.md`](.claude/roadmap.md):
the project's goals (disease-specific interactions, how cell-type driven attention is, masking
strategies, complexity vs tissue coverage, disentangling local and global, NicheNet priors) and the
known problems of the global model, as tracks with a schedule and decision points. The designs stay
in the plan files below. Read it before starting work on any of its tracks, and update its status
table in the same commit as the work it describes.

What each test showed -- what worked and what does not -- is logged in [`.claude/notes.md`](.claude/notes.md).
It is append-only: after reading a new test, add a dated entry at the end with a short title saying what the
test was about, then its **What worked** and **What doesn't work** points; never overwrite or edit an earlier
entry (a correction is a new entry).

The noise ceiling, the model-free band fields (CosMx, synth_spot, legnini) and what they mean for the global model are in
[`.claude/ceiling_plan.md`](.claude/ceiling_plan.md) (status table, results of each run, item 4: conditional reading). Read it before
interpreting any CosMx score against the k-NN smoothers.

Which model the global component should be, from the cell-cell communication papers (AMICI, GITIII, Steamboat, CellNEST,
TERRA, scDIVA, ...) and SAFFRON, is in [`.claude/ccc_model_plan.md`](.claude/ccc_model_plan.md) (2026-11-21): verdicts per
idea, the interaction read-out (receiver-aware query, null key, output additive in senders), new evaluations (SAE probes
against known spatial variables, semi-synthetic CosMx, interventions with controls) and decision rules. Read it before
touching the context query, the attention's keys, or the attribution plan's Stage M (`.claude/attribution_plan.md`).

Work on contrastive / auxiliary losses for the global component is planned in
[`.claude/contrastive_plan.md`](.claude/contrastive_plan.md). It carries the staged design, a
status table, and an invariants checklist — read it before touching `train/losses.py`,
`_trainingplans.py`, or any `_common_step`, and update its status table in the same commit as
the work it describes.

Positional encodings for the global component are planned in
[`.claude/PE_plan.md`](.claude/PE_plan.md), with the same staged layout, status table and
invariants. Read it before touching the transformer's input path (`common_step_local_to_global`,
`pad_batch`, the attention mask), and update its status table in the same commit as the work it
describes.

Alternative attention mechanisms (Performer, Exphormer-style sparse attention, entmax and top-k
normalisers, an expression-similarity bias, global tokens) are planned in
[`.claude/attention_plan.md`](.claude/attention_plan.md), with the same layout. Read it
before touching the attention layers (`transformer_encoder_layer.py`, `transformer_utils.py`), the
per-batch attention inputs of `common_step_local_to_global`, or the bias forms, and update its
status table in the same commit as the work it describes.

Why the global component struggles to learn, and the experiments that separate the causes
(global model alone, other local embeddings, separate training of local and global), are planned in
[`.claude/global_plan.md`](.claude/global_plan.md), with the same layout. Read it before touching
`GlobalModel`'s input, the local modules' embeddings, the dual decoder's loss weighting or the
training loop, and update its status table in the same commit as the work it describes.

How to separate the local and the global component -- the decoder structure of the dual model
(a context-only global embedding, different targets per head, one prediction from two parts) and
losses on the embeddings -- is proposed in [`.claude/decoder_plan.md`](.claude/decoder_plan.md),
with the same layout. Read it before touching the decoders, `DualDecoderCombinedModule` or the
per-head losses, and update its status table in the same commit as the work it describes.

Hierarchical coarse-to-fine attention for the global component (a cluster hierarchy per slide, each level's attention
steered by the level above, routed key sets for whole CosMx sections) is planned in
[`.claude/hierarchical_attention_plan.md`](.claude/hierarchical_attention_plan.md): the user's plan, with a status table and
how it was built on top. Read it before touching `hierarchy.py`, `hierarchical_attention.py` or the hierarchy's path through
`common_step_local_to_global`, and update its status table in the same commit as the work it describes.

Three plans written 2026-10-29 for the focus until Tuesday 3 November (roadmap.md, the section after the status table), each with a
status table: [`.claude/masking_plan.md`](.claude/masking_plan.md) (hidden vs visible scores, randomized vs pre-selected gene sets,
Moran's I gene sets, niches as a mask unit; read it before touching `tl/masking.py` or the masking keys),
[`.claude/lung_plan.md`](.claude/lung_plan.md) (the lung fibrosis data with niches, compared with the other tools), and
[`.claude/interaction_readout_plan.md`](.claude/interaction_readout_plan.md) (a brief for a separate session: integrated gradients
downstream, uncluttered sender-receiver figures, flow without cell types).

## Common commands

This project uses `hatch` as the primary project manager (also works with `uv` or `pip`; see `docs/installation.md`).

```bash
# Install dev dependencies (uv)
uv sync --all-extras

# Install dev dependencies (pip)
pip install -e ".[dev,test,doc]"

# Run the full test suite
hatch test            # or: uv run pytest
hatch test --all      # across the full Python version matrix

# Run a single test file / test
uv run pytest tests/test_package.py
uv run pytest tests/test_package.py::test_import

# Lint / format (ruff + biome are also run via pre-commit)
uv run ruff check .
uv run ruff format .
pre-commit run --all-files

# Build docs
hatch run docs:build
hatch run docs:open
```

Training entrypoints are run as scripts, not via a CLI command:

```bash
python src/interscale/main.py --cfg config_files/legnini_example.yaml --model_type CombinedModel
python src/interscale/main_sweep.py --cfg <cfg.yaml> --sweep_cfg <sweep.yaml> --model_type CombinedModel --sweep_goal hyperparmeter
```

`--model_type` is one of `LocalModel`, `GlobalModel`, `CombinedModel`. `main_sweep.py` additionally requires `wandb` and a sweep config with `sweep_goal` in `{robustness, segmentation, hyperparmeter, loss}`.

Ruff config lives in `pyproject.toml` (`[tool.ruff]`): line length 120, numpy docstring convention, many rules relaxed for legacy code (see `lint.ignore`). Tests are exempt from docstring rules (`D`).

## Architecture

### Config-driven design (yacs)

Everything is driven by a single `yacs` `CfgNode` (`cfg`), built via `interscale.config.load_config(cfg_path)`:
- `get_cfg_defaults()` assembles defaults from `config/{wandb,model,optim,dataset}_config.py`.
- `load_config` additionally loads component-specific defaults based on `cfg.model.local_component.name` / `cfg.model.global_component.name` (from `local_component_config.py` / `global_component_config.py`) _before_ merging the user's YAML file, then freezes the config.
- User-facing YAML files (see `config_files/legnini_example.yaml`) only need to override values relevant to their run — everything else falls back to defaults.
- The `cfg` object is threaded through nearly every layer (model, module, dataloader, geome dataset prep) rather than passed as individual kwargs.

### Model hierarchy (`interscale.model`)

`BaseModel` (`model/base/_base_model.py`) mimics the `scvi-tools` model API pattern:
- Uses an `scvi.data.AnnDataManager` (registered via `_setup_anndata`/`register_fields`) to validate and access fields on the `AnnData` object (expression layer, sample/library keys, prediction obs, split key). This is why models require `ModelClass._setup_anndata(...)` to be called before instantiation — it registers the manager keyed by an AnnData UUID stored in `adata.uns`.
- `prediction_task` is `"classification"` or `"regression"`; `prediction_level` is `"node"` or `"graph"` — these gate a lot of branching throughout the codebase (loss selection, decoder output shape, evaluation output storage).
- `save`/`load` persist only the module `state_dict`, with filenames derived from `tl.utils.get_model_filename_prefix(cfg, local_component, global_component)`. `load` includes legacy state-dict key remapping (`global_module.module.` → `global_module.`, stripped `module.` prefixes, and `tl.utils.detect_and_remap_state_dict_keys`) to stay compatible with older/wandb-saved checkpoints.

Three concrete models subclass `BaseModel`, differing in which components they instantiate and which module class they wrap:
- `LocalModel` — local (graph) component only.
- `GlobalModel` — global (transformer) component only.
- `CombinedModel` — both; wraps either `CombinedModule` or `DualDecoderCombinedModule` (when `cfg.model.decoder.dual_decoder` is `True`, both local and global components get their own decoder instead of sharing one).

`LocalModule.from_config` / `GlobalModule.from_config` (`module/base/`) look up `cfg.model.local_component.name` / `cfg.model.global_component.name` and instantiate the matching module class (`"GCN"`, `"GIN"`, `"SCVI"`; `"self-attn-transformer"`) — adding a new local/global component means adding a branch there plus a corresponding config file. `GlobalModule.from_config` requires `local_mask_hops`: the combined modules pass their local module's `receptive_field_hops` (one hop per message-passing layer) and `GlobalModel` passes 0, so the long-range mask always covers exactly what the local component mixed. The config only switches the mask on or off (`long_range_attention`). (`BaseModel._register_local_component` is dead code.)

### Pooled tokens (`module/global_modules/pooling.py`)

`model.global_component.parameters.pooling` (default `kind: none`, the per-cell model, no extra state)
makes the transformer run on patches of cells (`.claude/roadmap.md`, T1b). `GlobalModule.step(batch_masked,
cell_tokens)` is the one place that does the input step and the transformer: unpooled it is
`common_step_local_to_global` + `forward`; pooled it builds the patch tokens (`PatchPooling.plan` / `pool`),
runs the same two calls on a `PooledBatch` (the patches as nodes: centroids, graph index, no edges), and
hands every cell its patch's output in the per-cell layout (`cell_layout`: left-padded, CLS last, cells in
batch order, `index_nodes` = every cell). Everything outside it -- decoders, loss, `padded_node_idx`,
probes, the receptive field -- therefore reads one row per cell, pooled or not. Invariants:

- **A patch token holds visible cells only.** Cells hidden whole (`GlobalModule.wholly_hidden`: the node
  mask, or a fully hidden row under gene masking) weigh 0; a patch with none gets one learned token. The
  grid depends on positions alone, so a hidden value cannot decide a cell's patch; any other assignment
  (`ASSIGNMENTS`) must read visible entries only. The one deliberate exception is `kind: label` (niche patches,
  below): the label is an annotation computed from expression, so it is an annotation arm, never the default.
- **`max_seq_len` bounds patches, not cells** (`PatchPooling.plan` raises when a slide has more patches).
- **Not available pooled:** the long-range mask, Laplacian/random-walk node encodings, spectral and expression
  biases, Exphormer, the attention-entropy loss (the validator says so), and every readout that indexes
  attention by cell (`evaluate()`, `attention_by_query`, `attention_diagnostics`, the rollout of `patch_flow`).
  Head scores, probes, `receptive_field`, `response_influence` and the influence flow work.

### Niche patches (`tl/niches.py`; `.claude/lung_plan.md` L2-L3, `.claude/masking_plan.md` M3)

A patch is one connected piece of a categorical label (a niche) on the slide's own graph (`edge_index`): the components left once
every edge between two labels is cut, so two places of one niche are two patches. `min_cells` merges smaller patches into the
neighbour they share most edges with (a merged patch can hold two labels), `max_cells` cuts larger ones into kdtree pieces; an
unlabelled cell (NaN) is a label of its own. Three options read them: the hierarchy's top level (`hierarchy.top_level.mode:
obs_label`, `obs_key`, `split_by_space` none / components / kdtree), pooled tokens (`pooling.kind: label`, `label_key`,
`min_cells`, `max_cells`) and the mask unit (`dataset.mask_block_kind: label`, `mask_block_label_key`, `mask_block_max_cells`).
Invariants:

- **The label reaches the graphs through `dataset.extra_obs_keys`** (one-hot), resolved by `geome_utils.label_attribute` (a named
  role such as `celltype_key` arrives under the role's name); `niche_codes` reads it back. The validators refuse a column that
  does not arrive.
- **It is an annotation arm.** A niche label is computed from expression, hidden cells included, so it breaks "positions alone"
  (the hierarchy, the grid, discs): a hidden cell's patch says something about it. Read every such arm as an upper bound.
- **Routed hierarchies need `split_by_space: kdtree`.** Routing gives each parent `cap_per_query // (widest parent's children)`
  candidate parents: one large niche patch on top starves every query of the slide (the layer warns). `kdtree` cuts patches to the
  first level's size, `min_cells` keeps level 0 (dense) small.
- **The disc draw is unchanged.** Niche blocks share the discs' loop (`tl.masking._draw_blocks`); a disc run draws the same random
  numbers as before, and a niche block takes no radius.

### Module hierarchy (`interscale.module`)

Mirrors the model hierarchy at the `pytorch_lightning`/`LightningModule` level:
- `BaseModule` (`module/base/_base_module.py`) owns the decoder (`interscale.nn`: `LinearDecoder`, `LinearLSEDecoder`, `NonLinearDecoder`, or `None` when a wrapping combined module owns decoding), and shared masking logic (`tl.masking.apply_mask`, via `_common_step_masking`) used for self-supervised/robustness training. `_common_step_masking` returns `(batch_masked, mask_idx, entry_mask)`; every `_common_step` returns `(local_emb, global_emb, y_pred, y_true, attn, entry_mask)`, and `entry_mask` is what restricts the loss and metrics under gene masking.
- `module/local_modules/` — local (graph) encoders: `GCN`, `GIN`, `Precomputed` (precomputed embeddings), `SCVI` (SCVI-based encoder).
- `module/global_modules/` — transformer-based global encoder (`TransformerNodeEncoderHook`) plus supporting transformer encoder/layer/utils, encoding whole-sample (long-range) context across cells.
- `module/combined_module/` — `CombinedModule` and `DualDecoderCombinedModule` compose a local module + global module sequentially: local embeddings feed into the global (transformer) component, and predictions/attention/CLS tokens are extracted from there (see `CombinedModel.get_model_output` in `model/combined_model.py` for the full inference/evaluation flow, including how attention matrices and horizontal/vertical CLS tokens are extracted and padded to `max_seq_len`).

### Data pipeline: AnnData → PyG graphs

`interscale.tl.geome_utils.prepare_geome_dataset` / `prepare_a2d_dataset` bridge AnnData and PyTorch Geometric using `geome`:
- Iterates per-sample/library (`cfg.dataset.sample_key`), builds a spatial neighbor graph per sample (`squidpy`-style `spatial_neigbors_kwargs`, converted to an edge index via `geome.transforms.AddEdgeIndex`), and yields one PyG `Data` object per sample.
- Splits data by `cfg.dataset.split_key` (an `adata.obs` column that must contain `train`/`val`, optionally `test`) — this must exist in the AnnData before calling `prepare_geome_dataset`.
- Handles both classification (one-hot encodes `prediction_obs`) and regression prediction tasks, and optionally attaches precomputed embeddings (`cfg.model.global_component.parameters.type_gex_embedding == "Precomputed"`) from `adata.obsm`.
- `interscale.geome_dataloader.GraphAnnDataModule` wraps the resulting `list[Data]` splits into a `LightningDataModule`. For node-level learning it corrupts the reconstruction input for each dataloader construction (redrawn every epoch by `NodeMaskResampleCallback`) — this is the masking scheme used for self-supervised node reconstruction/robustness experiments referenced in `config_files/legnini_example.yaml`'s `pct_mask_nodes` and `dataset.segmentation_robustness`.

### Masking (`tl/masking.py`)

Two config axes, both under `cfg.dataset`, plus optional spatial blocks. Read the module docstring of `tl/masking.py` before changing any of them.

| key | values | meaning |
| --- | --- | --- |
| `mask_strategy` | `node` (default) / `gene` | Granularity. `node` blanks whole cells (`data.mask` `[N]`) and scores all G genes of them. `gene` blanks individual `(cell, gene)` entries (`data.gene_mask` `[N, G]`, every cell a target) and scores **only those entries**. |
| `mask_percentage` | float | The Bernoulli rate, per cell under `node` and per entry under `gene` — one key, because the strategy already says what a unit is. Not comparable across strategies at equal values. `_validate_masking` rejects a regression config with a rate outside (0, 1], except 0 under `node` with spatial blocks. |
| `model.global_component.parameters.precomputed_mask_fill` | `learned` (default) / `minus_one` | Only with `type_gex_embedding: Precomputed` (embeddings from `obsm`): a hidden cell's whole embedding is replaced by this fill, since masking only touches `x` and the embedding was made from the expression being reconstructed. Gene masking is refused with `Precomputed`. Any constant fill leaves the transformer's input LayerNorm as its bias (`.claude/global_plan.md`, Stage A). |
| `mask_genes` | list of gene names or `var` selectors (`"role=response"`) | Programme masking, `gene` strategy only: hide exactly this gene set in the selected cells and nothing else. `mask_percentage` is then the share of cells (1.0: every cell), and discs select cells for it. Resolved on `adata.var` by `geome_dataloader.gene_set_mask_kwargs`; checkpoint tag `gs<rate>-<selectors>`. Hidden in every cell, a programme can only be predicted from its drivers (`.claude/global_plan.md`, programme masking). |
| `mask_channel_fraction` | float in (0, 1), 0 = off | Channel masking, `gene` strategy only: the label-free form of programme masking. A random share of the genes (`round(fraction * G)`, `tl.masking.sample_channel_columns`, never none and never all) is hidden in every selected cell -- the same set for the whole graph, so no neighbour shows a hidden gene -- and drawn again whenever the graph's mask is redrawn: every epoch for the training graphs (`NodeMaskResampleCallback`), once at setup for validation and test. `mask_percentage` is the share of cells (1.0: every cell; a lower one warns, since the other cells show every gene), discs select cells as for `mask_genes`; not together with `mask_genes`. No cell is hidden whole (`tl.masking.hides_gene_set` is true for it and for `mask_genes`, which re-masking, the regime loss and visible-keys-only attention refuse), and a `Precomputed` embedding is refused: every gene is hidden at some step. Checkpoint tag `ch<fraction>c<cell rate>`. Default 0: no random number is drawn. |
| `mask_channel_genes` | selectors as for `mask_genes`, empty = every gene | The pool channel masking draws from (`.claude/masking_plan.md`, M1): `round(fraction * pool)` of its genes per draw, every other gene always visible (`tl.masking.sample_channel_columns(pool=)`; without a pool the draw is the old one, random number for random number). Needs `mask_channel_fraction`. Tag `-p<selectors>` after the channel tag. |
| `mask_gene_sets`, `mask_sets_per_draw` | a list of sets (each a list of selectors), int (default 1) | A pool of whole gene sets (M1): at every draw `mask_sets_per_draw` distinct sets are chosen (`sample_set_columns`, `sample_sets_mask`) and their union is hidden in every selected cell of a graph, redrawn as channels are. Not with `mask_genes` or channels; a flat list of strings is refused (it would be read as sets of characters). `hides_gene_set` is true, so the options that need cells hidden whole refuse it, as `Precomputed` does. Tag `sets<k>of<n>c<cell rate>-<sha1 of the sets>`. Empty (default): off, no random number drawn. |
| `anchor_rings` (`grid`, `r_disc_um`, `r_max_um`) | grid 0 = off | The flipped anchored-SVG task (`.claude/svg_targets_plan.md`, round 3): per graph and draw one disc of a `grid` x `grid` grid over the bounding box (`tl.masking.anchor_grid_discs`, the rule of the bridge script `slurm/November/svg_targets.py`) is the sender region, every gene visible; `mask_genes` (the SVG targets, `svg_role=target`) is hidden in its ring cells (beyond the disc, up to `r_max_um` from its edge). The draw also sets `Data.key_mask` (the disc's cells): a batch carrying `key_mask` lets only those cells be keys, in training and evaluation (the `visible_keys_only` path; dense, fused, read-out; CLS open). Needs gene strategy, `mask_genes`, rate 1.0, no discs; refused with the hierarchy or pooling (they do not read `key_mask`). Readouts: `evaluation/anchored.py` (every intervention per donor scheme: `any`, or donors of the disc cell's own label, e.g. region, as a beyond-label control; sender groups replaced whole and with one member kept, `sufficiency`; `rank_tables` = the model's sender / responder / pair / group rankings, local vs global by ring; `batch_size` copies per pass, equal to one at a time, tested). Tag `ar<grid>-<r_disc>-<r_max>`. |
| `model.global_component.parameters.remask` | `none` (default) / `hidden` | Re-masking before the transformer (`GlobalModule.remask_tokens`, called by `step`): every cell hidden whole hands the transformer one learned token instead of the local component's token, which mixed in its visible neighbours. Combined models only (a `GlobalModel` refuses it), with cell masking or discs; refused with `mask_genes` (no cell is hidden whole), random entries alone, or pooling. Checkpoint tag `rmk-hidden`. |
| `mask_block_radius_um`, `mask_block_fraction` | float, float | Spatial blocks on top of either strategy (default fraction 0: off, no random draws): whole cells in discs of the radius until the fraction of each graph is covered — masked cells under `node`, whole masked rows under `gene`. A disc wider than the local reach cannot be filled in from neighbours (`.claude/attention_plan.md`, lever 3). |
| `mask_block_kind`, `mask_block_label_key`, `mask_block_max_cells` | `disc` (default) / `label`, obs column, int (0) | What a block is (`.claude/masking_plan.md`, M3): `label` hides whole niche patches (`tl/niches.py`; the column in `extra_obs_keys`) drawn by the discs' loop (`sample_unit_mask`), no radius; `max_cells` > 0 cuts larger patches into kdtree pieces. The evaluation draws them with `masked_probing.draw_masks(label=, max_cells=)`. Tag `blklab-<key>[-mx<max>]f<fraction>`. |

Masked positions are always filled with `tl.masking.MASK_VALUE`, which is **-1** and is not
configurable. Two things are easy to get wrong here:

- **The strategy is passed explicitly, never inferred.** `apply_mask` and `_process_batch_for_metrics` both take/consult `mask_strategy` rather than checking whether a `gene_mask` attribute exists, so a stale mask on a reused `Data` object cannot turn a cell-masking run into a gene-masking one. That is why the dataloader has no clear-the-attribute helper.
- **The loss must be restricted to the masked entries under `gene`.** That is what `entry_mask` threads through `_common_step` → `TrainingPlan._regression_metrics` → `tl.masking.masked_loss`, and metrics go through `train._trainingplans.masked_regression_metrics` (same metric _names_, computed over masked entries only, verified against torchmetrics in `tests/test_gene_masking.py`). Without it the unmasked entries — which were handed to the model as input — make the objective the identity map. **Metric names are shared but the entry sets differ, so a `val_r2` from a `node` run and one from a `gene` run are not comparable as absolute numbers.**
- **`MASK_VALUE` must stay outside the layer's range; do not set it back to 0.** ~62% of legnini23's `log1p_norm` entries are already exactly 0 (and 648 cells are all-zero), so a zero fill makes a masked position indistinguishable from a real measurement — under `gene` the corruption becomes invisible and the model cannot tell which entries it is being asked for. Cell masking was less exposed because an all-zero _row_ is still mostly a pattern. Measured at gene rate 0.25 over 3 seeds: fill 0 gave `val_concordance_corr` 0.0696 ±0.0113, fill -1 gave 0.0799 ±0.0046 — better on every seed and with 2.5× less run-to-run spread, below the cell-masking baseline's own CV. A learnable per-gene `[MASK]` token (GraphMAE's design) was tried and tied with the fixed -1 to three decimals — it drifts only ~0.02–0.035 from any init — so it was removed rather than kept as an option.

The registered ablation pairs are `<dataset>/node_reg` (cell) vs `<dataset>/node_reg_genemask` (gene) — note each carries its own `dataset.name` so the two arms do not share a checkpoint prefix. `config_files/sweeps/mask_granularity_legnini.yaml` runs the granularity/rate grid.

### Training on crops (`dataset.crop`; `tl/crops.py`; roadmap Tier 3, K18)

With `dataset.crop.size_um` > 0 every training graph hands the trainer `per_graph` random crops per epoch (`CropDataset`): a square
or disc (`shape`) of `size_um` µm around a cell drawn uniformly, cut out with `Data.subgraph` (every per-cell attribute sliced, edges
among the kept cells renumbered, per-graph ones kept); a window under `min_cells` is drawn again. Validation and test stay whole
sections (roadmap decision 12). `crop_kwargs(cfg)` converts µm and seeds; every entrypoint passes it. Invariants:

- **The masks are the section's.** A crop slices the training graph's current `mask` / `gene_mask` (discs included), redrawn in place
  every epoch as before; it draws none of its own. Precomputed encodings (LapPE, RWPE, spectral, `density_radius`) keep the section's values.
- **Positions alone choose a crop**, and **its own randomness**: a private generator in the main process (seeded from `optim.seed`, never
  restarted), in a loader worker one seeded from the worker's per-epoch seed and the item -- so crops are new every epoch whatever the
  order of Lightning's hooks (the epoch's iterator exists before `on_train_epoch_start`). Off: nothing drawn.
- **Per-sequence quantities differ between training and inference:** `center_qk` centres on the crop's mean token, `pe.center_coords` on its
  centroid, CLS reads the crop, grid patches start at its corner, a hierarchy is built per crop (the cache is an LRU of 256). The
  validator warns; compare against a run without crops.

### Staged training (`train/_schedule.py`)

`optim.schedule` splits a run into phases (`.claude/global_plan.md`, Stage C): `joint` (default,
one phase, unchanged), `local_then_global`, `local_then_global_ft`, `alternating`,
`alternating_coupled`, or `custom` (`optim.schedule_phases`). Each phase can freeze components
(`frozen`) and weight the dual decoder's two losses (`loss_weights`). `optim.loss_weights`
(default 0.5 / 0.5 = the old mean of both heads) and `optim.frozen` apply to a joint run.

- **The config key is `frozen`, not `freeze`:** a yacs `CfgNode` has a `freeze()` method, so
  `cfg.optim.freeze` would return the method.
- **`train()` runs the phases in one process,** with the weights carrying over. Only the last phase
  checkpoints and saves, and all phases log to one W&B run with a continuing step.
- **Each phase's end is recorded** (`model.phase_summaries_`, and the W&B summary as
  `schedule/phase<k>_<metric>`): `drift_<component>`, the relative change of that component's
  weights (0 when frozen), and the phase's last validation losses.

### Chained jobs (`optim.max_time_h`, `optim.resume`; `train._utils.LastCheckpoint`, `TimeBudget`)

For a run longer than one cluster job (whole vannan samples, 2026-12-05). `max_time_h` > 0 stops the training at the end of the first
epoch past that many hours -- `min_epochs` notwithstanding -- and leaves `<model.save>/<run name>last.ckpt` (the whole training state,
written after every epoch's validation) and `<run name>unfinished.json`; nothing is restored, validated, tested or saved as final.
`resume` continues from that file when it exists (`trainer.fit(ckpt_path=...)`, reseeded with `seed + 1000 * (epochs done + 1)` so the
masks do not replay), and the run that reaches its last epoch removes the marker and does everything a run does at its end. Joint
schedule only, needs `model.save`; off (0 / False), no callback is built. Neither key enters the run name. `model.training_finished_`
says whether the call ended the run. Tested in `tests/test_resume_training.py`.

### Distance prior per head and visible keys only (`.claude/roadmap.md`, T1)

`pe.bias: [distance]` with `pe.distance.kind: scales` (`ScaledDistanceBias`) gives head `h` the window
`-strength * phi(d / l_h)` (`shape` gaussian: `phi = u²/2`, or exponential: `phi = u`) with the scales `l_h` spaced geometrically
over `[scale_min_um, scale_max_um]`. It is a prior: **not zero at step 0**, unlike every other bias (the "a bias starts at zero"
convention of the other kinds does not hold). Scales and strength are learned unless `frozen`. Dense and pair forms only (not the
Performer). With the long-range mask on, `scale_min_um` should be about the local reach. `pe.distance.scales_um` gives the windows
per head instead (one per served head; `evaluation.gene_scales.window_scales` reads them off measured length scales: quantiles of
the variable genes' `ell_um`).

**A bias for a set of heads** (`pe.bias_heads.<kind>`, a list of head indices; empty = every head; `.claude/attention_plan.md`, stage
10a). Each bias is built for the heads it serves (the scales prior deals its windows over them) and `AttentionBias.place` puts its
values into the full head axis, zero for the other heads, in every form: dense, `pairs`, `rows` (fused), `factors` (both factors
zero, so `U W^T` is exactly 0) and the hierarchy's `offset_bias`. A head no bias serves is free: content only (plus RoPE). Each
encoder carries `served_heads`; a readout of per-head parameters (the window table) must name heads by it, not by position.
Checkpoint tag `@<heads>` after the bias name, `gl<scales>` for given windows.

**Distances in local units** (`pe.distance.units: local`, `density_k`, `density_ref_um`): every distance a distance bias reads is
multiplied by the query's density factor `density_ref / r_q` (`positional_encodings.density_factor`), `r_q` the query cell's
distance to its `density_k`-th nearest cell of its graph. Invariants:
- **Positions alone.** `density_radius` is precomputed per graph (`attach_positional_inputs`, the distance spec's `precompute`),
  over every cell of the graph (also those `pad_batch` drops), from `pos`; it is a reserved field. No expression enters.
- **The query's, not the pair's.** Asymmetric by design: a window spans the same number of neighbours wherever its query sits.
  Padding (radius 0) gets factor 1; its rows are zeroed anyway. The dense, `pairs` and `rows` forms scale the query rows alike.
- **The hierarchy** reads a cluster's radius as the mean over all its cells (`level_radii`); every `offset_bias` call passes the
  query rows' radii and refuses to run without them. The export carries `radius_um`, and `hierarchy_readouts.window_rows` takes it.
- `density_ref_um` 0 is derived at model build (`resolve_density_reference`: the median radius over the data) and kept as a buffer
  (`density_ref`), so the checkpoint keeps the density its windows were trained at. Tag `-loc<k>`.

`attention.visible_keys_only` (default off) blocks, in the dense mask of `common_step_local_to_global`, every key that is a cell hidden
whole (`GlobalModule.wholly_hidden`); a hidden cell still queries, CLS stays open, a clean pass (`eval_step`) is untouched. The key
vector is laid out with `pad_like` from this call's `index_nodes` -- never a second `pad_batch` -- so it follows left padding and
subsampling. It must run *before* the bias is merged into the mask. The fused attention takes the same key vector as
`StructuredMask.hidden_keys` and blocks it in every block (`AttentionSpec.hidden_keys`); the hierarchy blocks, at every level, the
tokens that hold no visible cell (`HierarchicalContext.visible_keys_only`). The Performer, linear and Exphormer backends refuse it
(the validator names the carriers). Needs cells hidden whole (not with `mask_genes`, pooling, or gene masking without discs).
**`attention.center_qk` is the one path it leaves open:** queries and keys are centred on the mean of every cell token, the hidden
ones included (weight 1 / S), so a hidden token still reaches the others through that mean (tested). Checkpoint tag `-vk` in the
attention part.

### Exact fused attention (`attention.kind: fused`; `.claude/attention_plan.md`, stage 6)

`attention.FusedAttention` is dense softmax attention, exactly, computed by `F.scaled_dot_product_attention` a block of queries at a
time, so a sequence of ~10^5 cells (a whole CosMx section) forms no `S x S` tensor. Invariants:

- **It is the dense model.** It takes its mask as a `StructuredMask` of blocked pairs (`mask="pairs"`): without the long-range mask
  that is each cell's own key (`attn_mask_diagonal`'s diagonal), with it the k-hop pairs -- never an open diagonal. Biases come a block
  of rows at a time from `AttentionBias.rows` (`StructuredMask.bias_rows`), rows of exactly the dense bias: every bias with a pair form
  (distance in every kind, Fourier, spectral); the expression bias and the entropy loss are refused. `visible_keys_only` arrives as
  `StructuredMask.hidden_keys` and is blocked like padding in every block.
- **Read-outs** (`supports_cross`, `AttentionSpec.cross`): queries of their own (the context query's stream) read the tokens as keys
  and values, each third of the input projection on its own input, with the same blocked pairs and biases: `context_only: query`
  runs on whole sections, equal to the dense read-out in embeddings, maps and gradients and blind to the cell bit for bit (tested).
- **No block is kept.** `rows = chunk_pairs // (B * L)` queries per block (`attention.fused.chunk_pairs`, default 2^24); each block's
  additive mask is built when it runs and, in training with more than one block, rebuilt in the backward pass (non-reentrant
  `torch.utils.checkpoint`). Anything a block computes must stay inside the block function; a tensor of all blocks kept outside it is the
  `S x S` memory again. One block (synth_spot's 2,501 tokens) is plain SDPA with the whole mask.
- **Exact distances.** `rows` takes `cdist` without the matrix-product shortcut, as the dense form: at a section's global coordinates
  (tens of mm) the shortcut loses whole µm, which a 15-20 µm window turns into wrong logits.
- **Maps only when read** (`need_weights`): the explicit path, the output computed from the returned map (relevance hooks it).
- **Dropout** is SDPA's own stream: fused and dense agree at dropout 0 or in evaluation, and pair by seed in training.
- **The restricted context** (`evaluation.context_split`, `context_hops`; 2026-12-05): as allowed pairs (`tl.masking.restricted_pairs`,
  `StructuredMask.allowed` / `restricted_rows`), never `S x S`, so whole sections get the 2-hop pass; equal to the dense restriction in
  predictions and gradients, in one block and many (tested).

### Hierarchical coarse-to-fine attention (`hierarchy.kind: coarse_to_fine`; `.claude/hierarchical_attention_plan.md`)

`model.global_component.parameters.hierarchy` (default `kind: none`: nothing built) replaces every encoder layer by a
`HierarchicalEncoderLayer`: the dense layer (same projections, FFN, norms, residuals) with an attention block that pools the
cells into a per-slide cluster hierarchy (`hierarchy.py`: kdtree / random, a tree or patch top level, cached by the slide's
positions), attends densely among the coarsest clusters and CLS, then level by level with a prior from the level above
(`prior_mode`: none, soft, factorized, factorized_percell; `direction_prior`), over every token (`candidates.mode: dense`) or
the children of each parent's top-k targets and spatial neighbours (`routed`, a padded gather a block of parents at a time,
never an `S x S` tensor), and fuses each cell with its ancestors (`readout`). Invariants:

- **No `S x S` mask.** `common_step_local_to_global` returns a `HierarchicalContext` (per graph: the kept cells' positions in
  µm, which are hidden whole, the hierarchy, laid out from this call's `index_nodes`) as `GlobalInput.attention_mask`; `forward`
  hands it to the layers as `hier_context`, set and cleared around the call like `rotary`.
- **The dense model is a special case.** Prior soft, lambda 0, dense candidates and singleton clusters (`cells_per_cluster:
  [1]`) or no coarse level give the dense transformer's predictions and gradients exactly (tested), because every added
  parameter is zero or drawn from a private generator, CLS stays an open key with bias 0 at every level, and the cell level
  blocks a cell's own key. Keep all three when changing the layer.
- **Positions alone build the hierarchy; hidden cells weigh 0 in every pooled token** (a cluster with no visible cell is a
  learned token). Exploration draws only from the module's own generator. The exception is the `obs_label` top level (niche
  patches, above): an annotation arm, cached by labels and edges as well as positions.
- **Readouts.** `recording_hierarchy()` exports each layer's per-level attention (dense, or `SparseRows` when routed);
  `evaluation.hierarchy_readouts` reads hierarchical and dense models alike (sender lift, pair AUPRC, arrow angle, routing
  recall, health, fields, and the net attention flow of `evaluation.flow_maps`). Dense candidates also hand `forward` cell-level maps; routed models hand none. The exported fields
  carry per head the cell mass, the top-k targets and `window_vec_heads` (where the head's own trained position biases alone
  would read over the same keys, scaled to its cell mass: the baseline of a trained head, in place of an untrained twin), the
  planted pairs with their programmes, and with `dependence_genes` each receiver's integrated-gradients dependence
  (`receptive_field.receiver_dependence`: a query over the completeness limit is integrated again with more points).
- **`visible_keys_only`.** At every level a token with no visible cell (a cell hidden whole, a cluster of only such cells) is
  no key; CLS stays open. Under cell masking the singleton hierarchy is the dense model only with this on: off, its top level
  hands CLS the learned `pool_fill` of every hidden singleton where the dense model hands it the hidden cell's token (2-4e-2
  apart), and with `center_qk` the top level centres on a mean that holds `pool_fill` (1.8e-4 apart; notes.md 2026-10-31).
- Refused (validator): other backends or head widths, RoPE, spectral / expression biases, the long-range mask, the context
  query, `remask`, pooling, losses reading attention maps; prior none without a readout.

### Regime losses and the own-cell skip (`tl/depth.py`, `.claude/decoder_plan.md`)

`optim.regime_loss` (default `kind: none`, every run as before) gives each head of the dual decoder the hidden cells of
its regime: `near` when the nearest visible cell of the slide lies within `depth_um` (290: the 2-hop GCN's reach on
synth_spot), `deep` beyond; `local_cells` / `global_cells` name each head's regime (`near`, `deep`, `all`).
Invariants:

- **Only the loss is cut.** `DualDecoderCombinedModule` returns `StepOutput.loss_mask` (the entry mask, each half cut to
  its cells); `TrainingPlan._step` hands that to `compute_separate_losses` and keeps `entry_mask` for every metric, so
  `*_masked_*` metrics and `_log_head_sce` mean what they always did.
- **The heads are weighed, not the rows.** Under regimes the plan always uses the weighted path (`loss_weights`,
  default 0.5 / 0.5), because one mean over the stacked rows would weigh a head by its regime's cell count. A head
  with no cell in a batch gets a zero (`_head_loss`), never a NaN.
- **Depth is `tl.depth.hidden_depth`** over every cell of the slide (also those `pad_batch` left out), in the units of
  `pos`; the threshold is divided by `dataset.spatial_unit_um`. It needs cells hidden whole (cell masking or discs, not
  `mask_genes`), and `deep` needs discs wider than `depth_um`; the validator says so. A model without two heads refuses
  the option in `train()` (`_refuse_unsupported_options`).

`model.decoder.own_cell_skip` (GlobalModel; since 2026-12-02 also a dual-decoder CombinedModel's global head, with
`own_cell_skip_input: raw` only -- its tokens are the GCN's output, so it has no token of the cell's own; default off) adds the
cell's own token to its prediction around the transformer: `y = decoder(h_global) + W_o e_own` (`GlobalModule.predict(..., own_embedding=, node_idx=)`, which refuses to
run without them). `e_own` is `gex_embedding` of the *masked* batch, so no hidden entry reaches it; `W_o` starts at zero
and draws no random number. Any new caller of `predict` on such a module must pass both. The decoder type and the skip
are in the checkpoint name (`dec-<type>[-skip|-skipraw]_`; the plain linear decoder adds nothing).

### The additive decoder and the raw skip (`.claude/decoder_plan.md`, D3.1)

`model.decoder.additive` (dual decoder only; default off) makes the dual model's prediction the sum of its two decoders,
`y = W_l h_local + W_g h_global + b`. Invariants:

- **The halves.** The stacked `[2N]` output keeps its layout: the local half is the local decoder's output **alone**, the global
  half is the **sum** -- the prediction the model reports, as under `global_residual`. `DualDecoderCombinedModule.combine_global` is
  the one place that sums (training, `get_model_output`), `global_is_sum` is true for `additive` and `global_residual` (the two
  are exclusive: one cuts the gradient into the local decoder, the other does not). No gradient is cut.
- **The loss weights are a choice.** The default 0.5 / 0.5 also trains the local part to predict the whole target alone, which is what
  the option is for not doing; the validator refuses it under the `joint` schedule. `{local: 0, global: 1}` is the loss on the sum only,
  a small local weight a per-head term; a staged schedule sets its own per phase.
- **Parts and heads.** `StepOutput.parts["global"]` is `{"local", "global"}`, the sum's own tensors (not detached: the influence readouts differentiate
  the head `global_part`), what `attribution_shares` takes apart. `masked_probing._model_heads` adds the head `global_part` (the global decoder's output alone) for
  an additive module, so it appears in every head table and every consumer that loops over heads (`response_influence` runs a backward
  per head).
- **It separates nothing by itself.** The global component's tokens are built from the local ones, so the sum is a reparametrisation the
  optimiser may use unevenly; the attribution shares say how much each part carries. A context-only global embedding (D1) is what stops
  the global part repeating the local one.

`model.decoder.own_cell_skip_input` (`embedding` by default, or `raw`): what the own-cell skip reads. `raw` is the cell's visible genes
(`GlobalModule.own_cell_input`: the masked batch's `x` in training, hidden entries at `MASK_VALUE`; the clean batch at inference), `W_o`
is `[n_output, n_input]`, so the read has full rank; `embedding` is the token, rank at most `n_embed`. Both start at zero. Any caller of
`predict` must pass `own_embedding=module.own_cell_input(batch, embedding)` and the same batch that was tokenised.

The label and distance probes of a disc evaluation are the slowest step (one logistic regression per label and feature set):
`probe_labels` / `probe_covariates` take `max_train_rows` and `joint_embeddings`, the sweeps set them through `PROBE_*` in
`sweep_common.py` (not under version control). The defaults fit everything.

### The context query (`.claude/decoder_plan.md`, D1)

`model.global_component.parameters.context_only: query` (default `none`) makes a cell's global embedding a function of the *other* cells'
tokens and its position. The transformer is then not run as an encoder: every cell (and CLS) is a **query stream** starting as
`norm_input(context_token + node encoding)`, which in each layer reads the cells' *input* tokens (`norm_input` of the tokens, CLS appended;
the same memory at every layer, never updated) through that layer's own weights (`CustomTransformerEncoderLayer.read_context`, built on
`_attend(x, memory, ...)`, which is the self-attention block with `memory is x`), and the output is the encoder's final norm
(`TransformerNodeEncoderHook._read_context`). Invariants:

- **A cell is blind to itself.** Its embedding does not move, bit for bit, with its own expression (tested at 1-3 layers, with node encodings,
  biases, RoPE, pooled patches, and behind a GCN under the long-range mask, which blocks the neighbours' tokens that hold the cell). Keep
  the memory the layer-0 tokens and keep the stream out of it: reading the stream's own state, or the updated tokens of other cells, would open
  a path back to the cell. `attention.center_qk` is the one exception (the mean it centres on holds the cell at weight 1 / S).
- **The queries ride on the input.** `GlobalInput.queries` is an *attribute* of the returned tuple (a subclass), not a sixth field: `common_step_local_to_global`'s
  five fields are unpacked by position in many places. It is the very node encoding added to the tokens of this pass (the encodings draw their
  random signs and rotations once), taken through the selection `pad_batch` made (`pad_like`), zeros without an encoding. `forward` needs it
  exactly when the option is on (`GlobalModule._query_kwargs` passes it); a caller that unpacks the five fields and calls `forward` itself must
  pass `queries=`.
- **Zero-initialised encodings.** Every node-encoding projection and attention-bias table starts at zero, so a test of anything positional must
  set them to nonzero values first (the context-query tests do), or it checks nothing.
- **Torch's dense attention or the fused attention** (the vendored one takes separate queries, keys and values; the fused one reads with
  them since 2026-10-31, `FusedAttention.supports_cross`; the other backends are self-attention only, the hierarchy refuses it). The
  readouts that compose attention as token mixing (`attention_check`, the rollout flow, relevance) refuse a context-only model; the
  single-layer attention maps (`attention_diagnostics`) and the gradient readouts work. The returned attention maps are the read-out's.
- The learned token is built from a private generator: the option draws nothing from the global one.

### The section offset (`model.decoder.section_offset`; roadmap Tier 1)

`visible_mean` (default `none`) makes a LocalModel's or GlobalModel's prediction the sum of the decoder and a part `section` =
`w * m`: `m` each gene's mean over the visible entries of the cell's graph (`tl.masking.section_visible_mean`), `w` one learned
weight per gene starting at 1 (`section_offset_weight`, no random draw). Why: on CosMx 80-89% of the per-cell centred cosine was
each section's own offset (notes.md 2026-10-31). Invariants:

- **Visible entries only.** `BaseModule.visible_entries` (the complement of what the loss scores) on the masked batch in training;
  a cell hidden whole gets its section without itself, a gene hidden in every cell (programme masking) gets 0. At inference
  (`get_model_output`) the clean batch, every entry. One definition for the model and the evaluation (`within_section`).
- **A named part.** `StepOutput.parts` carries `section` (GlobalModel: `{"global": {context, [own_cell], section}}`; LocalModel:
  `{"local": {neighbourhood, section}}`), so `attribution_shares` reads its share. Any caller of `predict` must pass
  `section=module.section_input(batch, masked=...)` (the module refuses to predict without it).
- A graph is a section: one graph per section (CosMx) or slide. Reconstruction at node level only; a CombinedModel refuses it in
  `train()` (`_refuse_unsupported_options`). Checkpoint tag `-sec` in the decoder part (`dec-linear-sec_`).

**Scoring within sections** (`masked_probing.within_section`): `collect_head_predictions` records each row's `section_mean` (the same
helper); `within_section(pred)` subtracts it from every head and the truth, and `score_heads(..., center=zeros)` then gives the
within-section centred cosine: how well a head tells a hidden cell from the visible rest of its own section. The slide mean is the
centre (its cosine is rounding noise around 0). Read it next to the usual centred cosine, which counts the section's offset from the
training mean as signal.

### The group offset (`model.decoder.group_offset`; `.claude/ceiling_plan.md`, item 4)

`visible_mean` (default `none`; GlobalModel) adds a part `group` = `w * m` to the prediction: `m` each gene's mean over the visible
entries of the cells of the cell's graph **and** group (`group_offset_key`, an obs column reaching the graphs through
`dataset.extra_obs_keys`, e.g. a field of view's index within its section), `w` one weight per gene starting at 1. Under
`section_offset: label_mean` the mean is of the residual `x - label_mean(label)`, so the part is the group's offset from its cells'
types. Why: on CosMx the FOV mean carries more of the neighbourhood term than the neighbours do (ceiling_plan.md, fields run 2), so a
model is credited only for what lies beyond it. Invariants:

- **Visible entries only** (`BaseModule.group_input`, `tl.masking.group_visible_mean` = `section_visible_mean` over (graph, group)
  pairs); a gene hidden in every cell of a group gets 0, so under programme masking (`mask_genes` in every cell) the part is empty
  and its weight learns nothing: use it with genes hidden in some cells (channels at a cell rate, discs). Group codes need only
  differ within a graph.
- **A named part**: `StepOutput.parts["global"]["group"]`; every caller of `predict` / `predict_parts` must pass
  `group=module.group_input(batch, masked=...)` (the module refuses to predict without it). Not with `section_offset: visible_mean`.
- Off, the module holds no new state and draws no random number (tested). Checkpoint tag `-grp-<key>` in the decoder part.

**Disc-only gene sets and their bars.** `masked_probing.draw_masks(kind="gene_set+blocks")` hides a gene set only in the cells of
discs (at `rate` 0 exactly the cells of a `"blocks"` draw with the same seed and share), so a hidden gene is read from the cell's
other genes and from neighbours that show it. `FittedReferences(group_attr=, composition_attr=)` adds the parts `group` (the same
group mean, without the label residual) and `composition` (label shares among the `k_nearest` cells) and the references
`ref_own+group`, `ref_own+context+group`, `ref_own+composition+group`, `ref_own+context+composition+group`; a saved fit keeps both
attributes (an older fit loads with neither).

### The bilinear part (`model.decoder.bilinear`; `.claude/decoder_plan.md`, D6)

`rank` r > 0 (GlobalModel; default 0, off) adds a part `bilinear` = `sum_j a_ij (x_j V) U^T` to the prediction: `a_ij` the last
encoder layer's attention of cell i over cell j (`head` -1: the head mean, else that head), `x_j` the neighbours' visible genes, `V`
`[n_input, r]`, `U` `[n_output, r]`; `B = U V^T` is a readable sender-gene -> receiver-gene map (`evaluation.bilinear`: `gene_map`,
`components`, `planted_recovery`, `compare_maps`, `pair_weights`). Invariants:

- **The map is the encoder's, kept with its gradient.** `GlobalModule.from_config` sets `return_attention_maps` for the part, so
  `forward` returns the stacked maps in every step and `encode` keeps the last layer's (`last_attention_map`); the part trains
  the attention. Dense attention only (the validator and the encoder refuse fused / Performer / linear / Exphormer, pooling and
  the hierarchy: no cell-over-cells map).
- **No hidden value reaches it.** `bilinear_input` zeroes the hidden entries of the masked batch before `V`; a cell hidden whole
  contributes only its attention mass; CLS is dropped from the keys and the weights are not renormalised.
- **A named part.** `StepOutput.parts["global"]["bilinear"]`; every caller of `predict` / `predict_parts` must pass
  `bilinear=module.bilinear_input(batch, attn, index_nodes, src_padding_mask, masked=...)` (the module refuses to predict without
  it). `U` starts at zero and `V` is drawn from a private generator: off, no state and no random draw; on, the model starts as
  without the part. Tag `-bil<r>[h<k>]` in the decoder part.

### Orthogonality terms (`train/orthogonality.py`, `.claude/decoder_plan.md`, D4)

Eight auxiliary losses, each its own weight `optim.aux_loss_weights.orth_<name>` (default 0: never built): between the dual
model's local and global embedding over cells (`orth_cka`, `orth_cca`, `orth_kernel_cka`, and `orth_opl` as a control),
between the two parts of a decomposable prediction (`orth_gene_corr` on their predictions per gene, `orth_loadings` on
their gene-space loadings), and within the global part (`orth_decorrelation`, `orth_loading_ortho`). Invariants:

- **Scale-free, in [0, 1].** The additive decoder rescales each part freely, so a raw Frobenius penalty can be met by
  shrinking a part. Which other changes a term ignores decides how it can be gamed: CKA is variance-weighted (an inflated
  unused direction lowers it), the canonical overlap reads through any invertible linear map down to `optim.orthogonality.ridge`,
  OPL's term is met by a rotation into the orthogonal complement. A run is read by quantities it did not train.
- **No dropout on the path.** With dropout, training meets a term that reads cells with noise evaluation removes (toy: train
  CKA 0.02, validation 0.999). Every such term refuses encoder dropout at construction (`orth_gene_corr` also a nonlinear
  decoder's); compare it only with arms trained without dropout too.
- **Rows and centring.** A term reads the cells whose predictions the loss reads (`entry_mask` rows; the local embedding
  gathered by `padded_node_idx`), each graph centred on its own; the pairwise terms subsample with a generator of their own.
- **The owner.** A loading term reads the decoders of the module that holds it, kept in a tuple that `nn.Module` does not
  register: not a child, not in the state dict, and a deep copy points at the copy. Add no registered back-reference.
- Checkpoint names carry every non-zero auxiliary weight (`aux-<name><weight>`, since 2026-10-23, the contrastive terms too).

### The interaction read-out (`attention.kind: readout`, `context_readout: additive`; `.claude/ccc_model_plan.md`, S0)

The context query (above) with a read-out made for cell-cell communication: the receiver's query from its type, its visible genes or
its position (`context_query.inputs`: `type` needs `type_key`, a column in `dataset.extra_obs_keys`), keys from the senders'
expression, their type or nothing (`context_query.key_inputs`), the read-out attention `attention.readout.*` (`ReadoutAttention`, a
`FusedAttention`), and the reads summed over layers (`context_readout: additive`), so the context part is exactly a sum over senders
and `evaluation.interaction_readout` reads each sender's influence through the linear decoder. Invariants:

- **Exact decomposition.** With the null key the per-sender contributions sum to the context part (tested, null on and off, one or
  many blocks), and `influence` equals the direct decomposition. Keep the read-out linear after the attention: anything nonlinear between
  the weighted values and the decoder breaks it (GITIII's argument).
- **Blind to its own cell** (tested): as for the context query; the same-type block (`same_type_keys: block`) closes a query's own
  label; `key_inputs: none` makes the weights independent of expression (sender choice by distance and the null key alone).
- **The null key** (`null_key`, default on): one learned logit per head, zero at the start; CLS is then no key. A returned map leaves
  the null column out, so a row sums to one minus its null mass. The entropy penalty (`optim.aux_loss_weights.attn_entropy`, ramped by
  `optim.attn_entropy.ramp_epochs`) needs it and is normalised by `log` of the open keys, block for block the same (tested).
- **The content-dependent rate** (`content_rate`) scales the distance prior's bias by the key's and the receiver type's factors (both
  zero at the start: the plain prior), log factors clamped to +-8, applied **before** blocked pairs are set to `-inf` (scaling an
  infinite logit made NaN gradients). Needs `pe.bias: [distance]` with `kind: scales`.
- **Key dropout** (`key_dropout`) acts in training only and draws from its own generator, never the global one (tested).
- **Every cell a target** (`dataset.score_all_cells`; modes b / c of the plan): the step scores every cell's whole row; allowed only
  when no input can show the cell its own values: node-level regression, `mask_strategy: node`, `context_only: query` with the read-out
  attention, no `own` query input, no own-cell skip, no `visible_mean` section or group offset, and `visible_keys_only` whenever cells
  are hidden (hiding then removes senders, not targets). Mode (c) = discs and hidden cells removed as keys only. The flag only chooses the scored
  entries, so an evaluation that scores hidden cells may switch it off (the cluster hook `ir_common.py` does).
- Tags: `ro-additive`, `q-<inputs>`, `k-<keys>`, `attn-readout-n[-r][-st][-kd<p>][-vk]`, `all`; aux `ent<w>` / `vl1<w>` (short, the name
  must stay under 255 characters). Off (the defaults), nothing is built and the fused read-out is unchanged (tested).

`evaluation/sae_probe.py` (E1): a Matryoshka BatchTopK sparse autoencoder per embedding, each feature's max |Spearman| with a known spatial
variable within domains against within-domain permutations, OMP curves, the index-scale test (early vs late features), naive baselines.
`evaluation/semi_synthetic.py` (E2): planted sender type -> receiver type programmes on real cells as Poisson count spike-ins (`step`,
`exp`, `field` kernels; `field` scaled to the median receiver, unscaled it saturates), truth in `uns['synthetic']`'s format, a model-free
check. Cluster jobs and their checks: the plan's section "Build".

`evaluation/gene_ranking.py` (E7, 2026-11-22; plan section "E7"): a model is judged by which genes it treats as interacting, not by reconstruction.
Per receiver group, by intervention (`interpretation.py`'s: receivers keep their rows, only other cells change, the score is a target's centred cosine
within the group): **responders** (`context_flows`, `all_state`: every other cell's state swapped within type), **drivers** and **pairs**
(`interpretation.gene_flows`: one sender gene permuted within type), **sender types** (`identity` minus `identity_null`); `responder_cross` takes off
what the same gene in other cells carries (smoothness, spillover). Truth: `roles_truth` (synth_spot roles; spatial / region / batch / condition genes are
hard negatives), `programme_truth` (the spiked file); `ranking_metrics`; bars `within_group_moran`, `within_group_variance`, `neighbour_ridge`
(type-agnostic neighbour means, own neighbour feature left out exactly). Invariants: `targets="all"` (every entry scored, the clean pass) only for a model
blind to its own cell (`interpretation.blind_to_own`; refused otherwise), with `score_all_cells` switched on for the call; a channel-masked model is read
in folds (`gene_folds`, `hide_genes` sets `gene_mask` *and* `mask`, which `apply_mask` asserts); only visible entries are ever permuted;
`gene_flows(targets=)` defaults to the old behaviour and now returns `base`. A target is read only where the type's within-type variance (each graph's sum of squares about its own type mean,
pooled over graphs: `interpretation._WithinVariance`) passes the threshold once; it used to be an AND over graphs, so with tiles a type missing from
any one tile lost every target (2026-11-24). Cluster: `slurm/November/gene_rank*.py`, `rank_submit.sh`. The fixes (`.claude/comparison.md`, 2026-11-23; all off by default, every draw unchanged): `strata=` in `gene_flows` and `context_flows`
(permutations within label x stratum, e.g. a region or niche: what the stratum carries is not scored), `gene_flows(sender_sets=)` (sets of genes permuted
with one shared permutation, a member's own target left out; `co_varying_groups`, `group_sets`, `group_table` with each member's sufficiency,
`group_pair_scores`), `robust_z` (a drop against the other senders of the same target), `hide_cells` (targets for a model that reads its own cell and was
trained hiding whole cells: such a model can be read neither on the clean pass nor in channel folds), `tile_graphs` (square tiles by position, every cell
once, small tiles merged: a readout on the training window when a whole section costs too much per pass; scores then centre within (tile, group)). Niches: `tl._preprocessing.neighbourhood_niches`
(composition or expression of the k nearest cells, k-means fitted on the training cells). The model side: `optim.aux_loss_weights.sender_sparsity`
(`train/aux_losses.py`; L1 / L2 of the expression embedding's per-gene column norms over sqrt(G), scale-free because the tokens are layer-normalised; tag `ssp`).

`evaluation/attribution.py` (`.claude/attribution_plan.md`, A0-A6, 2026-11-22): `attribute(module, batch, receivers, weights, method, reference=)` for
`decomposition` / `attention` (read-out models), `grad_input`, `ig`, `deeplift` (secant gradient at the layers' stored ReLU / GELU and `nn.ReLU` /
`nn.GELU`, restored after), `conservative` (softmax outputs, the SDPA kernel's weights and LayerNorm's scale detached for the pass), `occlusion` (removal by
reference or, node-masked models, by the model's own mask), with references `graph_mean` / `type_mean` / `sampled`; measures `agreement`, `planted_top_k`, `sensitivity_n`,
`pairwise_interactions`, `distance_profile`, `strengths` / `disc_strengths` / `map_fields`. Invariants: paths run in token space (`gex_embedding`
replaced for the pass); the receivers' own rows and cells hidden whole never move; targets are fixed gene weights per receiver (linear, so rows add); the
decomposition's intercept is the decoder bias plus every read layer's output-projection bias through the decoder (sums to the context part, tested); the
module's mode, parameter flags and the global generators are restored. Gradients are taken **inside** a method's patch context (`conservative`, `deeplift`): the
read-out / fused attention recomputes its query blocks in the backward (activation checkpointing whenever a pass has more than one block: whole
sections) and must see the forward's functions (tested with a small `chunk_pairs`). Cluster: `slurm/November/attr_*.py`, `attr_submit.sh synth|cosmx|vannan` (`ATTR_RUNS`, tiles, `TIME_BUDGET_H`). S13's positive control (2026-11-27): `pairwise_interactions(given_pairs=)` reads named pairs (`[Q, P, 2]`) instead of random near ones, and `synth_spot.make_synth_spot(and_programme=True)` (CLI `--and-programme`; off by default, every other gene unchanged) adds senders S5 / S6 and responses R5 (AND of the two on the 4-neighbourhood) and R6 (the same senders, a constant log step per sender type: additive where the models read it); jobs `attr_submit.sh and` (trains J1's ref / ir2_rate on it) and `cosmx_s13` (read-out twins, sections 4-6, `A6_ONLY`). Frozen attention (2026-11-28): `AttentionTape` records every softmax / SDPA weight of one pass and replays them in later passes (call order and shapes checked, every call used; `F.softmax` and the vendored attention reach it through the `Tensor` methods), `pairwise_interactions(freeze_attention=True)` uses it (a routed hierarchy's candidates replay with the weights, tested); one pass never draws a cell for two receivers or a receiver as a sender (that read a false interaction), so a read-out model with a linear decoder is exactly additive in its senders and what stays is token-wise non-linearity; `make_synth_spot(and_rate=, and_high=)` strengthens the AND (defaults unchanged); `subtract_fields(normalise="common")` puts the twin on the trained map's scale. The all-cell map (2026-11-27): `all_cell_map(module, batch, weights [N, G])` = one IG of the summed target with every movable row on the path: `out` (sent) for every cell, `in` (drawn) from the two end passes; only for models whose own token never reaches their own prediction (`token_blind`, plus an empirical own-row check that raises); `part_prediction(part="context")` for a model with a raw own-cell skip; jobs `attr_submit.sh allmap_cosmx|allmap_synth`.

### The combined mask loss and the field-correlation term (`.claude/comparison.md`, "Expansions", 2026-11-24)

`optim.dual_mask` (weight 0 = off; `strategy` node / channel, `rate`, `channel_fraction`): every training step runs a second pass with the
other kind of mask than the dataset's (cells hidden whole under gene masking, one shared channel set per graph under cell masking), its loss
times `weight` added to `train_loss` only. Invariants: the second mask comes from the plan's private generator (the global one untouched); the
module's `mask_strategy` is switched for that pass only and restored; the loss is the plan's own (`centred`, `masked_loss`); `val_loss` stays the
primary mask's, so arms stay comparable; GlobalModel only (a dual decoder refuses). Tag `dm<n|c><weight>`.

`optim.aux_loss_weights.field_corr` (`optim.field_corr.temperature`, `center_key`): `GlobalModule.sender_fields` (built with the term: the
model keeps its maps) hands every step `StepOutput.fields` = `sum_j a_ij x_j` over the visible genes (last layer's head-mean map, the bilinear
part's `_attend_values`); the term correlates, per graph (or graph x `center_key` label), each sender field (genes hidden in no row) with each
hidden gene (hidden in every row: channel masking), and returns minus the mean over targets of `sum_s softmax(r^2 / T) r^2`. Only the attention
carries gradient. Dense attention and channel masking only (validated). Tag `fc<weight>`. Readout: `evaluation/field_correlation.py`
(`field_pairs` in gene folds, with a Gaussian-kernel bar; `pair_table`).

Readouts added the same day: `attribution.attribute(space="expression", gene_senders=)` (the path in the visible input entries: any model
kind, the prototype included; per-gene totals and per-(near sender, gene) parts; `reference_expression` reads visible entries only; a
`type|niche` label gives the type mean within the niche), `attribution.subtract_fields` (twin-subtracted maps, each map scaled first),
`evaluation/attention_rows.py` (each receiver's head-mean attention over the cells for read-out, dense and prototype models; `row_summary`,
`row_agreement`), `gene_ranking.interaction_scales` (the scale ladder: where a responder's drop within niches reaches half its plain drop).
Cluster jobs: `slurm/November/extra_*.py`, `extra_submit.sh expand_synth|expand_cosmx|maskstab|heads|fieldcorr`.

The local / global split of a ranking (`.claude/comparison.md`, "Local / global split", 2026-11-25): `attribution.decomposition_by_distance` (a read-out
model's exact context part of every gene, split by sender distance; sums to the one-hot `decomposition`) and `gene_ranking.distance_flows` /
`merge_distance_flows` (any model: per receiver and radius only the cells beyond r swap within their label, only that receiver's row is read; one copy
per receiver and radius, batched copies equal one at a time). `near = drop(0) - drop(r)` is a difference of two independent permutations: read it over
many receivers. Cluster: `slurm/November/split_common.py`, `split_read.py`, `extra_submit.sh split_synth|split_cosmx eval`.

### Preprocessing / robustness utilities (`interscale.pp`)

`pp.segmentation_noise.apply_segmentation_noise` simulates cell-segmentation errors (used when `cfg.dataset.segmentation_robustness` is set in `main.py`/`main_sweep.py`) for robustness sweeps.

### Datasets (`interscale.datasets`)

- `datasets/_legnini.py` provides `legnini()`, a loader for the Legnini et al. 2023 molecular cartography dataset used in the manuscript/tutorials — downloads from Zenodo and caches to `~/.cache/interscale/legnini_2023.h5ad`.


### Evaluation (`interscale.evaluation`)

Post-hoc analysis utilities operating on the `adata` produced by `save_evaluation_results`/`get_model_output`: gene loadings, gene-rank analysis, gene-set covariance, latent-space analysis, graph classification metrics, and network/attention stream visualization (`net_streams.py`).

**Whole sections without dense maps** (roadmap Tier 3). `get_model_output(attention=False)` (GlobalModel, CombinedModel) embeds and
predicts through `TransformerNodeEncoderHook.encode` -- `evaluate()`'s clean pass without the relevance rollout or a kept map -- and
writes neither the `[cells, max_seq_len]` table (alone ~40 GB at 10^5 cells) nor the CLS scores. Every `get_model_output` reads the model
in eval mode (`in_eval_mode`; before 2026-10-31 a model read after `train()` predicted with dropout on). `masked_probing.reference_predictions`
takes `method="sparse"` (neighbour lists from a k-d tree, never a distance matrix: the same numbers as `"dense"` to rounding, kernels cut at
`exp(-kernel_truncate)`, 40 by default -- lower values drift where a gene's only visible cells lie far away) or `"auto"` (sparse above
`max_dense_cells`, 20,000; the default, so the fitted references follow). The CosMx hook uses it (`ref_nearest_<k>`, `ref_slide_mean`
in place of its own `ref_knn<k>`, `ref_section_mean`).

What each evaluation task answers, which pass it reads, and which ones not to base conclusions on:
[`.claude/linear_probing_docs.md`](.claude/linear_probing_docs.md). In short, reconstruction from
context is read on a **masked pass** (the input corrupted as in training, seeded discs hidden):
`masked_probing` (head scores and model-free references by depth, label/covariate probes by depth
with a `smoother` feature set), `attention_diagnostics.attention_by_query` (attention of hidden
queries against uniform attention, distance profiles, planted pairs against distance-matched cells),
`receptive_field` (which visible cells a hidden cell's prediction depends on, by gradient) and
`representations` (CKA, participation ratio). A sweep writes all of it to one Markdown file
(`evaluation.report`: sections appended per arm, a cross-arm summary on top). The relevance rollout (`tl/self_attn_relevance.py`)
backpropagates the summed output after an affine LayerNorm, a degenerate target, so `_attn_matrix`,
`cls_horizontal`/`cls_vertical` and everything built on them (`downstream_regression`,
`net_streams`, `flow_control`, `graph_classification`) are not interpretable. Two yardsticks read how well the two
components separate: `representations.redundancy_table` (ridge R² of one embedding from another, fitted on the training
slides per query group) and `masked_probing.attribution_shares` (each named part's share of a head's variance; the parts
come from `StepOutput.parts`, set by a global-only model with the own-cell skip and by a residual dual decoder -- a module
that makes a head a sum of parts must put them there, in the rows of that head's `y_pred`). `ref_oracle`
(`oracle_features`, sweep settings `ORACLE_KEYS` / `ORACLE_GATES`) is a ridge on the true drivers of a synthetic dataset:
a bar for the task, listed beside the references but never counted as "the best reference". `generate_relevance(output,
target=...)` traces a given target instead; `evaluation.attention_check` checks the attention against torch's
stock modules on real inputs (`check_attention`) and compares seven readouts of it against planted pairs
(`attention_readouts`); a masked pass hooks its maps inside `TransformerNodeEncoderHook.hooking_attention()`.

#### Gene scales (`evaluation/gene_scales.py`)

Which genes vary on a local and which on a tissue scale, and which part of a decomposable prediction carries each
(`.claude/roadmap.md`, task 1). Per gene, Moran's I against the `k` nearest other cells of the same slide (shells `k_prev+1..k`
and cumulative), its length scale (`ell_k`, `ell_um`: where the shell curve halves after its peak) against a permutation null;
the model side is each part's share of a gene's prediction (`part_shares`). Invariants:

- **The statistic.** Each gene is z-scored within its slide, neighbours never cross a slide, the sums are pooled over slides.
  With sampled centres it is a ratio estimator (`sum z_c * mean z_nb / sum z_c^2` over the centres), which with every cell a
  centre is the textbook statistic (tested to 1e-12); dividing by the slide variance instead is noisier (up to 0.15 off on a smooth
  field). Every draw (centres, shuffles, folds) uses a private numpy generator.
- **Only a decomposable prediction is split** (`StepOutput.parts`: the additive decoder, the residual decoder); `collect_fold_parts`
  refuses a head without parts. The plain dual decoder's two heads both predict every gene and are not read here.
- **The parts are read where the model was trained to predict.** `collect_fold_parts` hides the cells of each slide fold by fold
  (`cell_folds`, `n_folds = round(1 / mask_percentage)`) and keeps each cell's row from the fold that hid it, then puts every graph's
  own `mask` / `gene_mask` back. On a fully visible pass every output sits where it never got a loss.
- **Every gene must have been a training target** for its share to mean anything: under programme masking the decoder rows of a gene
  outside the programme get no gradient. The sweep `gene_scales` trains with cell masking (`ALLOW_CELL_MASKING` in `sweep_common.py`).
- `pattern` is `anti` when the first shell is below the null, `variable` when the highest shell is above it (Bonferroni over the
  shells); each gene's null SD is floored at the median over genes (10 shuffles underestimate some).

**Scale sets** (`gene_scales.scale_sets`, `.claude/masking_plan.md` M2): a local and a global gene set without labels. `I_local` is
Moran's I with the graph's own hop neighbourhoods (`hop_neighbourhoods`: the adjacency the local component reads, made symmetric, never
across slides; the largest over 1 .. `hops`), `I_global` Moran's I across the slide with inverse-distance weights `1 / max(d, d0)` over
every other cell (`global_moran`; uniform weights would give `-1 / (n - 1)` for every gene). Candidates are significant against
shuffles (Bonferroni over genes) with `I_local >= min_local_i`; they are ranked by the **relative** fall `(I_local - I_global) / I_local`
(`rule: absolute` is `|I_local - I_global|`, which puts weak local genes into the global set: notes.md 2026-10-29); the smallest falls
are the global set, the largest the local set. Pass the training slides only. `write_scale_sets` puts `<prefix>_set` into `var`, so
`mask_genes: ["scale_set=global"]` hides the global set. The cluster tool is `notebooks_and_scripts/slurm/new/scale_sets.py`.

**Label residuals** (`evaluation/residuals.py`, `.claude/yardsticks_plan.md` Y0): the scale sets drawn again after a label is
taken out of the expression, so a cell-type or region marker is not called "global". A `Block` is a design over the cells
(`label_block` one-hot, `composition_block` = a label's shares among any neighbourhood's cells, e.g. the GCN's 2-hop reach or
`knn_neighbourhood`); `residualise` adds blocks cumulatively after one intercept per graph (`fit: graph` = coefficients per slide,
`pooled` = shared), R² against the within-graph variance; `shapley_r2` splits the full R² among the blocks without an order (2^B
fits); `residual_scale_sets` / `label_summary` run `scale_sets` per stage and line a gene up before and after. Invariants: graphs
never mix (neighbourhoods refuse crossing edges, `fit: graph` fits per graph); a gene a stage explains exactly within a graph is set
to 0 there (`EXACT`), so it reads as constant, not as rounding noise; **composition explains interaction too** -- rebuild the sets on
the residual of the cell's own label (or a region label) only, and read composition as a variance share. Cluster / local tool:
`notebooks_and_scripts/slurm/new/label_residuals.py` (synth_spot, CosMx, vannan25).

**Per-gene scale readouts** (`.claude/yardsticks_plan.md` V1-V3; cluster hook `notebooks_and_scripts/slurm/new/readout_common.py`):
- `evaluation/partition.py` (V1): `collect_feature_blocks` (blocks `own` = visible input, 0 where hidden; `near` = the visible
  entries' mean over the hop reach of the batch's edges; `local`; `global` tokens; with `folds` every cell hidden once, masks given
  back) and `partition_r2` (ridge per gene, out of fold by graph or `spatial_folds` blocks, target and features centred within graphs;
  unique / shared for two groups, Shapley shares via `residuals.shapley_from_subsets`). Scores only genes hidden in every kept row.
- `evaluation/context_test.py` (V2): a conditional randomisation test with the model as a black box. Invariants: whole rows move
  (`fields`: x, masks, labels, embeddings), positions / edges / names stay (`POSITIONAL`), any other per-cell attribute refuses; the
  shift wraps on a torus; `near` takes **one receiver per graph and pass** (several would let a far-only gene show a near effect);
  `p`/`q` from the Gaussian z of the surrogate losses (the rank p, `p_rank`, cannot pass BH over many genes); ties are `p = 1`.
- `evaluation/component_scales.py` (V3): `collect_fold_predictions` (every head, any decoder, every cell once) and `component_scales`
  (SVD of the within-graph-centred prediction; each component map's `ell_um` from `gene_scales`; global if wider than the reach, local
  within, unstructured otherwise; per gene shares and the loading-weighted median scale, `inf` allowed).

**Gene rankings** (`.claude/ranking_plan.md` R1-R4; cluster hook `notebooks_and_scripts/slurm/new/ranking_common.py`):
- `evaluation/deletion.py` (R2): `sender_deletion` replaces a sender gene (or a group) by a draw from its conditional given the cell's
  other visible genes (`conditional_parts`: one regularised precision matrix per graph gives every block's conditional mean; a draw
  adds another visible cell's residual row) and reads every target's ΔR² at the receivers. Regions: `all` (receivers' own rows too),
  `context` (own rows kept: what the model reads from other cells), `far` (beyond a radius). Invariants: one true pass, then one per
  sender and draw; only `x` changes (graphs with precomputed `embeddings` are refused); a hidden gene is no sender; rank by `delta_r2`
  (z treats neighbouring receivers as independent).
- `evaluation/ranking.py` (R1, R4): `rank_by_effect` (expression-matched robust z, control floor), `rbo`, `rank_stability`,
  `robust_rank_aggregation`.
- `dataset.drop_genes` (R3, remove and retrain): `tl.drop_genes(adata, cfg)` right after `remove_zero_expression_cells` in main.py,
  main_sweep.py and the sweeps' `load_adata` -- every new entry point that reads the data must call it too; a target gene of the
  masking is refused; checkpoint tag `drop<n>-<sha1>`; default empty (names unchanged).

**Hidden against visible cells** (`masked_probing.visibility_scores`, `visible_view`; M0): the same masked pass scored on the visible
cells too -- every entry of each cell with no hidden entry -- with `HeadPredictions.near_hidden_um` for the bins. Every reference of
`reference_predictions` leaves the query cell out, the slide mean included since 2026-10-29 (a hidden cell's numbers are unchanged:
its entries were never in the sums), so at a visible cell a reference is its context alone. Under programme masking no cell is
visible as a whole and only the `groups` table comes back. In the cluster sweeps it is the `VISIBILITY` setting of `sweep_common.py`
(`{}` = defaults; skipped for a run trained without cell masking).

#### Attention flow maps (`evaluation/flow_maps.py`; `.claude/roadmap.md`, task 5)

One figure per slide of the **net attention flow**, annotation-free, for whole sections (routed or dense attention, no `S x S` map). `A` is the last layer's
head-mean attention over cell keys (`hierarchy_readouts.cell_rows`; CLS, padding and a cell's own key left out); a pair's net flow is `F_ij = A_ij - A_ji`,
positive when `i` reads `j` more, so information goes `j -> i` (the manuscript's `M - M^T`). Each such pair is an arrow deposited at its midpoint, summed on a
grid (`flow_grid`; stored in the npz, so a plot is redrawn with another bandwidth), Gaussian-smoothed and divided by the smoothed cell count: the net current per
cell. Invariants:

- **Mutual pairs only** by default: a routed row holds its parent's candidate keys, so a pair known in one row only would show as a net flow of its full
  weight. `mutual_share` (table `hier_flow`) is the attention mass on pairs known in both rows; with dense attention it is 1.
- **It is where the model reads, not signalling.** Checked on synth_spot's trained windowed models (notes.md, 2026-10-31): the head mean's top 5 holds a planted
  short-range sender for 97% of the receivers (untrained twin 69%: the distance window) and a mid-range one for 73% (twin 7%), and the net flow points from sender to
  receiver for 61% / 94% of the pairs (twin 49% / 42%); dense, sparse and directional senders are not found, and integrated gradients are stronger (mid range 100%).
  Part of any net flow is geometry (density, the tissue's edge, the layout of the mask: hidden cells read the visible ones around them). Read it against the untrained twin.
- **Nothing but tissue is drawn:** `tissue_blocks` (bins joined across gaps under `link_um`; a piece that is not a rectangle, two fields touching at a corner,
  is cut by `rectangles`) gives a tile per block, `tile_layout` packs them at one scale. `hierarchy_readouts(flow_dir=...)` writes `<graph>.npz` and the
  `hier_flow` table (off by default); the CosMx hook (`slurm/new/hier_common.py`) draws `flow/<run>/<section>.png`. The quiver plots (`plot_fields`) are not
  drawn on CosMx.
- **In- and outflow, without selection** (2026-10-31): the npz also holds each cell's net flow out and in (`cell_strengths`; `out - in` is the exact divergence,
  summing to 0) and the top-5 sources of up to 2,000 receivers drawn uniformly from all cells (`sample_pairs`, seeded). Three views per section:
  `plot_source_sink` (every cell coloured by smoothed `out - in` on a scale symmetric about 0, nothing ringed or picked out), `plot_who_whom` (zoom panels at
  seeded random places, non-overlapping, each at least 85% tissue by position alone) and the streams (`shade`, the `out - in` behind them, is off by default).
  The user wants sources or sinks found, if there are any, not made: nothing in these views selects cells, places or a share of either by what it shows. The
  mask still shapes the flow (hidden cells read their visible neighbours), so read every view against the untrained twin's.

#### Flow domains (`evaluation/flow_domains.py`; roadmap.md "Vector-field context", 2026-11-12)

A thesis chapter's pipeline (host-pathogen Visium) rebuilt as functions of arrays, so it runs on any dataset and against planted truth:
relevance (`relevance_matrix`, the chapter's `ReLU(mean grad ⊙ attn)` with the gradient of the **masked loss** from
`attention_with_gradients`; or `head_mean_matrix`), net flow normalised per graph, cell vectors by two constructions (`sender_vectors`,
the chapter's Eq. 4.8, anchored at the sender; `midpoint_vectors`, ours, whose exact per-cell divergence is `out - in`), gridded fields per
label channel (`grid_fields`: deposit, smoothing, magnitude, divergence), k-means domains (`flow_domains`, on tissue grid points only),
roles by a divergence z-threshold (`domain_roles`), the net balance between domains (`net_balance`), and the scores against planted
senders / receivers (`planted_scores`: AUROC of the divergence, share in a source / sink domain; `partition_agreement`: ARI of two
partitions). `run_pipeline` strings them for one graph. Pinned by tests: a sender read from all sides has a zero sender-anchored vector
(the chapter's stated limitation), the exact `out - in` finds it; the cluster hook is `slurm/November/flow_pipeline.py`.

#### Embedding dimensions (`evaluation/dimensions.py`; `.claude/roadmap.md`, task 2, ED0-ED2)

What the decoder reads off each dimension of the embedding a **linear** decoder reads (a GlobalModel's global tokens, hierarchical
included; a LocalModel's local embedding), read on a masked pass in the hidden cells. `collect_dimensions` (ED0) returns the
rows the decoder read, in `y_pred` order (decoded, they are the context part of the prediction), the truth, the hidden entries,
`W`, `b`; with `folds` every cell is hidden once and the graphs' masks are put back; a nonlinear decoder is refused; no global
generator is touched. ED1 `dimension_importance` (standardised loading, variance share of the centred parts, ablation to the mean
in centred cosine), `effective_directions` (SVD of `W Σ_z^{1/2}`: the only rotation-free reading -- single dimensions are one basis
of many); ED2 `dimension_genes` (writes: top `|S|`; tracks: Spearman of `z_k` with each gene's true expression over the cells where
it was hidden), `track_summary` against the untrained twin. All shift-invariant: a shift of `z` the bias takes back changes nothing
(tested). `dimension_tables` gives the report tables (`dim_*`); the CosMx hook (`slurm/new/hier_common.py`) writes them unless
`DIMENSIONS` is False, fold by fold with `DIMENSION_FOLDS`.

**Every gene's priority and the same readout on any prediction** (2026-11-01). `gene_priority` (table `dim_gene_priority`, a default of
`dimension_tables`): every gene's squared row of `W Σ_z^{1/2}` = the variance of `W z` over the hidden cells, its share, and
`std_ratio` (its prediction spread over the truth's: the per-gene-scale ranking; the share is in expression units, so abundant genes
lead). `prediction_readout` / `prediction_tables` read a prediction matrix the same way -- a model head whatever its decoder, a reference
(`ref_nearest_<k>`), the truth -- centred within `groups` (the section); on a linear decoder's `W z + b` without groups they equal
`effective_directions` and `gene_priority` exactly, signs included (`_signed`: each direction's largest gene positive, also in
`effective_directions` since then). Tables `pred_directions`, `pred_direction_genes`, `pred_gene_priority` (wide, every gene),
`pred_overlap` (principal-angle overlap of the first k directions between heads: does the model move along the axes knn128 or the data
does?). The CosMx hook writes them for every head and reference but `ref_slide_mean`, within sections, unless `PREDICTION_DIRECTIONS` is False.

**Varimax** (option `rotation="varimax"`, `rotate_k`, `kaiser` of `dimension_tables` and `prediction_tables`; default off; hook settings
`ROTATION`, `ROTATE_K`, on in `cosmx_tiers.py`): the first `rotate_k` directions (loadings `u * s`) rotated into sparse gene programs
(`dim_rotated*`, `pred_rotated*`; each head rotated on its own). A rotation keeps the subspace (`pred_overlap` unchanged) and each gene's
summed squares; only the split into components changes, and it depends on `rotate_k`. `kaiser` (R's default) is off: it would give a gene
the prediction hardly moves (a negative probe) the weight of a marker.

#### Online probes (`evaluation/online_probes.py`)

`linear_probing.py` probes a finished run's `.h5ad`. `online_probes.py` probes *during* training,
as a Lightning callback, so a local-vs-global comparison is a curve rather than one end-of-run
number. It is off unless `cfg.probe.use` (see `config/probe_config.py`); when off, no callback is
built and the trainer is unchanged.

Every probe reads the **same target out of both embeddings** with the same readout — the gap
between the two columns is the point, not either number alone. With a node positional encoding a
third, control column `pe` (the summed node PE as added to the tokens) is probed too: a global gain
on a position-derived target counts only where it beats `pe` (`.claude/PE_plan.md`, Stage 6).
Targets are `probe.classification_targets`
(an optional annotation attached to the PyG graphs, so `celltype` requires `dataset.celltype_key`;
scored with macro precision/recall via logistic regression) and `probe.regression_genes` (a column
of `adata.var_names`; scored with MSE and R2 via ridge). `probe.gene_vector: true` adds the whole
gene vector as one target: a ridge per gene, scored by the cosine of predicted and true vectors over
each cell's hidden entries (`masked_probing.probe_expression`, the post-hoc scoring), logged as
`probe/gene_vector_cosine_{raw,centred}_<embedding>` with a `mean` floor column for the raw cosine.
Results are logged as flat
`probe/<target>_<metric>_<embedding>` scalars — monitorable by EarlyStopping/ModelCheckpoint/a
sweep — plus, under wandb, one custom chart per target carrying both embeddings as two lines. The
`probe/` prefix is load-bearing: wandb sections split on the text before the first `/`, so it keeps
these out of the default panel section where InterScale's own `train_`/`val_` metrics live.
`probe.attention_diagnostics: true` adds per-layer, per-head attention diagnostics over the first
`probe.attention_graphs` val graphs, under their own masks (`probe.attention_masked`, default; false
reads a clean pass): span in µm and relative to uniform attention, the share beyond each of
`probe.attention_radii_um`, CLS mass, effective keys (also over the keys a cell can attend to), and
the Performer's TV distance to softmax, as `probe/attn_<metric>_l<layer>_h<head>`
(`evaluation/attention_diagnostics.py`; Stage 1 of `.claude/attention_plan.md`).

Numeric `obs` targets reach the graphs as an **obsm matrix** (`dataset.probe_obsm_key`), because
geome cannot attach a numeric obs column — it returns a pandas Series and dies in `torch.cat`.
`evaluation.build_probe_obsm` stacks them and must run *before* `prepare_geome_dataset`; every
entrypoint (`main.py`, `main_sweep.py`) already calls it.

Three invariants, each guarding a failure that does not raise:

- **Gene targets are masked; label targets are not.** These are opposite failure modes and the
  probe runs a separate pass for each. A *gene* is part of `batch.x`, so scoring it on a cell the
  encoder was given measures invertibility, not learning: on synth_data_0 at `mask_percentage` 0.3
  the structure-free `noise_00` control probed at **R2 0.33 from both embeddings** unrestricted and
  **~0.02** restricted to masked cells — `probe.masked_cells_only` governs this and must stay True.
  A *label* (`classification_targets`, `regression_obs`) is never a model input, so there is nothing
  to leak and masking only deletes signal: masking cell type held it at **0.22** macro precision,
  which is the Bayes ceiling given only the niche (0.19), while the clean pass reaches **0.46** after
  three epochs against a raw-expression ceiling of 0.74.
- **The probe consumes no RNG.** It builds its own `shuffle=False` loaders over `datamodule.train_data`
  / `val_data` rather than iterating `train_dataloader()`, whose shuffle draws from the same torch
  generator the training batch order comes from — so enabling the probe would reorder training
  batches and change the model being measured. Dropout is off, masks are read not redrawn, and the
  subsample uses its own seeded numpy generator. Even an unshuffled `DataLoader` iterator seeds
  itself off the global torch generator, and `pad_batch` subsamples long graphs with Python's
  `random`, so `collect_features` restores every global generator afterwards (`_rng_untouched`).
- **Both halves see identical rows.** The local embedding is gathered by `ViewOutput.padded_node_idx`,
  the same index that brings global tokens into cell order; row sets are built once per target and
  shared by both embeddings. Misalignment scores at chance, which reads like a real negative result.

The readout is fit on train and scored on val (standard linear probing), which costs one extra
no-grad pass over each split — `probe.every_n_epochs` is the knob for that. The val mask is fixed
for the whole run (`NodeMaskResampleCallback` only redraws train), so the scored rows are stable
across epochs and the curve is comparable.

## Repository conventions

- Numpy-style docstrings (see `docs/contributing.md`); many docstring lint rules are intentionally disabled in `pyproject.toml` for legacy modules, but new public APIs should still be documented in numpy style since `sphinx-autodoc-typehints`/napoleon render them for the docs site.
- Code style is enforced by `pre-commit` (ruff-check/format, biome-format, pyproject-fmt, whitespace/merge-conflict hooks) — run `pre-commit install` once locally.
- Tests live under `tests/`, use `pytest` with `--import-mode=importlib`; shared fixtures (e.g. a small synthetic `AnnData`) are defined in `conftest.py` at the repo root.
- Coverage is measured over the `interscale` package only (`[tool.coverage] run.source = ["interscale"]`), excluding `test_*.py` files.

**The target a label leaves** (`model.decoder.section_offset: label_mean`, `label_offset_key`; GlobalModel; `.claude/roadmap.md`, focus until 10 November): the prediction gets a fixed part, the training
mean of the cell's label (`label_means`, a buffer sized by the data, set in `train` from the training graphs only, saved with the model), and the loss reads prediction and target minus it, cell by cell (`StepOutput.target_center`).
Inputs are unchanged, so a sender's type stays readable. The column must reach the graphs (`dataset.extra_obs_keys`). `tl._preprocessing.imitation_labels` gives clusters where no annotation exists, fitted on training cells.
Score with `masked_probing.within_groups` (every head and the truth on its own mean per group; it also works for a gene hidden in every cell, where `within_section` has no visible mean). `FittedReferences(k_nearest=...)` are the ridge bars on neighbour lists, for whole sections.

**The sparse-key penalty** (`optim.aux_loss_weights.sparse_keys`, settings `optim.sparse_keys`; `tl/density.py`; hierarchical attention only;
`.claude/hierarchical_attention_plan.md`, "Sparse-key penalty"): the mean over cell queries, heads and layers of `sum_k a_qk s_k`, with `s_k =
clamp(1 - d_k / threshold, 0, 1)` from the key's relative density `d_k`. Invariants: **density on whole sections** (`tl.density.relative_density`,
radius = `radius_factor` x the section's median nearest-neighbour distance, before any crop), reaching the graphs as an ordered categorical in
`dataset.extra_obs_keys` (`density_bins`; one-hot column order = code order); **computed inside the cell level** on the weights the pass uses
(`_dense_level`, `_routed_level`, inside a recomputed block so its gradient reaches the scores), accumulated on `HierarchicalContext` and out through
`ViewOutput.attn_penalty`; **CLS is never penalised** (the sink stays open); weight 0 computes nothing and the forward pass is unchanged by the option
bit for bit (tested). Coarse cluster tokens are not penalised.
