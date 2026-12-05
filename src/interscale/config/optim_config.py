from yacs.config import CfgNode as CN


def get_optim_cfg(cfg):
    """Defines model training optimization parameters:

    lr: float = Learning rate
    wd: float = Weight decay
    warm_up: int = Warm up epochs
    losss: str =
    seed: int
    """
    cfg.optim = CN()

    cfg.optim.accelerator = "auto"  # can also be "gpu" or "cpu"
    cfg.optim.lr = 0.001
    cfg.optim.lr_scheduler = "CosineWarmupScheduler"  # "ReduceLROnPlateau" or "CosineWarmupScheduler"
    cfg.optim.lr_warmup = 20
    cfg.optim.lr_max_epochs = 100
    cfg.optim.wd = 1e-4
    cfg.optim.loss = "GaussianNLL"  # classification: [CrossEntropy, WeightedCE], regression: [MSELoss, GaussianNLL, SmoothL1, BalancedPearsonCorrelationLoss, SCELoss]
    # The exponent gamma (>= 1) of GraphMAE's scaled cosine error, (1 - cos) ** gamma per cell. Used by
    # SCELoss and SCE_EntropyATT_Loss, and by the `scaled_cosine_error` metrics logged for every
    # regression run whatever its loss. 1 is the plain cosine error; above 1, cells that are already
    # reconstructed well count for less (GraphMAE uses 1-3, per dataset). 3 was the fixed value before.
    cfg.optim.sce_gamma = 3.0
    # Subtract each gene's training-set mean from predictions and targets before the loss. Changes
    # only row-normalising losses (SCE, Pearson): on raw expression most of every spot's vector is
    # the profile all spots share (84% on synth_spot), so a raw cosine is nearly satisfied by that
    # mean profile and barely rewards context -- a neighbour average beats the gene mean by 0.0005 in
    # SCE. Centred, what is left to predict is how a spot differs from the average one. The metrics
    # stay on the raw values (val_scaled_cosine_error is the raw SCE); `<mode>_loss` is the centred one.
    cfg.optim.center_targets = False
    cfg.optim.seed = 40
    cfg.optim.cross_corr = "cell"  # Currently cell is the only one that really works
    cfg.optim.n_epochs = 100
    # Validate every this many epochs (Lightning's check_val_every_n_epoch). 1, every epoch, is the model from before
    # this key. Where an epoch is two optimiser steps on whole sections (CosMx), each validation pass costs about as
    # much as the training steps; a larger value saves that and checkpoints from the validated epochs only.
    cfg.optim.check_val_every_n_epoch = 1
    cfg.optim.early_stopping = True
    cfg.optim.patience = 5  # EarlyStopping patience in epochs
    cfg.optim.min_delta = 0.0  # EarlyStopping min_delta
    # Floor on training length. MUST stay above lr_warmup: CosineWarmupScheduler ramps the LR
    # linearly over lr_warmup epochs, so a run that stops inside the ramp has only ever seen a
    # fraction of cfg.optim.lr and is measured at (near) initialisation. The default is 2x
    # lr_warmup, matching chen22. `_validate_optim` enforces the invariant at config-load time
    # rather than leaving it to each dataset to remember.
    cfg.optim.min_epochs = 40
    # Chained jobs, for a run longer than one cluster job (train(), "Chained jobs"): `max_time_h` > 0 stops the training at
    # the end of the first epoch past that many hours (min_epochs notwithstanding) and leaves `<model.save>/<run name>last.ckpt`
    # (the whole training state, written every epoch) and `<run name>unfinished.json`; `resume` continues from that file when
    # it exists. 0 / False: off, the trainer as before. Neither enters the run name.
    cfg.optim.max_time_h = 0.0
    cfg.optim.resume = False
    # Metric driving EarlyStopping / ModelCheckpoint / the LR scheduler.
    # "auto" -> val_f1_macro for classification, val_loss for regression.
    cfg.optim.monitor = "auto"
    # Log what a training epoch costs, under efficiency/ (`train._utils.EfficiencyMonitor`): steps/s
    # and cells/s over the training steps, the epoch's training seconds, and peak GPU memory. Off by
    # default: it synchronises the GPU around every step, which costs a little throughput.
    cfg.optim.log_efficiency = False

    # Staged training of the local and global components (`interscale.train._schedule`;
    # .claude/global_plan.md, Stage C). A dual decoder's loss is w_local * L_local + w_global *
    # L_global; the default 0.5 / 0.5 is the mean of the two heads' losses, computed exactly as before.
    # A weight of 0 still lets the head train through the other head's gradient into shared parts.
    # Keys local / global (set by item: `global` is a Python keyword, so no attribute access).
    cfg.optim.loss_weights = CN({"local": 0.5, "global": 0.5})
    # Regime-assigned losses (`.claude/decoder_plan.md`, D2.2; `interscale.tl.depth`). Both heads of a dual
    # decoder predict the full target of every hidden cell, so the global head can do no better than copy
    # the local one where the local component can see: a hidden cell with a visible cell nearby. `depth`
    # gives each head the hidden cells of its regime: a cell hidden whole is `near` when the nearest visible
    # cell of its slide lies within `depth_um` (set it to the local component's reach: the 2-hop GCN on
    # synth_spot's 100 um lattice reaches ~290 um), `deep` beyond it. `local_cells` / `global_cells` name
    # the regime of each head's loss: near, deep or all (all, all is the loss as before). Each head's loss
    # is the mean over its own cells, and the two are weighted by `loss_weights` (0.5 / 0.5), however
    # many cells each regime has. Needs cells hidden whole (cell masking or spatial blocks wider than
    # `depth_um`, not a hidden gene set) and a dual-decoder CombinedModel. `none` leaves every run as it was.
    cfg.optim.regime_loss = CN()
    cfg.optim.regime_loss.kind = "none"  # none | depth
    cfg.optim.regime_loss.depth_um = 290.0
    cfg.optim.regime_loss.local_cells = "near"
    cfg.optim.regime_loss.global_cells = "deep"
    # Components not trained at all: any of local, global. Their parameters get no gradient and
    # they stay in eval mode (dropout off). With schedule joint only. Not `freeze`: a CfgNode
    # already has a freeze() method, which `cfg.optim.freeze` would return instead of the key.
    cfg.optim.frozen = []
    # joint (one phase, the run as always), local_then_global, local_then_global_ft, alternating,
    # alternating_coupled, or custom (phases from schedule_phases). Phases split n_epochs by their
    # shares; each gets its own warm-up and cosine, and only the last one checkpoints and saves.
    cfg.optim.schedule = "joint"
    # Cycles of (local alone, global alone) for the alternating schedules.
    cfg.optim.schedule_cycles = 4
    # For schedule custom: a list of phases, each {share, frozen, loss_weights, lr_scale}.
    cfg.optim.schedule_phases = []

    # Auxiliary loss terms added beside `optim.loss`, as name -> weight. A weight of 0.0 means the
    # term is never constructed, so every existing config keeps behaving exactly as before. Flat
    # float keys rather than a list of nested nodes, so a sweep can set
    # `optim.aux_loss_weights.<name>` through merge_from_list with no special handling. See
    # `interscale.train.aux_losses` and `.claude/contrastive_plan.md`.
    cfg.optim.aux_loss_weights = CN()
    # VICReg (variance-invariance-covariance). 0.0 leaves it unbuilt. See
    # `optim.contrastive.vicreg_*` for the coefficients within it, and `optim.loss: none` for
    # running it INSTEAD of a reconstruction criterion rather than beside one.
    cfg.optim.aux_loss_weights.vicreg = 0.0
    # Context NCE (Stage 2): a cell against its own k-hop neighbourhood, with negatives matched on
    # cell-type composition so composition cannot be the thing that separates them. One forward
    # pass. See `optim.contrastive.context_*` and `.claude/contrastive_plan.md`.
    cfg.optim.aux_loss_weights.context_nce = 0.0
    # Ring NCE: the anchor's outer ring (beyond the attention mask) against its own inner
    # neighbourhood (what the GNN aggregates). The M = 1 - A mask restated as an objective.
    # One forward pass. See `optim.contrastive.ring_*`.
    cfg.optim.aux_loss_weights.ring_nce = 0.0
    # Orthogonality terms (`.claude/decoder_plan.md`, D4; `interscale.train.orthogonality`), each its own weight, 0.0
    # leaving it unbuilt; every value lies in [0, 1]. Between the dual model's local and global embedding over cells:
    # linear CKA, mean squared canonical correlation, RBF kernel CKA, and OPL's |cos| term (a control: a rotation meets
    # it). Between the two parts of a decomposable prediction (additive or residual dual decoder, or a global-only
    # model's own-cell skip): the per-gene correlation of their predictions, and the principal angles between their
    # gene-space loadings. Within the global part: the correlation of its dimensions, the cosine of its decoder's
    # loading vectors.
    cfg.optim.aux_loss_weights.orth_cka = 0.0
    cfg.optim.aux_loss_weights.orth_cca = 0.0
    cfg.optim.aux_loss_weights.orth_kernel_cka = 0.0
    cfg.optim.aux_loss_weights.orth_opl = 0.0
    cfg.optim.aux_loss_weights.orth_gene_corr = 0.0
    cfg.optim.aux_loss_weights.orth_loadings = 0.0
    cfg.optim.aux_loss_weights.orth_decorrelation = 0.0
    cfg.optim.aux_loss_weights.orth_loading_ortho = 0.0
    # Sparse-key penalty (hierarchical attention only; roadmap task 3, 2026-11-09): the mean, over every cell query, head and layer,
    # of the attention mass a query puts on cell keys in sparse tissue, each key weighted by how sparse it is (in [0, 1]). CLS is not
    # penalised, so "read nothing" stays open. See `optim.sparse_keys` and `interscale.tl.density`.
    cfg.optim.aux_loss_weights.sparse_keys = 0.0
    # The interaction read-out's penalties (`.claude/ccc_model_plan.md`; attention.kind readout only), AMICI's: `attn_entropy`, the
    # mean over cell queries, heads and read layers of each attention row's entropy over its open keys and the null key, divided
    # by log(number of them) (in [0, 1]: 0 = one key, 1 = uniform), ramped from 0 to its weight over `optim.attn_entropy.ramp_epochs`;
    # it needs the null key, or "no interaction" would have to be one cell. `value_l1`: the mean absolute value projection
    # weight of the read layers (sparse messages).
    cfg.optim.aux_loss_weights.attn_entropy = 0.0
    cfg.optim.aux_loss_weights.value_l1 = 0.0
    # Sender sparsity (fix 2, `.claude/comparison.md`): L1 / L2 of the per-gene column norms of the expression embedding over sqrt(G), in
    # [1 / sqrt(G), 1], scale-free because the tokens are layer-normalised; it makes the model choose among genes that stand in for each other.
    # GlobalModel with type_gex_embedding Linear only.
    cfg.optim.aux_loss_weights.sender_sparsity = 0.0
    # The field-correlation term (2.3, `.claude/comparison.md`): rewards attention whose sender fields (each visible gene's attention-weighted
    # mean over the cells a receiver reads) correlate with the genes hidden in the receivers; dense attention, channel-style gene masking.
    cfg.optim.aux_loss_weights.field_corr = 0.0
    cfg.optim.field_corr = CN()
    # The soft maximum over senders: per hidden gene, sum_s softmax(r_s^2 / temperature) r_s^2 (small: the best sender alone).
    cfg.optim.field_corr.temperature = 0.05
    # An obs column (in dataset.extra_obs_keys) to centre fields and targets within, per graph (e.g. a region: correlation beyond it); "" = per graph.
    cfg.optim.field_corr.center_key = ""
    # A second pass with the other kind of mask in every training step (2.1, `.claude/comparison.md`): its loss times `weight` is added to
    # the objective (0: off). `strategy` node: `rate` of the cells hidden whole; channel: `channel_fraction` of the genes hidden in every cell.
    # It takes the kind the dataset's own mask does not (cells under gene masking, channels under cell masking). GlobalModel only.
    # `radius_um` (node only): above 0, the cells are hidden in whole discs of that radius until `rate` of each graph's cells is covered (as
    # dataset.mask_block_radius_um draws them); 0: `rate` of the cells at random.
    cfg.optim.dual_mask = CN()
    cfg.optim.dual_mask.weight = 0.0
    cfg.optim.dual_mask.strategy = "node"
    cfg.optim.dual_mask.rate = 0.2
    cfg.optim.dual_mask.channel_fraction = 0.2
    cfg.optim.dual_mask.radius_um = 0.0
    cfg.optim.attn_entropy = CN()
    cfg.optim.attn_entropy.ramp_epochs = 0

    # Settings of the sparse-key penalty. Inert until it carries a weight.
    cfg.optim.sparse_keys = CN()
    # The obs column of relative-density bins (`tl.density.density_bins`, computed on whole sections); it must reach the graphs
    # through dataset.extra_obs_keys.
    cfg.optim.sparse_keys.obs_key = "density_bin"
    # The bins below 1 that column has (it has one more, for 1 and above).
    cfg.optim.sparse_keys.n_bins = 20
    # A key's weight is clamp(1 - relative density / threshold, 0, 1): 0 from this share of the section's median density up.
    cfg.optim.sparse_keys.threshold = 0.6

    # Settings of the orthogonality terms. Inert until one of them carries a weight.
    cfg.optim.orthogonality = CN()
    # Cells the pairwise terms (orth_kernel_cka, orth_opl) read at most per step, drawn from the loss's cells.
    cfg.optim.orthogonality.subsample = 1024
    # Ridge of the canonical overlap (orth_cca, orth_loadings), as a share of the mean variance.
    cfg.optim.orthogonality.ridge = 1e-3

    # Shared settings for the contrastive terms. Inert until one of them carries a weight.
    cfg.optim.contrastive = CN()
    # NT-Xent / InfoNCE temperature. Deliberately not 0.1: the softmax denominator already weights
    # negatives by similarity, and here the most similar cells are the ones most likely to share
    # the anchor's interaction program, so the weighting wants flattening rather than sharpening.
    cfg.optim.contrastive.temperature = 0.5
    # Which tokens may serve as negatives for an anchor. "within_slide" keeps batch effect from
    # becoming the cheapest way to tell two cells apart.
    cfg.optim.contrastive.negatives = "within_slide"
    # Hops of the anchor's own spatial neighbourhood removed from the negative pool; they are
    # near-certain false negatives. Match the local component's num_layers.
    cfg.optim.contrastive.exclude_khop = 2
    # Hidden/output widths of the heads the contrastive terms read through. Separate heads because
    # the loss families disagree about normalisation: InfoNCE wants L2-normalised outputs, VICReg
    # explicitly does not.
    cfg.optim.contrastive.projector_dims = [64]
    cfg.optim.contrastive.expander_dims = [256]
    # Which embedding the contrastive/VICReg terms read: "global" for the transformer's per-cell
    # tokens, "local" for the graph component's, "auto" for whichever the model has. "auto" is
    # what lets one config block serve LocalModel, GlobalModel and CombinedModel unchanged.
    cfg.optim.contrastive.embedding = "auto"

    # VICReg coefficients, named as in the paper: lambda weights invariance, mu variance, nu
    # covariance. These live INSIDE the term because they are part of VICReg's definition;
    # `optim.aux_loss_weights.vicreg` is the outer scale against the reconstruction loss.
    #
    # lambda > 0 is what makes the term need two views, so it is also the switch between "a
    # collapse regulariser beside reconstruction" and "a self-supervised objective in its own
    # right". Paper defaults are 25 / 25 / 1.
    cfg.optim.contrastive.vicreg_lambda = 25.0
    cfg.optim.contrastive.vicreg_mu = 25.0
    cfg.optim.contrastive.vicreg_nu = 1.0
    # Grouping for the variance hinge: "auto" uses the attached `slide` if there is one and the
    # graph index otherwise; "none" pools the whole batch. Leave it on "auto" -- a batch-level
    # hinge can be satisfied entirely by between-slide variance, i.e. by the batch effect, while
    # every cell inside a slide collapses to one point.
    cfg.optim.contrastive.vicreg_group = "auto"

    # --- Context NCE (Stage 2) ---------------------------------------------------------------
    # Hops defining the POSITIVE context: the set of cells an anchor is asked to be predictive of.
    # Match the local component's num_layers, so the contrast is about the scale the global
    # component is supposed to add rather than one the GCN already covers.
    cfg.optim.contrastive.context_hops = 2
    # Anchors scored per slide per step; 0 uses every eligible cell. Bounds the cost, which is
    # otherwise quadratic in slide size through the overlap test.
    cfg.optim.contrastive.n_anchors = 512
    # Negative contexts per anchor, drawn from the per-slide candidate bank.
    cfg.optim.contrastive.n_negatives = 16
    # Size of that bank. Negatives are contexts rather than cells, so they are built once per
    # slide and shared by every anchor on it -- the bank is what keeps the cost at
    # `n_candidates` k-hop expansions instead of `n_anchors * n_negatives`. It must comfortably
    # exceed n_negatives, or the composition match has nothing to choose between.
    cfg.optim.contrastive.n_candidates = 256
    # How a negative context is built. "neighbourhood" takes another cell's actual k-hop
    # neighbourhood, so spatial coherence is held fixed alongside composition; "scattered" takes a
    # random cell set of the same size, which leaves coherence free and is the ablation that says
    # how much of the loss was ever about arrangement. See the module docstring of
    # `interscale.train.context_nce`.
    cfg.optim.contrastive.negative_context = "neighbourhood"
    # Select negatives by nearest cell-type histogram. False draws uniformly instead -- the
    # ablation for the matching itself. Requires `dataset.celltype_key` when True.
    cfg.optim.contrastive.match_composition = True
    # Restrict anchors to masked cells. An unmasked anchor's own expression is in the encoder
    # input AND inside its neighbours' GCN aggregates, so the positive is identifiable by
    # detecting the anchor's own transcriptome in the pooled context -- the identity shortcut,
    # arriving through the graph rather than through augmentation.
    cfg.optim.contrastive.anchors_masked_only = True

    # --- Ring NCE -----------------------------------------------------------------------------
    # Outer bound of the positive ring, in hops. There is no default that is right for every
    # graph: it decides how far out the term pushes, and on a radius graph a hop is a
    # density-dependent distance. Sweep it rather than trust this number.
    cfg.optim.contrastive.ring_outer_hops = 6
    # Inner bound. 0 means "the local component's reach", read off the built module exactly as
    # the attention mask is -- so the ring starts precisely where the local component's receptive
    # field ends. Setting this explicitly makes the term disagree with the architecture, which is
    # occasionally what an ablation wants and never what a real run wants.
    cfg.optim.contrastive.ring_inner_hops = 0
    # Negatives per anchor. 1 is the anchor's own core and nothing else -- the requested design,
    # and a two-way softmax whose gradient is weak. Above 1, the rest are other anchors' cores on
    # the same slide, so every negative is still "a neighbourhood the GNN already covers".
    cfg.optim.contrastive.ring_n_negatives = 1
    return cfg
