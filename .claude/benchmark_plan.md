# Classic benchmarks for the thesis (planned 2026-11-30)

The user (2026-11-30) wants, beside the results already in the outline, "classic" benchmarking results: simple model comparisons that
tell the reader at once what works better. Three blocks (B1-B3) plus the framing of the dual -> transformer-only step (B4). Thesis
outline: `/home/lehnerl/Arbeit/master_thesis/thesis_outline.md` (B1 -> 3.3, B2 / B3 -> 3.6, B4 -> 1.7, 2.6, 3.1, 4.2).

Rules as in the other plans: nothing runs locally; `done` only when a run has been read; verdicts appended to notes.md; 3 seeds + the
untrained twin for anything a claim rests on; one job per experiment, < 12 h, files flat in `slurm/November/`.

## Timeline (user, 2026-11-30)

The thesis is to be **complete by 2026-12-08** (submission 15.12; the week between is for reading). My proposal, to confirm: jobs
submitted by 12-02, read by 12-04, results text and figures 12-04 to 12-07. vannan last and time-boxed: whatever it shows by 12-05 goes in.

## Status

| block | state | date |
|---|---|---|
| B1 synthetic benchmark | planned; arms partly exist (`compare_synth`), the original model and the other methods not run | 2026-11-30 |
| B2 legnini, prototype vs transformer-only | **on hold until B6 / B7 are read** (user, 2026-12-01): B2 uses the FINAL transformer-only model (not ir_ch), 3 seeds, next to proto_ch / proto_ch_pe; its legnini arm (windows scaled to ~11 um cell spacing) to be built then; seed 44 is already in the legnini seed lists (the prototypes' seed 44 may train early); embedding readout with it | 2026-12-01 |
| B3 vannan biology | planned; the user looks at vannan first (from 2026-12-01) | 2026-11-30 |
| B4 framing in the text | planned (outline) | 2026-11-30 |
| B5 positional encodings (10 arms x dual / transformer-only) | **run + read** (job 44138675, 60/60 ok): t_window 0.948, 11 W / 0 L vs bar; WINNER = window confirmed; read in notes.md 2026-12-01 | 2026-12-01 |
| B5 follow-up (`pe_followup`: matched resolution + dual without long-range mask + transformer-only on PCA / scVI tokens) | **run + read** (job 44145918, 48/48 ok): resolution no gain; dual + unmasked window 0.929 (t_window 0.948); PCA 0.601 / scVI 0.354 tokens; notes.md 2026-12-01 | 2026-12-01 |
| B6 attention mechanisms (dense / sparse / linear) | **run + read 2026-12-02 evening** (02_12_results, 21/21 ok): top-k 0.949 / entmax 0.948 / dense 0.947 tie overall, sparse normalisers read dense programmes better (0.925 / 0.901 vs 0.832); hierarchical 0.929; Exphormer 0.806; Performer 0.472, linear 0.626 (no window, short lost); see "Read 2026-12-02 evening". Before: **to resubmit into `MA/02_12_results/bench_attention` (user, 2026-12-02)**; first submission died in the smoke, FIXED 2026-12-02 (job 44156876: `hierarchical` had no coarse level; `linear` + Fourier refused next; `--check` skipped `_validate`; see "B6 fix"). Arms now: hierarchical = Stage A levels [16, 256] + CosMx hier_none routing; linear with the naive node encoding; all 7 pass `_validate`. Earlier state (2026-12-01): quality part built, 7 arms "validated" (by apply_sweep_config only); the cost-scaling script not built | 2026-12-02 |
| B7 contrastive losses, all of them again | **02_12 rerun (transformer-only, 27/27 ok) read 2026-12-02 evening**: ring NCE active (kept 1.0), no term helps t_window (best ties: ring 0.1 0.946, context NCE 0.1 0.943 vs 0.948); dual tasks cancelled, dual rows open. Before: **full rerun built 2026-12-02, to submit into `MA/02_12_results/bench_contrastive`**: dual arms unmasked + window 100 um (the user: the better option of B5's follow-up), transformer-only ring NCE with `ring_inner_hops: 2` (fork guard added). First run (30_11_results) **run + read 2026-12-02** (job 44156911, 54/54 ok; notes.md 2026-12-02): no term helps the transformer-only model; ring NCE was a NO-OP on it (inner radius 0 -> empty core); the dual arms ran the OLD config (mask on, window 300 um: the cluster's make_bench_yaml.py predated the 12-01 change). Earlier state: built, dual arms switched to `dual_unmasked` locally 2026-12-01 | 2026-12-02 |
| B5 combinations (`pe_combo`: window + Fourier / RoPE / coordinates, transformer-only) | **run + read 2026-12-02 evening** (job 44176277, 9/9 ok): t_window_fourier 0.965 [0.963, 0.967] beats t_window 0.948 beyond the slide CI, no class loses: adoption rule MET; RoPE 0.945, coordinates 0.940 | 2026-12-02 |
| B5 matched (`pe_matched`: dual with center_qk + raw own-cell skip, mask on `dm_` / off `dmn_`) | **run + read 2026-12-02 evening** (job 44176629, 60/60 ok; read from the report log, results folder not copied locally): dmn_window 0.911 (dn 0.929), programmes 0.752 (dn 0.709), 8 / 14 / 2; still below t_window 0.948 / 0.790 | 2026-12-02 |
| B6 / B7 final (`attention_final`, `contrastive_final`: final encoding window + Fourier; B7 with the matched dual dmn_) | **B6f run + read 2026-12-02 night** (job 44191639, 15/15 ok): dense 0.965 = top-k 0.965 = entmax 0.963 (tie in every class; dense most seed-stable on the dense class, 0.937 sd 0.005, best dense readouts), hierarchical 0.940 (memory 1.77 GiB with Fourier), Exphormer 0.810; FINAL_ATTENTION = dense (unchanged). **B7f built, not run**: submit as is (18 arms x 3 = 54 runs); see "Read 2026-12-02 night (B6 final)" | 2026-12-02 |
| B8 flow domains: (a) as built + (b) IG variant, synth then legnini | planned | 2026-11-30 |

## B1 -- synthetic benchmark (synth_spot): one table, one figure

**Question:** which model recovers the planted interactions best, judged by one shared protocol.

**Rows**
1. Baselines: gene mean, kNN smoother (32 / 128), `ref_own+context` ridge; for rankings within-type Moran and the neighbour ridge; the
   oracle ridge as the upper bound.
2. **Original prototype = the version that existed when the user started** (the user, 2026-11-30: "the version I was supposed to
   improve"), unchanged: its own task, long-range mask, sliding windows, relevance net flow. Candidate commit: upstream `c98a307`
   (2026-09-08, merge of PR #68), the last commit before the user's first (`da8111e`, 2026-09-11). The cluster's older checkout
   `MA/interscale` ("Aug 2026") may be this or older: **pin the hash with the user**.
3. Current upstream prototype (`upstream/main`, `039d6d8` on 2026-11-23): optional, worth a row (the user) since upstream changed meanwhile.
4. Improved prototype: spatial context + masking = `proto_ch_pe` (channel masks + distance window); `proto_ch` (masking only) as the step
   in between. Checkpoints exist (`compare_synth`).
5. Best transformer-only: the per-dataset combination of per-head biases and spatial encodings that worked (user, 2026-11-30: "it depends
   on the dataset"). On synth_spot my candidates from notes.md "Major improvements": per-head distance window (`pe.distance.kind: scales`)
   + raw own-cell skip (0.909 +- 0.003 under programme masking), and the read-out `ir_ch` for the rankings. **The user names the combination.**
6. Other methods: Steamboat, GITIII (`benchmark` env); AMICI if it can be made to work; NCEM is very relevant (the within-type residual
   framing, linear vs nonlinear); optionally a model-free bivariate baseline (neighbour cross-correlation of all gene pairs / LIANA+
   bivariate) and MISTy. Not to be fixed now (user).

**Columns** (mean +- sd over 3 seeds, twin beside each trained row)
- Reconstruction of hidden programmes (centred cosine), mean and per class (short, mid, rings, directional, dense, sparse, rare).
- Sender recovery top-5: each model's own readout and IG.
- Gene rankings: drivers / pairs / responders AUPRC, AUROC_hard (region and spatial-only genes as negatives).
- Local / global: does the far ranking recover the planted bands.
- Cost: time per epoch, memory.

**Caveats**
- Training tasks differ (programme masking, channel masks, the original task). Every row is evaluated by the same protocol
  (programmes hidden at test time + E7 rankings); each model trains on its own best task. Say so in the caption.
- Steamboat / GITIII need cell types; synth_spot has none (obs: region, is_S1-4, receiver flags, ...). Planted roles as types leak the
  answer; Leiden clusters on expression are realistic. User's call.
- Their outputs are scored only where they overlap ours (gene-pair and sender -> receiver rankings); check what each package returns
  before mapping.
- The original model is expected at the gene-mean floor (as on CosMx, 2026-11-11): a valid row, the starting point.

**Figure:** grouped bars of 3-4 headline metrics, one bar per method; the full table in the text or appendix.

## B2 -- legnini: prototype vs best transformer-only

Checkpoints: `MA/25_11_results/compare_legnini` (`proto_ch`, `proto_ch_pe`, `ir_ch`; seeds 42 / 43; 300 epochs, width 32, window
15-1000 um). Evaluation only; a third seed per arm would meet the 3-seed rule. Add the original prototype if B1's training recipe
carries over.

- **Attribution flows:** all-cell IG maps for both models, SHH and Ctrl section. Positive control from the design: net out on the SHH
  source cells in the SHH section and not in Ctrl, and decay with distance from the source. Earlier legnini maps were seed-unstable:
  read the ensemble or report the instability.
- **Moran's I:** per-gene locality rank (the user's definition, rank of the relative drop) against each model's own split: the
  prototype's two decoders vs `ir_ch`'s distance permutation (V2). Read so far: `ir_ch` agrees (+0.32 / +0.44, twin -0.18), the
  prototype's heads carry no locality. One scatter per model.
- **Embeddings:** linear probes for distance to the source and condition (design variables, not derived from expression); domain
  labels from markers only as description (they are what the model reconstructs); CKA between the prototype's local and global
  embedding; one UMAP per model.
- **Genes needed:** `slurm/November/shh_targets.txt` (Legnini et al. 2023; classes source / induced / depleted / readout / positional,
  near / mid / far by eye from Fig. 3i): **user to confirm**, then copy to `MA/shh_targets.txt`. The source cells are located by SHH
  expression: confirm that this is the right marker (or whether the construct has a reporter).
- Limit: one test section per condition.

## B3 -- vannan: looking for biology

The user checks vannan in the coming days; this section is my proposal, to revise after their look.

- What exists: ceiling run 4 (nothing beyond ~100 um; IFIT1 the one far candidate; best-explained genes form IFN-response, airway
  secretory, fibrosis and lymphoid-aggregate niches); typeres ranking seed-stable (C1 0.551), `ir_c_ktype` not (0.446); the twin
  reproduces most top sender-type pairs; LR support null. Whole samples hit 11 h: run on tiles.
- Model: typeres + the read-out with type keys; 3 seeds + twin; read as trained minus twin.
- Contrasts: Disease vs Control; more vs less affected within patients (9 patients with paired samples: removes the patient effect);
  aggregated by the given niches (TNiche / CNiche).
- IPF positive controls (check the 343-gene panel first): CTHRC1+ fibroblasts beside aberrant basaloid / transitional epithelium;
  SPP1+ macrophages near fibroblasts; TGF-beta -> collagen genes; CXCL13 -> B cells in lymphoid aggregates; IFN-response neighbourhoods.
- LR databases: LIANA+ (rank aggregate per type pair + spatial bivariate; consensus resource restricted to the panel) as the classic
  tool; compare its top pairs with the model's against expression- and distance-matched nulls; a ligand -> target prior (NicheNet)
  fits a receptor-poor panel better. Expect the CosMx LR null.

## B4 -- the dual -> transformer-only step in the text

Name it once: "transformer-only model" (`GlobalModel`) vs "dual model"; "global-only" misleads (the windowed heads read local senders).
- 1.7: end on the open questions (does the global component add to the local one; can its output be split by distance).
- 2.6, first paragraph: why the GCN was dropped, each reason with its number: the dual model's heads carry no distance (local share
  0.48-0.50); near visible cells the global embedding copies the local one (CKA 0.93); a windowed head selects one sender, a mean GCN
  cannot (short range 0.95-0.97 vs 0.56-0.68); one prediction split exactly by sender distance (local / global as ranges, not modules).
- 3.1 + B1: the turning point, with the honest caveat: prototype + window comes close on rankings (pairs 0.147 vs 0.156), so most of
  the gain is position; dropping the GCN buys readability, single-sender selection and simplicity.
- 4.2: split by distance rather than by module; what the dual model would need to become readable.
- Optional figure: the development path (original dual -> + masking -> + position -> transformer-only -> read-out), one headline number
  per step.

## Decisions of 2026-11-30 (second round)

- **Very old model** = the dual model without any improvement: no long-range mask, no positional encoding; the seeding fix is fine, so it
  trains in the fork with c98a307's defaults (not on the c98a307 code). c98a307 defaults, read from git: `n_embed` 16, GCN hidden 256 / 2
  layers, transformer 4 heads / 2 layers / ff 256 / dropout 0.1, `long_range_attention` False, loss `GaussianNLL`, lr 1e-3 cosine warm-up
  20, 100 epochs with early stopping (patience 5, min 40), node masking 0.2. No legnini yaml in that commit.
- **Improved prototype** = the classic dual model + positional encoding with the updated (channel) masking = `proto_ch_pe`.
- B5: the per-head distance window is the tenth arm; the dual model runs with the long-range mask on.
- B7: compare every contrastive term again (synth / legnini only, cheap). If one is better, it is used ("we use what is best").
- B8: (a) + (b), validated on synth, then legnini.
- Error bars: bootstrap over test slides, pooled over seeds (95 % percentile CI); tables mean +- sd over seeds plus the CI.
- Other methods (Steamboat, GITIII, AMICI, NCEM) later, together.
- New: attention mechanisms (dense, sparse, linear) get a comparison like B5 that explains the choice (B6).
- Read line (the user prefers the iterative approach): each step fixes the winner of the step before (PE -> attention -> contrastive),
  so the thesis reads as one ladder.

## Decisions of 2026-11-30 (third round)

- Very old model: the **August state** (`5f87a57`, 2026-08-19, the user's local `interscale` checkout) with its legnini config
  (`git show bab7ca6^:config_files/legnini_example.yaml`): dual linear decoders, node masking 0.3, radius 200 (legnini), `max_seq_len`
  4299, no long-range mask, no PE, `n_embed` 16, seed 44; loss **MSE** (the config had SmoothL1; the user's call). Trained in the fork
  (seeding fix fine).
- 300 epochs everywhere (ask SLURM for enough time).
- Thesis order: B5 on both models, then the switch argument, then B6 / B7 on the transformer-only model (can change later).
- B7: the contrastive terms are **auxiliary** (added to the reconstruction loss with a weight), on both models (main text transformer-only,
  dual as one row per term); two weights per term (0.1, 1) so "no help" is not a weight artefact.
- Context NCE on synth_spot: `match_composition` False (no cell types); ring NCE: dual first, transformer-only if it runs.

## Build (2026-11-30)

One family of files, flat in `notebooks_and_scripts/slurm/November/`: `make_bench_yaml.py {pe,attention,contrastive}` (arms, runs,
`--check` validates every arm's config locally), `bench_synth.py` (sweep script: programme evaluation + `bench_common` hook),
`bench_common.py` (hook: per-slide head scores for the bootstrap, `extra_common.attention_read` (head-mean top-5 by class), `ig_planted`
(IG top-5 by class), timing), `bench_job.sbatch`, `bench_submit.sh`, `bench_read.py` (tables mean +- sd over seeds + 95 % bootstrap CI over
test slides, bar plots). Results `MA/30_11_results/bench_<job>/`.

## B5 -- positional encodings

Arms: none, naive (raw coordinates), sinusoidal, LapPE, RWPE, distance (learned bias per distance bin), spectral, Fourier, RoPE, per-head
distance window (`pe.distance.kind: scales`). Models: dual (long-range mask on; the encodings enter the transformer only) and
transformer-only. Task: programme masking on synth_spot (earlier PE rounds under cell masking all converged to the gene-mean floor, so they
cannot rank encodings). 3 seeds + twins. Criteria used before (2026-10-10 model-free; rounds 1-2 on 2026-10-12; programme masking from
2026-10-20): val SCE vs floor, attention uniformity, planted-edge AUROC by range, probes with a PE-only column, per-programme centred
cosine. Proposed now, simple:
1. Properties table (model-free; also the definitions table): node encoding or attention bias, invariances, sees direction, lattice
   behaviour (LapPE degenerate on square slides, RWPE 40 distinct values, centring moves with crops), PE similarity vs distance (figure exists).
2. Reconstruction by programme class (short, mid, rings, directional) and mean.
3. Does attention use position: head-mean sender top-5 vs twin, attention span.
4. Cost per epoch and memory.

## B6 -- attention mechanisms

Available in the fork: dense (vendored), fused (exact dense, memory-efficient), Performer and linear (kernel / linear), Exphormer (sparse
graph), top-k and entmax (sparse normalisers), hierarchical routed (coarse-to-fine). Constraint: the per-head distance window needs dense or
pair forms (dense, fused, Exphormer, hierarchical; not Performer / linear), so the linear arms run with the best encoding they support;
that is itself part of the argument. Two parts: quality on synth_spot (as B5's criteria) and cost scaling (time and memory per step vs
cells, 2.5k -> 100k; earlier: dense 127 s per training step and 41.7 s per evaluation pass on a 100k-cell section, 5.6 GiB, vs 1.2-2.1 s routed;
backends did not change reconstruction, hierarchical within 0.01 of dense).

## B7 -- contrastive losses

State before: VICReg, context NCE, ring NCE built 2026-09 for the dual model on synth_data_0; one real run (2026-09-18) whose probes settled
nothing; never run under a task that shows communication. Combination with PEs: technically orthogonal (encodings act on the input /
attention, the terms on embeddings through the loss), but the terms predate programme masking, the window and the read-out: smoke-test
every combination before the job. Known constraints to check: context NCE matches negatives on cell-type composition (synth_spot and legnini
have no cell types: run without composition matching or with region, and say so); ring NCE defines its pair by the GCN / mask reach;
VICReg's invariance term needs two dropout views (2 passes).

## B8 -- flow domains

Code: `evaluation/flow_domains.py` + `slurm/November/flow_pipeline.py` / `_read.py` / `.sbatch` (2026-11-12, 8 tests, never run on a trained
model). It needs a sender x receiver matrix (relevance by the masked loss's gradient, or head-mean attention); the all-cell IG map has only
out / in per cell. (a) Run as built on synth (windowed checkpoints, 3 seeds + twin), validated against planted senders / receivers; (b) our IG
variant: grid IG net = out - in (exactly the midpoint divergence), domains and roles from it (no per-label vector fields: no pairs). Then the
variant(s) that pass on legnini.

## Open points (user)

1. Pin the original prototype's commit (`c98a307`?) and whether the current upstream gets a row.
2. The best transformer-only combination per dataset.
3. Other methods on synth: labels for Steamboat / GITIII; AMICI / NCEM later.
4. vannan after the user's look.
5. Confirm the timeline (submit by 12-02, read by 12-04).
6. Confirm `shh_targets.txt` and SHH as the source marker.

## Build notes (2026-11-30)

- Config validation does not build the model: whether `linear` / `performer` take the Fourier bias, the hierarchical routed arm on synth_spot,
  and the contrastive terms under programme masking show only at build time. `bench_submit.sh` therefore runs a 2-epoch smoke of every arm
  first and starts the array only if it passes (`afterok`).
- Head names: `global` is the headline for both models (the dual model's global head, as in the earlier joint_* reads); the dual model's
  `local` head is read too (`cosine_local`).
- Bootstrap: the seeds share the 8 test slides, so a resample draws slide indices once for every seed; estimate = mean over seeds of the
  slide mean. Cost (epoch seconds, peak GiB) has sd over seeds only.
- Not built yet: B1 (synth benchmark incl. the very old model), B2 (legnini), B6 cost scaling, B8 (flow domains on current checkpoints).

## B5 read (2026-12-01)

Results `MA/30_11_results/bench_pe/` (local `/home/lehnerl/Arbeit/results/bench_pe/`). Full verdicts in notes.md (2026-12-01 entry).
- Ranking (transformer-only / dual): none 0.416 / 0.527, LapPE 0.413 / 0.527, RWPE 0.417 / 0.523, sinusoidal 0.511 / 0.586, naive 0.617 /
  0.726, RoPE 0.721 / 0.835, spectral 0.768 / 0.830, distance 0.779 / 0.845, Fourier 0.785 / 0.846, **window 0.948** / 0.852. Bar 0.682,
  oracle 0.995. Seeds tight for pair encodings.
- WINNER = window stands; B6 / B7 run as built.
- Caveats for the text: (1) the short-range failure of profile / Fourier / RoPE is partly their default resolution (16 knots over 6.9 mm;
  wavelengths from 200 um on a 100 um lattice); (2) dual and transformer-only windows differ by design (300 vs 100 um start, mask on);
  (3) dual IG short = GCN structure (twin 0.646); (4) epoch time is the last epoch only.
- Optional follow-ups (cheap, ~10 min per run): `t_distance` with `max_dist` ~1000 um (or more knots) and Fourier / RoPE from 100 um, to show
  whether the window's lead is its shape or only its scale; reference line (own+context 0.682) in the bar plots; more IG steps.

## B5 follow-up (`pe_followup`, built 2026-12-01, not run)

The user asked for the resolution check and, for completeness, the dual model with the long-range mask off. 14 arms x 3 seeds = 42 runs
(+ 14 twins), ~20 min each; `bash slurm/bench_submit.sh pe_followup` (smoke first). Results `MA/30_11_results/bench_pe_followup/`; the report
reads it together with `bench_pe` (make_bench_yaml.READ_WITH), one table and one plot per metric.
- `t_distance_fine`: profile with 71 knots over 7000 um (a knot every 100 um, whole slide; B5: 16 over 6930, ~460 um). The lookup costs the same.
- `t_fourier_fine`, `t_rope_fine`: wavelengths over the window's range, 100-3000 um (B5: 200 um to 2x the diameter). Same range as the
  window, different form. Reading: a short-range gain means B5's gap was resolution; none means the window's shape (one Gaussian per head,
  a prior from step 0) is what matters. Caveat: a 100 um wave aliases on the 100 um lattice along its axis (one of 16 scales).
- `dn_<enc>`: dual model, long-range mask OFF, all ten encodings at the B5 defaults; window from 100 um (unmasked heads can read near keys).
- `dn_window300`: mask off, window from 300 um. It splits d_window -> dn_window into the mask (d_window -> dn_window300) and the window's
  start (dn_window300 -> dn_window).
- Checked locally: each dn_ arm differs from its B5 d_ arm only in `long_range_attention` and `scale_min_um` (dn_window300: the mask
  alone); each _fine arm differs from its B5 t_ arm only in the resolution keys. The defaults written into every arm equal the base yaml
  (16 knots, max_dist 0, Fourier / RoPE 200 / 0), which the B5 logs confirm (200-13859 um, max_dist derived).
- Not checked locally: building the model (the smoke does). IG steps stay at 5 so the IG columns compare with B5.
- **`tp_window`** (added 2026-12-01, the user): transformer-only with fixed PCA tokens in place of its learned linear map, otherwise
  `t_window` (window 100-3000 um, raw own-cell skip, learned fill). Question: purely learned tokens vs a PCA input (the route of the
  earlier `global_pca` / `response_masking` `pre_pca_*` / `synth_spot_window` `pca_dist_m11_skipraw` runs: `type_gex_embedding:
  Precomputed`, no code change). PCA: `bench_common.add_visible_pca` (`PREPARE_ADATA`, pe_followup only), n_embed components of
  `log1p_norm` over the visible genes, fitted on the training spots, recorded for the fork's leak guard (hook tested on toy data: hidden
  genes left out, guard passes, PCA unchanged when the hidden genes change). Prior evidence: 0.539 vs 0.909 learned (2026-10-25, 100-1000 um).
  The bench's expression-space IG is skipped for it (fixed tokens); the sweep's sender influence integrates in token space.
- **`ts_window`** (added 2026-12-01, the user): the same on scVI tokens (`latent_obsm_key: X_scvi`): scvi-tools SCVI defaults, n_latent =
  n_embed, on the visible genes' raw counts (`layers['raw']`) of the training spots, latent mean, no batch key, max 400 epochs with early
  stopping, seed 0 (as synth_spot_window, 2026-10-25: 0.385 there). Trained only by a run that reads it; saved under
  `RESULTS_DIR/embeddings/X_scvi.npz`, so the smoke job's fit serves the array's three seeds (with `NO_SMOKE=1`, or if a task starts
  before the file exists, a seed may fit its own: not bit-reproducible on a GPU). Hook paths tested on toy data (5 epochs). 16 arms, 48 runs.
  - A dual-model PCA arm (GCN replaced) was built and reverted the same day: it needed the disabled `Precomputed` local component wired up
    (global_plan Stage B1, parked); the user wanted the transformer-input comparison, not the local slot.

## B5 follow-up read (2026-12-01)

Full verdicts: notes.md, 2026-12-01 "B5 follow-up" (a new entry; it corrects the B5 entry's resolution caveat).
- Resolution: no gain (fine arms short 0.010-0.019; Fourier / RoPE lose overall). The window's lead is a localising prior from step 0.
- Mask: dual + window unmasked 0.929 (short 0.979) vs 0.852 masked; the start 300 -> 100 um carries +0.070, the mask alone +0.007.
  Unmasked, Fourier / RoPE learn short range in the dual (0.973 / 0.869), not in the transformer-only model.
- Tokens: transformer-only + window on PCA 0.601, on scVI 0.354, learned 0.948; attention finds the sender, the fixed token lacks its gene.
- B4 framing to revise: the dual's B5 gap was mostly the long-range mask; transformer-only keeps long range (0.758 vs 0.615) and dense.

## Decisions of 2026-12-01 (the user)

1. No row for the current upstream. The original prototype is the one already defined here: the "very old" model of the third round
   (August state 5f87a57 with its legnini config, MSE, trained in the fork).
2. The best transformer-only combination: the PE setting is settled (per-head window, learned tokens); attention (B6) and losses (B7) next,
   then pick.
3. Labels for Steamboat / GITIII on synth: TBD.
4. **Timeline: draft by Mon 2026-12-07; reading and correcting until 2026-12-14.**
5. SHH targets: TBD (soon).
- IMC dropped for now; vannan this week; semi-synthetic legnini (C12) skipped; the vector-field chapter's parameters: the user updates.
- Order: B7 dual arms updated (done), then the user runs B6, B7 and B2.
- B2 status found 2026-12-01: no B2 job exists; on the 2-seed `compare_legnini` checkpoints the split + Moran's I (11-26), all-cell IG maps
  (11-27), E7 rankings (11-27) and the SHH-set read (11-28) already ran. Missing: a third seed (retrain via the split job, then rerun the
  readouts) and the embedding readout (probes for distance to the source and condition, CKA, UMAP; not built). Asked the user which.

## B2 third seed (built 2026-12-01, not run)

The user: add a third seed (time is not an issue on legnini); the embedding readout waits for the final legnini / vannan model.
Seed 44 added to the three lists the legnini jobs read: `make_compare_yaml.LEGNINI_RUN_SEEDS` (training sweep, rankings), `ir_legnini.SEEDS`
(the IG-map job's base), `extra_job.py`'s split branch (legnini only; synth / CosMx stay at 42 / 43). Resolved locally: the split and
ranking jobs list 9 runs (or the 3 new ones with INTERSCALE_RUNS), the IG map 3 ir_ch seeds (or ir_ch_s44 with ATTR_RUNS); configure passes
for split_legnini, allmap_legnini, compare legnini and its condition split. The twins stay at seed 42 (already read).
Order (cluster): (1) `INTERSCALE_RUNS=proto_ch_s44,proto_ch_pe_s44,ir_ch_s44 bash slurm/extra_submit.sh split_legnini` (trains the three,
then their split readout); after it: (2) `bash slurm/extra_submit.sh split_legnini read`; (3) `INTERSCALE_RUNS=... bash
slurm/compare_submit.sh legnini`; (4) `SPLIT=condition INTERSCALE_RUNS=... bash slurm/compare_submit.sh legnini`; (5) `ATTR_RUNS=ir_ch_s44
bash slurm/attr_submit.sh allmap_legnini`; (6) legnini_truth.py as before (SHH list still to confirm).

**2026-12-01, later (the user):** B2 is to use the final model, so the order is B6 / B7 -> pick the final transformer-only model -> build its
legnini arm (the synth window 100-3000 um on a 100 um lattice does not carry over: legnini cells are ~11 um apart, ir_ch used 15-1000 um) ->
train it x 3 seeds with the prototypes' third seed -> every readout (split, rankings, condition split, IG map with the SHH control, embeddings).
The run order above (seed 44 of ir_ch) is superseded; only `INTERSCALE_RUNS=proto_ch_s44,proto_ch_pe_s44` may run early.

## B6 fix (2026-12-02)

The first B6 submission (smoke 44156876) stopped at sweep_common's arm check: `arm 'hierarchical_s42' is not a config None can run:
...hierarchy: no coarse level (levels and cells_per_cluster empty) leaves prior_mode nothing to read.` The array and the report were held
afterok on the smoke, so they never started (DependencyNeverSatisfied). Three faults, all in `slurm/November/make_bench_yaml.py`:
1. `ATTENTION["hierarchical"]` set only `kind: coarse_to_fine` and `candidates.mode: routed`, no coarse level. Now `HIERARCHICAL`: synth_spot
   Stage A's levels [16, 256] (regions of ~156 spots, clusters of ~10; hier_none 0.939 vs dense 0.947 there) with CosMx `hier_none`'s routing
   (prior none, readout concat, routed top-8 / 8, cap 512 keys per query; the config that ran on CosMx and in typeres). The routed screen on
   synth (`scr_rt*`, soft prior) was never read, so no synth routing setting had evidence. A cell reads ~16 clusters of ~10 spots.
   Every B6 arm now sets the same hierarchy keys (`HIER_OFF`, the fork's defaults) so the hierarchical arm's keys cannot leak.
2. `linear` (elu+1) carries no attention bias and no RoPE (`_validate`: no exponential for a bias to act on), so `linear` + Fourier would
   have been refused next. `BACKEND_ENCODING`: Performer keeps Fourier (B5 0.785, the best after the window); linear gets `naive` (B5's best
   node encoding, 0.617). Either way the linear backends run without the window: that is part of the B6 argument.
3. The cause of both reaching the cluster: `make_bench_yaml.py --check` applied the arms with `apply_sweep_config` only, which skips the
   fork's `_validate` (hierarchy and backend-bias checks); the smoke runs `_validate`. `check()` now calls `_validate` too.
Checked locally 2026-12-02: `--check` with `_validate` on all four jobs (attention 7/7, contrastive 18/18, pe 20/20, pe_followup 16/16; the three
that already ran on the cluster pass, so the stricter check refuses nothing that runs); longest checkpoint name 218 characters; fork tests
`test_attention_backends.py -k "linear or performer"` (30 passed) and `test_hierarchical_attention.py -k routed` (22 passed). Not checked
locally: building the B6 models on synth_spot (the smoke does, 2 epochs per arm).
Resubmit: copy `make_bench_yaml.py` and `bench_synth.py` (docstring) to MA/scripts; `scancel` the held `bench_attention` array and
`bench_attention_report`; `cd $MA && bash slurm/bench_submit.sh attention`.

## B7 read (2026-12-02)

Results `MA/30_11_results/bench_contrastive/` (local `/home/lehnerl/Arbeit/results/bench_contrastive/`), 54/54 runs + 2 twins. Verdicts in
notes.md (2026-12-02). Centred cosine on hidden spots, 3 seeds; bar ref_own+context 0.682 overall, programme bar mean 0.685; oracle 0.995.

| arm | all | short | mid | rings | long range | dense | programmes W / T / L (mean) |
|---|---|---|---|---|---|---|---|
| t_none (= t_window) | 0.948 | 0.991 | 0.903 | 0.964 | 0.759 | 0.841 | 11 / 13 / 0 (0.790) |
| t_vicreg 0.1 / 1 | 0.901 / 0.781 | 0.978 / 0.888 | 0.238 / 0.243 | 0.939 / 0.803 | 0.705 / 0.603 | 0.678 / 0.675 | 8/15/1 (0.725) / 6/13/5 (0.675) |
| t_context_nce 0.1 / 1 | 0.946 / 0.896 | 0.989 / 0.977 | 0.881 / 0.431 | 0.962 / 0.925 | 0.752 / 0.733 | 0.878 / 0.683 | 11/13/0 (0.792) / 8/15/1 (0.740) |
| t_ring_nce 0.1 = 1 (no-op) | 0.950 | 0.990 | 0.915 | 0.965 | 0.759 | 0.859 | 11/13/0 (0.793) |
| t_all 0.1 / 1 | 0.897 / 0.646 | 0.977 / 0.164 | 0.243 / 0.265 | 0.933 / 0.775 | 0.702 / 0.551 | 0.683 / 0.676 | 8/15/1 (0.724) / 4/13/7 (0.600) |
| d_none (mask ON, window 300) | 0.845 | 0.695 | 0.658 | 0.953 | 0.543 | 0.751 | 6 / 11 / 7 (0.663) |
| d_vicreg 0.1 / 1 | 0.781 / 0.527 | 0.668 / 0.018 | 0.291 / 0.130 | 0.895 / 0.577 | 0.343 / 0.212 | 0.677 / 0.652 | 2/12/10 (0.563) / 0/4/20 (0.389) |
| d_context_nce 0.1 / 1 | 0.842 / 0.786 | 0.692 / 0.662 | 0.717 / 0.604 | 0.951 / 0.894 | 0.565 / 0.491 | 0.752 / 0.703 | 6/10/8 (0.666) / 3/12/9 (0.612) |
| d_ring_nce 0.1 / 1 | 0.854 / 0.832 | 0.715 / 0.711 | 0.829 / 0.658 | 0.947 / 0.940 | 0.613 / 0.504 | 0.782 / 0.699 | 9/8/7 (0.699) / 6/10/8 (0.640) |
| d_all 0.1 / 1 | 0.773 / 0.460 | 0.667 / 0.304 | 0.329 / 0.127 | 0.884 / 0.532 | 0.343 / 0.225 | 0.679 / 0.656 | 2/13/9 (0.564) / 0/5/19 (0.398) |

Two faults to state before any reading:
- **Ring NCE never acted on the transformer-only model.** Its inner radius is derived from the local component's reach
  (`ring_inner_hops: 0` -> `local_reach_hops` = 0 without a GCN); `ring_membership` excludes the centre from the core, so the core is empty,
  `usable_anchors` drops every anchor and the term returns 0 (logs: `val__ring_nce_kept 0.0`, `val_ring_nce 0.0`; train loss 0.037 = t_none's).
  t_ring_nce w0.1 and w1 are identical to three decimals; they differ from t_none only through the projector's parameters drawn at build time
  (a different initialisation). `t_all` is therefore VICReg + context NCE. The fork's comment in `RingNCE.__init__` ("0 ... makes the core the
  anchor alone") contradicts `ring_membership` ("both exclude the centre"). Not fixed (fork change; to decide): refuse ring_nce with an empty
  core, or give the transformer-only model a configured inner radius (e.g. `ring_inner_hops: 2`, the GCN's reach).
- **The dual arms are the masked dual (long-range mask on, window 300-3000 um), not `dual_unmasked`.** Run table: `lrm on`, checkpoint
  prefixes `...g300-3000_var-ctr+lrm...`; d_none 0.845 / short 0.695 reproduces B5's d_window (0.852 / 0.704), not dn_window (0.929 / 0.979).
  The cluster's make_bench_yaml.py predated the 2026-12-01 change; the local one builds the unmasked arm. A rerun into the same results
  folder would REPLACE these (sections and extra_tables are keyed by run name): rename the arms (e.g. `dn_*`) if both are wanted.

Ladder decision: no contrastive term beats t_none, so the final transformer-only model is t_window without auxiliary terms (B6 still to
read, its `dense` arm is the same model).


## B6 / B7 rerun into 02_12_results (built 2026-12-02)

The user, 2026-12-02: B6 and B7 go to a separate folder, `MA/02_12_results` (the 30_11 contrastive read stays where it is). The dual model
runs with the better long-range-mask option of the B5 follow-up; ring NCE is tested on the transformer-only model; the fork is updated.
- **Folder:** `make_bench_yaml.OUT_BY_JOB` / `results_dir(job)` (pe, pe_followup: 30_11_results; attention, contrastive: 02_12_results;
  `BENCH_OUT` overrides all). Checkpoints (`model.save`), bench_synth's RESULTS_DIR, bench_job.sbatch's RESULTS and bench_submit.sh's message
  all read it; nothing hard-codes the date folder any more.
- **Mask: off for the dual** (`dual_unmasked`, window 100-3000 um, = B5 follow-up's dn_window). Evidence (B5 follow-up, 3 seeds): overall
  0.852 -> 0.929, short 0.704 -> 0.979, programme mean 0.681 -> 0.709 (same 6 / 11 / 7), within receivers 0.731 -> 0.780; no encoding loses
  beyond noise without the mask (largest drop sinusoidal 0.586 -> 0.579); mid 0.774 -> 0.853; the one cost is dense, 0.767 -> 0.712.
  The local head is unchanged (0.495 -> 0.504). This was already the local B7 definition since 2026-12-01; the 30_11 run had the stale copy.
- **Ring NCE on the transformer-only model:** `optim.contrastive.ring_inner_hops: 2` on every t arm (`RING_INNER_HOPS_T`), 0 (derived = 2)
  on every d arm: the same ring (hops 3-6, `ring_outer_hops` 6) and core (hops 1-2) for both models. Fork: `RingNCE` refuses a 0-hop core
  (contrastive_plan.md, 2026-12-02); `make_bench_yaml.check` refuses ring NCE on a GlobalModel at 0 hops (the fork's guard needs the built
  model). The run does not need the fork change: an explicit radius works on the old fork too (it only warns there).
- All of B7 reruns (18 arms x 3 seeds + 2 twins), not only the changed arms: one folder, one job, one read.
- Checked locally: `--check` (with `_validate`) on all four jobs, 61 arms valid; the B7 arms print lrm off, window 100-3000, inner 2 / 0,
  save paths in 02_12_results; with RING_INNER_HOPS_T = 0 exactly the four t arms carrying ring NCE are refused; both shell files parse.
- Submit (from MA): copy `make_bench_yaml.py`, `bench_synth.py` -> MA/scripts and `bench_job.sbatch`, `bench_submit.sh` -> MA/slurm (all four
  moved to `notebooks_and_scripts/slurm/December/` 2026-12-02, the new folder for cluster scripts; their imports stay in November); sync the
  fork (aux_losses.py guard; optional for these runs); `scancel` the held bench_attention array + report; then `bash slurm/bench_submit.sh
  attention` and `bash slurm/bench_submit.sh contrastive`.
- Contrastive terms stay auxiliary (decision of 2026-11-30, third round). A contrastive-only arm (pretrain, then a linear decoder on the frozen
  embedding) is not built; see the answer to the user on 2026-12-02.

## Class correction (2026-12-02)

`cosine_long_range` / `cosine_short` of every bench report so far (B5, follow-up, B7 30_11) put S3/S4>R3/R4 under long range; corrected
values in notes.md 2026-12-02 ("Correction: ..."). Fixed in `slurm/December/bench_common.py` (class by responses) and `bench_read.py`
(`CLASS_FIX` on read, for runs already evaluated). Copy both to MA/scripts before the B6 / B7 report jobs run, or rerun the reports
(`STEP=report`). The thesis PE figures recompute the classes themselves (master_thesis/figures/scripts/pe_data.py).

## B5 combinations (`pe_combo`, built 2026-12-02, not run; low priority)

The user asked whether the window had ever been combined with another encoding: never on the transformer-only model (one dual arm,
`add_ctx_fourier_dist`, 2026-10-24: mask on, window from 290 um, 1 seed, read only for the split). Built: the window plus one encoding
that carries what it cannot -- direction (Fourier, RoPE: the offset vector; the window is isotropic) or absolute position (coordinates).
Distance profile / spectral left out (functions of distance, redundant). 3 arms (`t_window_fourier`, `t_window_rope`, `t_window_naive`)
x 3 seeds = 9 runs (+ twins), each differing from B5's t_window only in the added encoding (checked); resolutions at the B5 defaults.
Results `MA/30_11_results/bench_pe_combo/`, read with bench_pe (READ_WITH). ONE job, runs in turn (user): `cd $MA && SEQUENTIAL=1 bash
slurm/bench_submit.sh pe_combo` (bench_job.sbatch STEP=sequential: GPU check, smoke of every arm, each run in its own process through the
array path, then the report; ~15 min per run, ~3 h; SEQ_TIME overrides the 10 h limit). Checked locally: _validate 3/3 (names <= 186),
the other four jobs unchanged, configure through bench_synth's __main__ for pe_combo / attention / contrastive, both shell files parse.
Decision rule (proposed): adopt a combination only if it beats t_window overall beyond the slide CI, or gains >= 0.05 on directional
without losing > 0.02 on any class; then B6 / B7 rerun with it (the user, 2026-12-02: "if better, update B6 / B7").
Files: slurm/December/make_bench_yaml.py, bench_synth.py, bench_read.py -> MA/scripts; bench_job.sbatch, bench_submit.sh -> MA/slurm.

## B5 matched (`pe_matched`, built 2026-12-02, not run)

The user, 2026-12-02: B5's t vs d comparison was confounded -- the transformer-only arms had centred queries / keys (`center_qk`) and the
raw own-cell skip, the dual arms neither (config diff t_window vs dn_window: exactly those plus dual_decoder and type_gex_embedding). Since
the work continued with the transformer-only model, the dual's transformer must be the transformer-only model's exactly; the comparison
with the original model belongs to the final results (B1), not here. Redo B5's dual side; the t_ arms stay (unchanged).
- Fork (2026-12-02): the own-cell skip on the dual model's global head (`DualDecoderCombinedModule`: `predict_parts` with the masked
  batch's raw input in the step, the clean one in `CombinedModel.get_model_output`; properties `own_cell_skip` / `own_cell_skip_input`;
  parts `context` + `own_cell`, or `local` + `global` + `own_cell` under the additive decoder). Raw input only: the dual's tokens are
  the GCN's output, so the token form stays refused. Off: identical outputs (the skip adds only a zero weight, no random draw). Tests:
  tests/test_dual_own_cell_skip.py (8; two mutants caught: the clean batch in the step, no skip at inference); nearest files 125 passed.
- Job: `MATCHED = {center_qk: True, own_cell_skip: True, own_cell_skip_input: raw}` on every dual arm: `dm_<enc>` = B5's d_<enc>
  (mask on, windows 300-3000 um) + MATCHED, `dmn_<enc>` = the follow-up's dn_<enc> (mask off, 100-3000 um) + MATCHED; 20 arms x 3 seeds
  = 60 runs (+ twins), array as B5 (~15 min per run). Results `MA/30_11_results/bench_pe_matched/`, read with bench_pe. Checked locally:
  _validate (all six jobs valid; names <= 173), config diffs (every new arm differs from its counterpart in exactly the 3 keys;
  dmn_window vs t_window only in dual_decoder and type_gex_embedding), configure through bench_synth's __main__.
- Needs the fork change on the cluster (commit + sync) before it runs. Backward compatible: off by default, outputs unchanged.
- Still confounded: B7's dual arms (`dual_unmasked`, no MATCHED; the 02_12 rerun is already queued). Their rows are secondary; a matched
  B7 dual rerun (9 arms x 3) only if the thesis shows them.
- Submit: `cd $MA && bash slurm/bench_submit.sh pe_matched` (files: slurm/December/make_bench_yaml.py, bench_synth.py, bench_read.py ->
  MA/scripts; bench_submit.sh, bench_job.sbatch -> MA/slurm).
- Thesis: Fig. A / B and the three-panel heatmap get dm_ / dmn_ in place of d_ / dn_ once read (figures/scripts/pe_style.py MODELS).
- 2026-12-02 (user): the queued B7 rerun's dual tasks were cancelled (`scancel <array>_[27-53]`, d_none_s42 ... d_all_w1_s44); its
  transformer-only tasks (0-26), B6 and the B5 report reruns kept. B7 (02_12) is read for the transformer-only model only; dual rows
  either dropped or rerun matched after `pe_matched` (user's call, open).

## Read 2026-12-02 evening (B6, B7 rerun, pe_combo, pe_matched, B5 report reruns)

Verdicts in notes.md (2026-12-02 evening). All jobs ok (logs in results/logs: B6 44173619 0-20 + smoke 44173618 + report 44173620; B7
44173648 0-26 + smoke + report; pe_combo 44176277 sequential; pe_matched 44176629 0-59 + smoke + report 44176630; B5 report 44175174,
follow-up report 44175180). B5 report rerun reproduces the thesis figure numbers (t_window long range 0.719, short 0.989).

B6 (attention backends; all with the window except Performer = Fourier, linear = coordinates):

| arm | all | short | mid | rings | long range | dense | directional | programmes W / T / L (mean) | s / epoch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.947 | 0.989 | 0.904 | 0.963 | 0.719 | 0.832 | 0.239 | 11 / 13 / 0 (0.789) | 2.43 | 1.04 |
| top-k (k 32) | 0.949 | 0.989 | 0.933 | 0.955 | 0.725 | 0.925 | 0.236 | 11 / 13 / 0 (0.801) | 2.68 | 1.18 |
| entmax (1.5) | 0.948 | 0.991 | 0.946 | 0.957 | 0.718 | 0.901 | 0.235 | 11 / 12 / 1 (0.798) | 5.80 | 1.48 |
| hierarchical (routed) | 0.929 | 0.987 | 0.882 | 0.946 | 0.720 | 0.761 | 0.231 | 11 / 13 / 0 (0.776) | 2.80 | 0.28 |
| Exphormer | 0.806 | 0.970 | 0.360 | 0.765 | 0.687 | 0.706 | 0.225 | 7 / 15 / 2 (0.722) | 3.12 | 0.25 |
| Performer | 0.472 | 0.011 | 0.192 | 0.534 | 0.698 | 0.702 | 0.225 | 3 / 14 / 7 (0.575) | 1.10 | 0.29 |
| linear | 0.626 | 0.016 | 0.174 | 0.766 | 0.698 | 0.698 | 0.246 | 5 / 13 / 6 (0.598) | 1.67 | 0.16 |

IG top-5 dense: dense 0.164, top-k 0.389, entmax 0.449; IG top-5 mid 1.0 for dense / top-k / entmax / hierarchical, Exphormer 0.222.
Epoch times are the last epoch only (noisy). The cost-scaling part (2.5k -> 100k cells) is still not built.

B7 rerun (transformer-only; ring NCE inner 2 hops, kept 1.0):

| arm | all | short | mid | long range | dense | programmes W / T / L (mean) |
|---|---|---|---|---|---|---|
| t_none | 0.948 | 0.989 | 0.905 | 0.719 | 0.849 | 11 / 13 / 0 (0.791) |
| ring NCE 0.1 / 1 | 0.946 / 0.857 | 0.990 / 0.760 | 0.898 / 0.233 | 0.711 / 0.687 | 0.843 / 0.683 | 11/13/0 (0.788) / 8/15/1 (0.705) |
| context NCE 0.1 / 1 | 0.943 / 0.895 | 0.988 / 0.973 | 0.884 / 0.367 | 0.713 / 0.692 | 0.849 / 0.682 | 11/13/0 (0.788) / 8/15/1 (0.737) |
| VICReg 0.1 / 1 | 0.901 / 0.781 | 0.972 / 0.827 | 0.235 / 0.242 | 0.662 / 0.581 | 0.678 / 0.675 | 8/14/2 (0.724) / 6/13/5 (0.675) |
| all 0.1 / 1 | 0.898 / 0.699 | 0.969 / 0.576 | 0.236 / 0.244 | 0.659 / 0.634 | 0.682 / 0.675 | 8/15/1 (0.724) / 4/15/5 (0.653) |

pe_combo (transformer-only, window + one encoding):

| arm | all [slide CI] | short | mid | rings | long range | dense | directional | programmes (mean) |
|---|---|---|---|---|---|---|---|---|
| t_window | 0.948 [0.943, 0.953] | 0.989 | 0.904 | 0.963 | 0.719 | 0.842 | 0.239 | 11 / 13 / 0 (0.790) |
| + Fourier | **0.965 [0.963, 0.967]** | 0.990 | 0.952 | 0.977 | 0.734 | 0.942 | 0.239 | 11 / 13 / 0 (0.809) |
| + RoPE | 0.945 [0.940, 0.950] | 0.989 | 0.938 | 0.961 | 0.730 | 0.824 | 0.232 | 11 / 12 / 1 (0.790) |
| + coordinates | 0.940 [0.931, 0.949] | 0.989 | 0.879 | 0.950 | 0.713 | 0.886 | 0.261 | 11 / 12 / 1 (0.793) |

pe_matched (dual, global head; overall cosine; programme mean and W / T / L vs bar; unmatched counterpart in brackets):

| encoding | dm_ (mask on) | dmn_ (mask off) | dmn_ programmes |
|---|---|---|---|
| none | 0.514 (0.527) | 0.520 (0.526) | 3 / 16 / 5 (0.652) |
| distance | 0.839 (0.845) | 0.842 (0.843) | 6 / 16 / 2 (0.716; dn 0.654) |
| spectral | 0.825 (0.830) | 0.840 (0.836) | 9 / 13 / 2 (0.720; dn 0.660) |
| Fourier | 0.865 (0.846) | 0.914 (0.927) | 9 / 15 / 0 (0.763; dn 0.738) |
| RoPE | 0.752 (0.835) | 0.776 (0.880) | 7 / 14 / 3 (0.707; dn 0.675) |
| window | 0.840 (0.852) | 0.911 (0.929) | 8 / 14 / 2 (0.752; dn 0.709) |

Local head unchanged (~0.50). Per-class (short / mid / long range) values for pe_matched are in its bench_read.md on the cluster, not read
here (not copied).

Decisions for the user:
1. pe_combo met the adoption rule -> final PE = window + Fourier. Rerun B6 / B7 with it (the user's 12-02 rule), or (proposed, ~1.5 h)
   one job window + Fourier x {dense, top-k} x 3 seeds, B7 not rerun (no term moved anything), then B2 with the winner.
2. B7 dual rows: drop (proposed: the matched-dual question is answered by pe_matched) or rerun matched.
3. Copy MA/30_11_results/bench_pe_matched and the rerun bench_pe_followup to results/ for the thesis figures (dm_ / dmn_ swap).

### pe_matched per class (copied results, 2026-12-02 late)

Centred cosine, global head, 3 seeds; unmatched (follow-up rerun, class-fixed) vs matched. Verdicts in notes.md 2026-12-02 (late).

| arm | all | short | mid | rings | long range | dense | directional | sparse |
|---|---|---|---|---|---|---|---|---|
| t_window | 0.948 | 0.989 | 0.904 | 0.963 | 0.719 | 0.842 | 0.239 | 0.839 |
| dn_window | 0.929 | 0.973 | 0.853 | 0.955 | 0.558 | 0.712 | 0.166 | 0.799 |
| dmn_window | 0.911 | 0.964 | 0.748 | 0.931 | 0.681 | 0.714 | 0.226 | 0.831 |
| dm_window | 0.840 | 0.666 | 0.687 | 0.938 | 0.702 | 0.736 | 0.227 | 0.833 |
| dn_fourier | 0.927 | 0.962 | 0.825 | 0.968 | 0.636 | 0.716 | 0.200 | 0.825 |
| dmn_fourier | 0.914 | 0.886 | 0.897 | 0.961 | 0.727 | 0.755 | 0.229 | 0.836 |
| dm_fourier | 0.865 | 0.704 | 0.845 | 0.959 | 0.721 | 0.750 | 0.230 | 0.834 |
| dn_none | 0.526 | 0.644 | 0.512 | 0.442 | 0.484 | 0.680 | 0.113 | 0.761 |
| dmn_none | 0.520 | 0.652 | 0.545 | 0.432 | 0.685 | 0.692 | 0.205 | 0.818 |

Mid-range seed sd 0.04-0.10 in every dual arm; dmn_fourier short sd 0.14 (seed 42). Thesis figure swap d_ / dn_ -> dm_ / dmn_ waits for
the user's decision (2026-12-02).

## B6 / B7 final (built 2026-12-02 late, not run)

The user, 2026-12-02: final transformer-only model = window + Fourier (pe_combo). B6 reruns as an array with it; B7 reruns in full, with the
matched dual without the long-range mask (dmn_window 0.911 > dm_window 0.840; the user: "mask off if it worked better"). The PE figures
(thesis Fig. A + three-panel heatmap) now show the matched duals and NOT the combination (text, maybe an appendix plot).
- `make_bench_yaml.py`: FINAL_ENCODING = window_fourier (`_combo(COMBOS[...])`, = pe_combo's t_window_fourier); FINAL_BACKENDS = dense,
  Exphormer, top-k, entmax, hierarchical (Performer / linear cannot carry the window: their 02_12 B6 rows stand); FINAL_ATTENTION = dense
  (the B7-final t arms' backend: SET IT to B6-final's winner before submitting contrastive_final). Jobs `attention_final` (prefix battf,
  arms = backend names, twin per arm) and `contrastive_final` (prefix bconf; `t_*` final transformer-only, ring inner 2 hops; `dmn_*` =
  dual_unmasked + window 100-3000 + MATCHED, dense, ring inner 0 = GCN reach 2; twins t_none, dmn_none), both in MA/02_12_results.
- Checked locally: `--check` (with _validate) 5/5 and 18/18 valid, names <= 227; config diffs: B6f dense = pe_combo t_window_fourier, B6f
  top-k = B6 top-k + Fourier, B7f t_none = B6f dense + ring inner 2, B7f dmn_none = pe_matched dmn_window (+ keys at fork defaults:
  hierarchy off, ring inner 0); sweep_common.configure through bench_synth for both jobs.
- bench_read: split_arm / arm_order know the two jobs (contrastive jobs ordered by their own arm table); no READ_WITH (arm names repeat
  B6 / B7's; the Performer / linear rows are quoted from 02_12 bench_attention).
- Fork fix with it (uncommitted): `_training.py` wrote the end-of-training checkpoint to `model.save + run_name + "model.ckpt"`, i.e.
  BESIDE the results folder (`.../02_12_results/bench_attentionbatt_..._model.ckpt`, 48 such files in 02_12); now `os.path.join` (inside
  the folder, where BaseModel.load's .ckpt fallback looks; plot_ranking skips `*model.ckpt`). tests/test_staged_training.py 33 passed.
- Submit (from MA): copy make_bench_yaml.py, bench_synth.py, bench_read.py -> MA/scripts and bench_submit.sh, bench_job.sbatch -> MA/slurm
  (all from notebooks_and_scripts/slurm/December); sync the fork (_training.py; optional, cosmetic); `bash slurm/bench_submit.sh
  attention_final`; after reading it, set FINAL_ATTENTION, copy make_bench_yaml.py again, `bash slurm/bench_submit.sh contrastive_final`.
  Cost: ~15 min per run; B6f 15 runs, B7f 54 runs (VICReg arms 2 passes), arrays of 20.

## Read 2026-12-02 night (B6 final)

Verdicts in notes.md (2026-12-02 night). Job 44191639 0-14 + smoke 44191638 + report 44191640, all ok; results/bench_attention_final.

| arm | all | short | mid | rings | long range | dense | directional | programmes W / T / L (mean) | s / epoch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.965 | 0.991 | 0.958 | 0.977 | 0.734 | 0.937 | 0.237 | 11 / 13 / 0 (0.809) | 2.62 | 1.05 |
| top-k (k 32) | 0.965 | 0.991 | 0.958 | 0.979 | 0.732 | 0.920 | 0.236 | 11 / 13 / 0 (0.806) | 2.80 | 1.19 |
| entmax (1.5) | 0.963 | 0.992 | 0.958 | 0.976 | 0.727 | 0.919 | 0.235 | 11 / 13 / 0 (0.804) | 6.24 | 1.49 |
| hierarchical (routed) | 0.940 | 0.989 | 0.933 | 0.956 | 0.724 | 0.777 | 0.234 | 11 / 13 / 0 (0.783) | 3.20 | 1.77 |
| Exphormer | 0.810 | 0.978 | 0.552 | 0.763 | 0.696 | 0.703 | 0.219 | 7 / 15 / 2 (0.732) | 2.95 | 0.26 |

Dense-class seed sd: dense 0.005, top-k 0.047, entmax 0.065, hierarchical 0.044. IG top-5 dense: dense 0.412, top-k 0.380, entmax 0.394,
hierarchical 0.076, Exphormer 0.037. The dense row equals pe_combo's t_window_fourier (0.965, programmes 0.809). Decision: FINAL_ATTENTION =
dense (already set). Performer / linear rows stay from 02_12 bench_attention. Next: `bash slurm/bench_submit.sh contrastive_final`.

## Read 2026-12-03 (B7 final)

Verdicts in notes.md (2026-12-03). Job 44199799 0-53 + smoke 44199798 + report 44199800, all ok; results/bench_contrastive_final.
Centred cosine on hidden spots (3 seeds; bar 0.682); programmes vs ref_own+context (bar mean 0.685), wins / ties / losses by > 0.05.

| arm | all | short | mid | rings | long range | dense | IG top-5 mid / dense | programmes W / T / L (mean) | s / epoch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| t_none | 0.965 | 0.991 | 0.958 | 0.977 | 0.734 | 0.937 | 1.00 / 0.41 | 11 / 13 / 0 (0.809) | 2.61 | 1.05 |
| t_vicreg 0.1 | 0.912 | 0.976 | 0.230 | 0.953 | 0.666 | 0.678 | 0.12 / 0.05 | 8 / 15 / 1 (0.726) | 4.49 | 1.86 |
| t_context_nce 0.1 | 0.962 | 0.990 | 0.953 | 0.976 | 0.722 | 0.925 | 1.00 / 0.33 | 11 / 13 / 0 (0.805) | 2.95 | 1.05 |
| t_ring_nce 0.1 | 0.962 | 0.991 | 0.933 | 0.976 | 0.723 | 0.934 | 1.00 / 0.30 | 11 / 13 / 0 (0.804) | 2.90 | 1.05 |
| t_all 0.1 | 0.908 | 0.975 | 0.236 | 0.947 | 0.667 | 0.682 | 0.31 / 0.04 | 8 / 15 / 1 (0.726) | 4.93 | 1.86 |
| t_vicreg 1 | 0.791 | 0.802 | 0.243 | 0.833 | 0.582 | 0.673 | 0.05 / 0.04 | 6 / 13 / 5 (0.674) | 4.50 | 1.86 |
| t_context_nce 1 | 0.909 | 0.972 | 0.581 | 0.942 | 0.692 | 0.684 | 0.85 / 0.05 | 8 / 15 / 1 (0.748) | 2.95 | 1.05 |
| t_ring_nce 1 | 0.838 | 0.615 | 0.238 | 0.957 | 0.697 | 0.693 | 0.39 / 0.05 | 6 / 16 / 2 (0.691) | 2.79 | 1.05 |
| t_all 1 | 0.659 | 0.022 | 0.242 | 0.794 | 0.639 | 0.674 | 0.35 / 0.05 | 5 / 12 / 7 (0.589) | 5.03 | 1.86 |
| dmn_none | 0.911 | 0.964 | 0.748 | 0.931 | 0.681 | 0.714 | 0.81 / 0.04 | 8 / 14 / 2 (0.752) | 2.65 | 1.05 |
| dmn_vicreg 0.1 | 0.856 | 0.927 | 0.630 | 0.881 | 0.660 | 0.673 | 0.37 / 0.02 | 8 / 13 / 3 (0.726) | 4.50 | 1.86 |
| dmn_context_nce 0.1 | 0.907 | 0.967 | 0.816 | 0.926 | 0.703 | 0.714 | 0.93 / 0.05 | 8 / 15 / 1 (0.760) | 2.88 | 1.05 |
| dmn_ring_nce 0.1 | 0.909 | 0.964 | 0.824 | 0.926 | 0.692 | 0.694 | 0.90 / 0.03 | 8 / 15 / 1 (0.757) | 3.08 | 1.05 |
| dmn_all 0.1 | 0.843 | 0.933 | 0.685 | 0.856 | 0.656 | 0.673 | 0.91 / 0.03 | 8 / 14 / 2 (0.730) | 5.30 | 1.86 |
| dmn_vicreg 1 | 0.638 | 0.383 | 0.258 | 0.684 | 0.606 | 0.665 | 0.35 / 0.03 | 1 / 14 / 9 (0.617) | 4.64 | 1.86 |
| dmn_context_nce 1 | 0.785 | 0.672 | 0.816 | 0.866 | 0.693 | 0.678 | 1.00 / 0.03 | 6 / 17 / 1 (0.713) | 2.94 | 1.05 |
| dmn_ring_nce 1 | 0.818 | 0.686 | 0.576 | 0.909 | 0.689 | 0.678 | 0.71 / 0.02 | 8 / 15 / 1 (0.705) | 3.82 | 1.05 |
| dmn_all 1 | 0.526 | 0.581 | 0.261 | 0.501 | 0.671 | 0.675 | 0.35 / 0.03 | 3 / 17 / 4 (0.643) | 5.03 | 1.86 |

Dual rows = global head (local head 0.37-0.51). Sparse 0.835-0.839 and directional 0.226-0.240 in every arm. Seed-unstable: t_ring_nce 1
(all 0.815 / 0.868 / 0.832, short sd 0.18), t_context_nce 1 (mid sd 0.29), dmn_none (mid sd 0.089). s / epoch = last epoch only (noisy).
Decision: final model = t_none (window + Fourier, dense, no auxiliary term); the ladder is closed. Next: B2 legnini arm.

## B2 final (built 2026-12-03; run and checked 2026-12-03, notes.md "B2 final (legnini_final): run check")

The user, 2026-12-03: B2 on legnini with the final models, all retrained with 3 seeds (the compare_legnini proto_ch / proto_ch_pe are not
the models meant): the final transformer-only model, the matched dual, the original dual; main task channel masks, second task the SHH
gene set of Legnini et al. 2023 (the paper list, `slurm/November/shh_targets.txt`; not the October identity code); and the processed
AnnData with every embedding for the user's local analysis. Original dual = the August state 5f87a57 with its legnini config (user's pick).

Arms (`slurm/December/make_legnini_yaml.py`, prefix `blf`, results + checkpoints `MA/03_12_results/legnini_final`):
- `t` = B7f t_none with window 15-1000 um (every earlier legnini window arm's range; cells ~11 um apart) and Fourier 25 um .. 2 x diameter.
- `dmn` = B7f dmn_none (matched dual, mask off, window only) at the same window.
- `orig` = _proto keys, mask off, no PE, no centred q/k, no skip, type_gex_embedding None, n_embed 16, batch 3, MSELoss, uncentred
  targets, warm-up 20 (t / dmn: 32, 1, SCE, centred, 30 = legnini_compare.yaml). Trained on the arm's task, not its node masking 0.3.
- `_ch` channel masks 0.2; `_id` = roles induced (10) / depleted (2) / readout (4) hidden in every cell (16 genes; SHH + positional visible).
- 6 arms x 3 seeds = 18 runs; twins t_ch / dmn_ch / orig_ch at 42. Diff against B7f checked locally (only scales, task, recipe keys);
  `--check` 6/6 valid (names <= 185).

Evaluation (`legnini_final.py`): legnini_programme.py's gene-set evaluation for every arm on the same 16 genes (roles / distance class vs
ref_own / ref_own+context / position, PROGRAMME_BAR best). Export (`legnini_export.py`, EXTRA_EVALUATION, every run + twin): all 17
sections, passes clean / shh (set hidden everywhere) / own (each cell hidden whole, 10 cell folds: OUT OF DISTRIBUTION for every arm) ->
token embeddings (+ GCN for the duals); gene folds (1/5 of the panel hidden everywhere) -> held-out predictions; small PE parameters.
Report merges into `legnini_final.h5ad` (obsm X_<run>_<pass>_<global|local>, X_<arm>_twin_..., pred_shh_<run>_<head>; layers
pred_<arm>_<head> = seed mean of the held-out predictions; obs shh_source (top 1 % log1p SHH, pooled: 430 cells; slide1_A2-2 none) and
dist_to_shh_um; obsm spatial_um). Merge tested locally on fake exports (4 runs -> 142 MiB; full file expected ~0.5-0.7 GB).

Submit: copy make_legnini_yaml.py, legnini_final.py, legnini_export.py -> MA/scripts (make_bench_yaml.py, make_compare_yaml.py,
make_ir_synth_yaml.py, sweep_common.py, preprocess_legnini.py already there); legnini_job.sbatch, legnini_submit.sh -> MA/slurm;
`bash slurm/legnini_submit.sh` (smoke incl. export + merge gates the array; report merges).

Phase 2, local / global split BUILT 2026-12-03 evening (notes.md "B2 phase 2"): `bash slurm/legnini_submit.sh split` (V2-V4 + Moran + the duals' heads on the _ch arms -> MA/03_12_results/legnini_split); M5 decoder split read locally (not a usable split). Same job (built late 2026-12-03, notes.md "InterScale's gene ranking for the transformer-only model"): the context split (t's local = 2-hop restricted-attention pass, full, own; exact own / near / far parts; InterScale's rank table and loadings; duals by head) -> legnini_split/context_split, reader context_split_read.py. Still not built: the other B2 readouts on the _ch arms (E7 `compare_submit.sh legnini`, condition split,
all-cell IG map `allmap_legnini` with the SHH control) need make_compare_yaml / extra_job / attr_job pointed at the new arms and folder.
