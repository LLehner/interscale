"""Auxiliary loss terms added beside the reconstruction criterion.

The reconstruction loss reads ``(y_pred, y_true)`` and nothing else, which is why every term that
needs something different -- attention weights, the padded token embeddings, which slide a token
came from -- has so far been bolted on with a branch on ``loss_type``. This module is the
alternative: a term declares what it needs by reading named fields off
:class:`~interscale.module.base.StepOutput`, and the training plan weights, sums and logs whatever
terms are configured without knowing what any of them are.

Adding a term means writing an :class:`AuxLoss` subclass, registering it in :data:`AUX_LOSSES`, and
giving it a default weight of ``0.0`` in ``cfg.optim.aux_loss_weights``. Nothing else changes: a
term with weight ``0.0`` is never constructed, so it costs nothing and cannot alter a run.

How many forward passes to run is derived, not configured. Each term declares
:attr:`AuxLoss.requires_views`, and the module runs the maximum over the enabled terms -- so
enabling a two-view loss turns on two-view mode by itself. A separate switch would be one more
thing to forget, and forgetting it produces a run that trains quietly on the wrong objective.
"""

from __future__ import annotations

import warnings
from abc import abstractmethod

import torch
import torch.nn as nn
from yacs.config import CfgNode as CN

from interscale.module.base import StepOutput
from interscale.train.context_nce import (
    build_inverse,
    composition,
    histogram_gap,
    info_nce,
    khop_membership,
    match_composition,
    overlaps,
    pool_contexts,
    selection_is_clean,
    to_token_edges,
    valid_contexts,
)
from interscale.train.orthogonality import (
    canonical_overlap,
    centre_by_group,
    cross_cosine,
    decorrelation,
    gene_correlation,
    kernel_cka,
    linear_cka,
    loading_orthogonality,
)
from interscale.train.ring_nce import extra_negatives, pooled_ring_and_core, ring_membership, similarity_gap
from interscale.train.vicreg import covariance_term, invariance_term, variance_term


class AuxLoss(nn.Module):
    """Base class for a loss term computed from a :class:`StepOutput`.

    Attributes
    ----------
    requires_views
        How many forward passes over (differently corrupted copies of) the batch this term needs.
        ``1`` for anything computed from a single pass; ``2`` for a two-view contrastive term.
    """

    requires_views: int = 1

    @abstractmethod
    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        """Compute the term.

        Parameters
        ----------
        out
            The step output, carrying one :class:`~interscale.module.base.ViewOutput` per view.
        batch
            The collated batch, for anything that lives in batch node order -- ``batch.batch`` for
            the slide a token belongs to, ``edge_index`` for its spatial neighbours. Index them
            with ``out.view.padded_node_idx`` to reach token order.

        Returns
        -------
        dict[str, torch.Tensor]
            Named scalar terms, each added to the objective and logged under the mode prefix.

            A name beginning with ``_`` is **reported but not summed** -- a diagnostic rather
            than part of the objective. Embedding standard deviation is the motivating case:
            it is the number that reveals a slow collapse, and it must not also be optimised.
        """


def aligned_view_tokens(out: StepOutput) -> list[torch.Tensor]:
    """Token matrices for every view, after checking that row *i* is the same cell in each.

    Any two-view term is a statement about *pairs of the same cell*, and the one way that
    silently stops being true here is ``pad_batch``: when a graph is larger than ``max_seq_len``
    it keeps a RANDOM subset, so two passes over one batch can retain different cells. The shapes
    still match, the loss still produces a plausible number, and the model trains towards nothing.

    Returns
    -------
    list of torch.Tensor
        One ``[N_kept, E]`` matrix per view, all row-aligned.

    Raises
    ------
    ValueError
        If the views kept different cells, naming the cause and the fix.
    """
    reference = out.view.padded_node_idx
    for i, view in enumerate(out.views[1:], start=1):
        if reference is None or view.padded_node_idx is None:
            continue
        if not torch.equal(reference, view.padded_node_idx):
            raise ValueError(
                f"View 0 and view {i} kept different cells, so a per-cell pairing between them is "
                "meaningless. This happens when a graph is larger than "
                "model.global_component.parameters.max_seq_len, where pad_batch subsamples "
                "tokens at random per pass. Raise max_seq_len to at least the largest graph."
            )
    return [view.tokens() for view in out.views]


#: Name -> class. A name here must also appear in ``cfg.optim.aux_loss_weights``.
AUX_LOSSES: dict[str, type[AuxLoss]] = {}


def register_aux_loss(name: str):
    """Class decorator adding an :class:`AuxLoss` to :data:`AUX_LOSSES` under ``name``."""

    def decorator(cls: type[AuxLoss]) -> type[AuxLoss]:
        if name in AUX_LOSSES:
            raise ValueError(f"An auxiliary loss is already registered as {name!r}.")
        AUX_LOSSES[name] = cls
        return cls

    return decorator


class CompositeAuxLoss(nn.Module):
    """The enabled auxiliary terms, their weights, and the weighted sum of what they report.

    Holds the terms as a :class:`~torch.nn.ModuleDict` so any parameters they own (a projection
    head, an expander) are reachable through ``.parameters()`` and land in the optimiser.
    """

    def __init__(self, terms: dict[str, AuxLoss], weights: dict[str, float]):
        super().__init__()
        self.terms = nn.ModuleDict(terms)
        self.weights = dict(weights)

    def __bool__(self) -> bool:
        """False when nothing is enabled, so callers can skip the whole path."""
        return len(self.terms) > 0

    @property
    def requires_views(self) -> int:
        """Forward passes needed to satisfy every enabled term; 1 when none are enabled."""
        return max((t.requires_views for t in self.terms.values()), default=1)

    def forward(self, out: StepOutput, batch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate every enabled term.

        Returns
        -------
        total : torch.Tensor
            The weighted sum to add to the reconstruction loss. A zero scalar when nothing is
            enabled -- deliberately a tensor, so the caller needs no special case. Names
            beginning with ``_`` are excluded: they are diagnostics, not objectives.
        reported : dict[str, torch.Tensor]
            Every scalar each term reported, unweighted, for logging. Weighting is not folded in
            because the unweighted value is the one that is comparable across runs with different
            weights.
        """
        device = out.y_pred.device
        total = torch.zeros((), device=device, dtype=out.y_pred.dtype)
        reported: dict[str, torch.Tensor] = {}

        for name, term in self.terms.items():
            values = term(out, batch)
            weight = self.weights[name]
            for key, value in values.items():
                if key in reported:
                    raise ValueError(f"Two auxiliary terms both reported {key!r}; names must be unique.")
                reported[key] = value
                if not key.startswith("_"):
                    total = total + weight * value

        return total, reported


def build_aux_losses(cfg: CN, module: nn.Module | None = None) -> CompositeAuxLoss:
    """Construct the auxiliary terms whose weight is non-zero.

    A weight of ``0.0`` means the term is not constructed at all, rather than constructed and
    multiplied by zero: an unbuilt term adds no parameters, runs no forward pass, and cannot
    change a number. That is what makes every one of these opt-in.

    Parameters
    ----------
    cfg
        The full config. Reads ``cfg.optim.aux_loss_weights`` and ``cfg.optim.contrastive``.
    module
        The module being trained, for terms that need its dimensions (``n_embed``). Optional so
        that the scaffolding can be built and tested without one.

    Returns
    -------
    CompositeAuxLoss
        Empty when every weight is zero, which is the default for every existing config.

    Raises
    ------
    ValueError
        If a non-zero weight names a term that is not registered -- a typo in a sweep would
        otherwise silently train without the term it claims to be measuring.
    """
    weights = {name: float(value) for name, value in dict(cfg.optim.aux_loss_weights).items()}
    enabled = {name: w for name, w in weights.items() if w != 0.0}

    unknown = sorted(set(enabled) - set(AUX_LOSSES))
    if unknown:
        raise ValueError(
            f"optim.aux_loss_weights enables unregistered auxiliary losses {unknown}; "
            f"known terms are {sorted(AUX_LOSSES)}."
        )

    terms = {name: AUX_LOSSES[name](cfg, module) for name in enabled}
    return CompositeAuxLoss(terms, enabled)


def build_expander(n_input: int, dims: list[int]) -> nn.Module:
    """The MLP VICReg's terms are computed on: ``Linear -> BN -> ReLU`` per hidden, then Linear.

    The paper puts the variance and covariance terms on an *expanded* embedding -- 8192-d against
    a 2048-d representation -- and its own sweep says the width matters a great deal (Table 12:
    256-d reaches 55.9%, 8192-d 68.6%). This model's ``n_embed`` is 16, where decorrelating every
    dimension is a far harsher constraint and competes directly with the decoder's need for them.
    Expanding first is what keeps the regulariser off the representation itself.

    An empty ``dims`` gives the identity, which applies the terms to the embedding directly -- a
    deliberate option, and the ablation that says whether the expander earned its parameters.
    """
    if not dims:
        return nn.Identity()
    layers: list[nn.Module] = []
    in_dim = n_input
    for width in dims[:-1]:
        layers += [nn.Linear(in_dim, width), nn.BatchNorm1d(width), nn.ReLU(inplace=True)]
        in_dim = width
    layers.append(nn.Linear(in_dim, dims[-1]))
    return nn.Sequential(*layers)



def build_projector(n_input: int, dims: list[int]) -> nn.Module:
    """The MLP the InfoNCE terms read through -- same shape as the expander, different job.

    A separate head from VICReg's on purpose: the two families disagree about normalisation.
    InfoNCE reads an L2-normalised projection (SimCLR Table 5: 64.4 against 57.2 without it),
    VICReg explicitly does not (its Table 8 reports L2 costing 3.5%). Sharing one head would force
    one of them onto the other's convention, and nothing about the resulting number would say so.

    The normalisation itself lives in :func:`~interscale.train.context_nce.info_nce` rather than
    here, so the head stays a plain MLP and the loss owns its own convention.
    """
    return build_expander(n_input, dims)


def slide_codes(batch, index: torch.Tensor | None, n_rows: int, group_by: str = "auto") -> torch.Tensor | None:
    """Per-row slide label, in the row order of whatever embedding the caller is holding.

    Prefers an attached ``slide`` annotation over the graph index, because several windows can
    come from one slide and it is the SLIDE that carries the batch effect every consumer here is
    trying to keep out of its statistics -- the VICReg variance hinge and the contrastive negative
    pool alike.

    One function rather than one per term: both need exactly this mapping, and two copies of it
    would drift the moment one of them learned about a new field.

    Parameters
    ----------
    batch
        The collated batch.
    index
        ``padded_node_idx``, to bring a batch-node-order field into token order, or ``None`` when
        the caller's rows are already in batch node order.
    n_rows
        Number of rows the caller holds, used only when ``index`` is ``None``.
    group_by
        ``"auto"`` for slide-then-graph as described; ``"none"`` to pool everything (returns
        ``None``).

    Returns
    -------
    torch.Tensor | None
        ``[n_rows]`` integer codes, or ``None`` when there is nothing to group by.
    """
    if group_by == "none":
        return None

    slide = getattr(batch, "slide", None)
    if slide is not None:
        codes = slide.argmax(dim=1) if slide.dim() > 1 else slide
        return codes[index] if index is not None else codes[:n_rows]

    graph = getattr(batch, "batch", None)
    if graph is None:
        return None
    return graph[index] if index is not None else graph[:n_rows]


def _encoder_dropout(cfg) -> float:
    """Largest dropout rate configured anywhere in the encoder.

    Two passes over one batch currently differ only through the encoder's own stochasticity, so
    this is what decides whether a two-view term has anything to compare. Reads defensively: a
    component may be absent (``GlobalModel`` has no local one) or carry no ``parameters`` node at
    all (``Precomputed``).
    """
    rates = [0.0]
    for component, name in (
        (getattr(cfg.model, "local_component", None), "dropout_local"),
        (getattr(cfg.model, "global_component", None), "dropout_global"),
    ):
        params = getattr(component, "parameters", None) if component is not None else None
        rate = getattr(params, name, None) if params is not None else None
        if rate is not None:
            rates.append(float(rate))
    return max(rates)


@register_aux_loss("vicreg")
class VICRegAuxLoss(AuxLoss):
    """VICReg as an auxiliary term: variance + covariance always, invariance when two views run.

    Three configurations, all reached from the same class:

    * ``vicreg_mu``/``vicreg_nu`` only -- one forward pass, no pairing, no negatives. A collapse
      regulariser beside the reconstruction loss; the cheapest useful thing in the plan.
    * all three coefficients, with ``optim.loss`` still set -- the hybrid.
    * all three, with ``optim.loss: none`` -- VICReg as the whole objective.

    ``requires_views`` is 2 exactly when the invariance coefficient is non-zero, so asking for
    the invariance term is what turns two-view mode on. Nothing else needs setting, and nothing
    else can be forgotten.

    Which embedding the terms read is ``optim.contrastive.embedding``: ``"global"`` for the
    transformer's per-cell tokens, ``"local"`` for the graph component's, or ``"auto"`` (the
    default) for whichever the model has -- which is what lets one config block serve
    ``LocalModel``, ``GlobalModel`` and ``CombinedModel``.
    """

    def __init__(self, cfg, module=None):
        super().__init__()
        contrastive = cfg.optim.contrastive
        self.lam = float(contrastive.vicreg_lambda)
        self.mu = float(contrastive.vicreg_mu)
        self.nu = float(contrastive.vicreg_nu)
        self.embedding = contrastive.embedding
        self.group_by = contrastive.vicreg_group

        # An instance attribute shadowing the class one: how many passes to run is a property of
        # THIS configuration, not of the class.
        self.requires_views = 2 if self.lam > 0 else 1

        n_embed = getattr(module, "n_embed", None) if module is not None else None
        self.expander = build_expander(n_embed, list(contrastive.expander_dims)) if n_embed else nn.Identity()

        if self.lam == 0 and self.mu == 0 and self.nu == 0:
            raise ValueError(
                "aux_loss_weights.vicreg is non-zero but every VICReg coefficient "
                "(optim.contrastive.vicreg_lambda/mu/nu) is 0, so the term contributes nothing."
            )
        if self.mu == 0 and self.lam > 0:
            warnings.warn(
                "VICReg with an invariance term but no variance term (vicreg_mu = 0) collapses: "
                "mapping every cell to one point satisfies invariance exactly. The paper's "
                "Table 7 reports collapse for every such combination.",
                UserWarning,
                stacklevel=2,
            )
        if self.lam > 0 and _encoder_dropout(cfg) == 0:
            warnings.warn(
                "vicreg_lambda > 0 asks for an invariance term between two views, but every "
                "encoder dropout is 0 -- and dropout is currently the only thing that makes two "
                "passes differ. The views are then identical, the invariance term is exactly 0.0, "
                "and VICReg degenerates to variance+covariance, which its own Table 7 reports as "
                "collapse. Set model.local_component.parameters.dropout_local or "
                "model.global_component.parameters.dropout_global above 0, or wait for the "
                "Stage 3 view sampler, which corrupts the input instead.",
                UserWarning,
                stacklevel=2,
            )

    def _embeddings(self, out: StepOutput) -> list[torch.Tensor]:
        """One ``[N, E]`` matrix per view, from whichever embedding is configured."""
        wants_global = self.embedding == "global" or (
            self.embedding == "auto" and out.view.global_embedding is not None
        )
        if wants_global:
            if out.view.global_embedding is None:
                raise ValueError(
                    "optim.contrastive.embedding is 'global' but this module produced none. Use "
                    "'local' or 'auto' for a LocalModel."
                )
            return aligned_view_tokens(out)

        if out.view.local_embedding is None:
            raise ValueError(
                "optim.contrastive.embedding is 'local' but this module produced none. Use "
                "'global' or 'auto' for a GlobalModel."
            )
        return [view.local_embedding for view in out.views]

    def _groups(self, out: StepOutput, batch, n_rows: int) -> torch.Tensor | None:
        """Row labels for the per-slide variance hinge, or None to pool the whole batch."""
        return slide_codes(batch, out.view.padded_node_idx, n_rows, self.group_by)

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        """The VICReg objective, with each coefficient's contribution reported separately."""
        embeddings = self._embeddings(out)
        projected = [self.expander(z) for z in embeddings]
        groups = self._groups(out, batch, projected[0].shape[0])

        terms: dict[str, torch.Tensor] = {}

        if self.mu:
            variance = torch.stack([variance_term(z, groups=groups) for z in projected]).mean()
            terms["vicreg_var"] = self.mu * variance
        if self.nu:
            covariance = torch.stack([covariance_term(z) for z in projected]).mean()
            terms["vicreg_cov"] = self.nu * covariance
        if self.lam:
            terms["vicreg_inv"] = self.lam * invariance_term(projected[0], projected[1])

        # Not summed (leading underscore): the collapse diagnostic, which VICReg's Figure 4 reads
        # to see a representation shrinking long before a loss curve shows it.
        terms["_vicreg_std"] = projected[0].std(dim=0).mean().detach()
        return terms


@register_aux_loss("context_nce")
class ContextNCE(AuxLoss):
    """A cell against its own neighbourhood, with composition-matched negative contexts.

    Stage 2 of ``.claude/contrastive_plan.md``, and the first term here that makes a positive
    claim about *content* rather than about the shape of the embedding distribution: a cell's
    representation should be predictive of the tissue context it sits in. VICReg says "do not
    collapse", which an embedding of pure slide identity satisfies perfectly.

    One forward pass. The positive pair is not two augmented copies of one cell but two parts of
    one sample -- the anchor token and its pooled k-hop neighbourhood -- so the spatial graph
    supplies the pairing and ``requires_views`` stays 1. This is the CPC / Deep InfoMax family
    rather than the SimCLR one, which is also why the term is a real number in validation: the
    pairing is structural, where dropout-only views coincide under ``eval()`` and make
    ``val_vicreg_inv`` identically zero.

    The negatives are the design. Per slide, a **bank** of candidate contexts is built once per
    step and shared by every anchor on that slide -- negatives are contexts, not cells, so
    building them per anchor would cost ``n_anchors * n_negatives`` k-hop expansions instead of
    ``n_candidates``. Each anchor then takes the candidates whose cell-type histogram is closest
    to its own positive context's, having first discarded every candidate whose context overlaps
    its own. Composition is thereby held fixed across the positive and the negatives, so it
    carries no information about which is which, and the only way left to reduce the loss is to
    encode which specific states are present and how they are arranged.

    Two diagnostics are reported and not summed: the fraction of anchors whose negatives were all
    genuinely non-overlapping, and the fraction where the positive came out on top. The first is
    the one to watch -- on a small slide, or with ``context_hops`` high enough that every
    neighbourhood touches every other, most rows can be filled with false negatives, and the loss
    looks entirely normal while that happens.
    """

    requires_views = 1

    def __init__(self, cfg, module=None):
        super().__init__()
        contrastive = cfg.optim.contrastive
        self.temperature = float(contrastive.temperature)
        self.embedding = contrastive.embedding
        self.hops = int(contrastive.context_hops)
        self.n_anchors = int(contrastive.n_anchors)
        self.n_negatives = int(contrastive.n_negatives)
        self.n_candidates = int(contrastive.n_candidates)
        self.negative_context = contrastive.negative_context
        self.match = bool(contrastive.match_composition)
        self.masked_only = bool(contrastive.anchors_masked_only)

        if self.negative_context not in ("neighbourhood", "scattered"):
            raise ValueError(
                "optim.contrastive.negative_context must be 'neighbourhood' or 'scattered', "
                f"got {self.negative_context!r}."
            )
        if self.hops < 1:
            raise ValueError(f"optim.contrastive.context_hops must be >= 1, got {self.hops}.")
        if self.n_negatives < 1:
            raise ValueError(f"optim.contrastive.n_negatives must be >= 1, got {self.n_negatives}.")
        if self.n_candidates <= self.n_negatives:
            raise ValueError(
                f"optim.contrastive.n_candidates ({self.n_candidates}) must exceed n_negatives "
                f"({self.n_negatives}): the bank is what the composition match selects FROM, so "
                "with no surplus every candidate is taken regardless of its histogram and the "
                "matching -- the whole point of the term -- silently does nothing."
            )

        n_embed = getattr(module, "n_embed", None) if module is not None else None
        self.projector = build_projector(n_embed, list(contrastive.projector_dims)) if n_embed else nn.Identity()

    # ------------------------------------------------------------------ inputs

    def _features(self, out: StepOutput) -> tuple[torch.Tensor, torch.Tensor]:
        """``([N_rows, E], [N_rows])`` -- the embedding to contrast and each row's batch node id.

        The node id is what every structural lookup here goes through, and the two embeddings
        reach it differently: global tokens are a padded subset named by ``padded_node_idx``,
        while a local embedding is already one row per batch node.
        """
        view = out.view
        wants_global = self.embedding == "global" or (self.embedding == "auto" and view.global_embedding is not None)

        if wants_global:
            if view.global_embedding is None:
                raise ValueError(
                    "optim.contrastive.embedding is 'global' but this module produced none. Use "
                    "'local' or 'auto' for a LocalModel."
                )
            if view.padded_node_idx is None:
                raise ValueError(
                    "context_nce needs padded_node_idx to map tokens onto edge_index, and this "
                    "step produced none -- graph-level prediction does not gather per-cell "
                    "tokens. The term is node-level only."
                )
            return view.tokens(), view.padded_node_idx

        if view.local_embedding is None:
            raise ValueError(
                "optim.contrastive.embedding is 'local' but this module produced none. Use "
                "'global' or 'auto' for a GlobalModel."
            )
        local = view.local_embedding
        return local, torch.arange(local.shape[0], device=local.device)

    def _celltypes(self, batch, node_idx: torch.Tensor) -> tuple[torch.Tensor, int]:
        """``([N_rows], n_types)`` cell-type codes per row.

        Without an attached annotation there is nothing to match on, and an unmatched negative
        makes the term a composition classifier -- the exact thing it exists to rule out. So this
        raises rather than falling back to a single pseudo-type, which would leave the run looking
        healthy while measuring something else entirely.
        """
        if not self.match:
            # The `match_composition: False` ablation ranks candidates at random, so no histogram
            # is consulted and no annotation is needed. Demanding one anyway would make the
            # ablation unavailable on exactly the datasets where it is cheapest to run.
            return torch.zeros(len(node_idx), dtype=torch.long, device=node_idx.device), 1

        celltype = getattr(batch, "celltype", None)
        if celltype is None:
            raise ValueError(
                "optim.contrastive.match_composition is True but no cell-type annotation is "
                "attached. Set dataset.celltype_key, or set match_composition: False to draw "
                "negatives uniformly -- but note that an unmatched negative lets cell-type "
                "composition alone separate positive from negative, which is what this term is "
                "designed to prevent."
            )
        codes = celltype.argmax(dim=1) if celltype.dim() > 1 else celltype.long()
        n_types = celltype.shape[1] if celltype.dim() > 1 else int(codes.max().item()) + 1
        return codes[node_idx], n_types

    def _anchor_pool(self, batch, node_idx: torch.Tensor) -> torch.Tensor:
        """``[N_rows]`` boolean: which rows may serve as anchors.

        Under ``anchors_masked_only`` the answer is the masked cells, and the reason is the
        identity shortcut in its graph-shaped form: an unmasked anchor's own expression is in the
        encoder input *and* -- because the GCN aggregates over neighbourhoods -- inside its own
        neighbours' embeddings, so the positive context is identifiable by detecting the anchor's
        own transcriptome in it. Masking the anchor removes both copies at once.
        """
        if not self.masked_only:
            return torch.ones(len(node_idx), dtype=torch.bool, device=node_idx.device)
        mask = getattr(batch, "mask", None)
        if mask is None:
            return torch.ones(len(node_idx), dtype=torch.bool, device=node_idx.device)
        return mask.bool()[node_idx]

    # ------------------------------------------------------------------ sampling

    @staticmethod
    def _sample(pool: torch.Tensor, n: int) -> torch.Tensor:
        """``min(n, len(pool))`` entries of ``pool`` without replacement; all of it when ``n`` is 0."""
        if n <= 0 or len(pool) <= n:
            return pool
        return pool[torch.randperm(len(pool), device=pool.device)[:n]]

    def _scattered(self, sizes: torch.Tensor, in_slide: torch.Tensor, n_tokens: int) -> torch.Tensor:
        """``[C, n_tokens]`` random cell sets of the given sizes, drawn from one slide.

        The ablation arm. Sizes are copied from the neighbourhood contexts they replace, so the
        only variable this changes is contiguity -- if it were also free to change context size,
        size would become the discriminator and the comparison would say nothing.
        """
        scores = torch.rand((len(sizes), n_tokens), device=sizes.device)
        outside = torch.ones(n_tokens, dtype=torch.bool, device=sizes.device)
        outside[in_slide] = False
        scores[:, outside] = -1.0

        order = scores.argsort(dim=1, descending=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(n_tokens, device=sizes.device).expand(len(sizes), -1))
        return ranks < sizes.clamp(max=len(in_slide)).unsqueeze(1)

    # ------------------------------------------------------------------ the term

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        """InfoNCE over anchors from every slide in the batch, pooled into one scalar."""
        features, node_idx = self._features(out)
        projected = self.projector(features)
        n_tokens = projected.shape[0]
        device = projected.device

        inverse = build_inverse(node_idx, int(batch.num_nodes))
        token_edges = to_token_edges(batch.edge_index, inverse)
        slides = slide_codes(batch, node_idx, n_tokens)
        if slides is None:
            slides = torch.zeros(n_tokens, dtype=torch.long, device=device)
        types, n_types = self._celltypes(batch, node_idx)
        eligible = self._anchor_pool(batch, node_idx)

        losses: list[torch.Tensor] = []
        clean: list[torch.Tensor] = []
        correct: list[torch.Tensor] = []
        gap: list[torch.Tensor] = []

        for slide in slides.unique():
            rows = (slides == slide).nonzero(as_tuple=True)[0]
            anchor_pool = rows[eligible[rows]]
            if len(anchor_pool) == 0 or len(rows) < 2:
                continue

            anchors = self._sample(anchor_pool, self.n_anchors)
            centers = self._sample(rows, self.n_candidates)

            anchor_members = khop_membership(anchors, token_edges, n_tokens, self.hops)
            anchor_pooled, anchor_sizes = pool_contexts(anchor_members, projected)
            keep = valid_contexts(anchor_sizes)
            if not bool(keep.any()):
                continue

            candidate_members = khop_membership(centers, token_edges, n_tokens, self.hops)
            _, candidate_sizes = pool_contexts(candidate_members, projected)
            if self.negative_context == "scattered":
                candidate_members = self._scattered(candidate_sizes, rows, n_tokens)
            candidate_pooled, candidate_sizes = pool_contexts(candidate_members, projected)

            anchors, anchor_members = anchors[keep], anchor_members[keep]
            anchor_pooled = anchor_pooled[keep]

            # A candidate is unusable if its context is empty, if it shares a cell with the
            # anchor's context (same context under another name), or if it CONTAINS the anchor --
            # the last is not implied by the first two, since the anchor is excluded from its own
            # context, and it is the most direct false negative of the three.
            rejected = overlaps(anchor_members, candidate_members)
            rejected = rejected | candidate_members[:, anchors].t()
            rejected = rejected | ~valid_contexts(candidate_sizes).unsqueeze(0)

            anchor_hist = composition(anchor_members, types, n_types)
            candidate_hist = composition(candidate_members, types, n_types)
            selected = match_composition(
                anchor_hist, candidate_hist, rejected, self.n_negatives, match=self.match
            )

            negatives = candidate_pooled[selected]  # [A, K, D]
            losses.append(info_nce(projected[anchors], anchor_pooled, negatives, self.temperature))
            clean.append(selection_is_clean(selected, rejected).to(projected.dtype))
            gap.append(histogram_gap(anchor_hist, candidate_hist, selected).detach())
            with torch.no_grad():
                sim_pos = torch.nn.functional.cosine_similarity(projected[anchors], anchor_pooled, dim=-1)
                sim_neg = torch.einsum(
                    "ad,akd->ak",
                    torch.nn.functional.normalize(projected[anchors], dim=-1),
                    torch.nn.functional.normalize(negatives, dim=-1),
                )
                correct.append((sim_pos.unsqueeze(1) > sim_neg).all(dim=1).to(projected.dtype))

        if not losses:
            # Nothing scoreable this step -- every slide too small, or no masked anchor survived.
            # Returned through `projected` so the value stays attached to the graph: a detached
            # zero would make this term the only one in a `optim.loss: none` run with no gradient
            # path at all, which errors rather than no-ops.
            zero = projected.sum() * 0.0
            return {
                "context_nce": zero,
                "_context_nce_clean": zero.detach(),
                "_context_nce_acc": zero.detach(),
                "_context_nce_hist_gap": zero.detach(),
            }

        return {
            "context_nce": torch.stack(losses).mean(),
            # Not summed: diagnostics. `clean` is the one that matters -- it is the fraction of
            # anchors whose negatives were all genuinely non-overlapping, and a low value means
            # the denominator is full of false negatives while the loss curve looks fine.
            "_context_nce_clean": torch.cat(clean).mean().detach(),
            "_context_nce_acc": torch.cat(correct).mean().detach(),
            # The matching's own report card: how far the chosen negatives' cell-type histograms
            # actually sat from the positive's. `clean` says the negatives were not false; this
            # says they were not trivially distinguishable by composition, which is the claim the
            # whole stage rests on. Read against the same number from a `match_composition: False`
            # run -- alone it has no scale.
            "_context_nce_hist_gap": torch.cat(gap).mean().detach(),
        }


@register_aux_loss("ring_nce")
class RingNCE(AuxLoss):
    """The anchor's outer ring against its own inner neighbourhood.

    The positive is a pooled hop annulus around the anchor, starting where the attention mask's
    reach ends; the negative is the pooled neighbourhood inside it, which is exactly what the
    local component aggregates over. So the term says: *your long-range environment is not the
    same thing as your immediate niche* -- the ``M = 1 - A`` mask as an objective rather than only
    a constraint.

    One forward pass. The pairing is structural, so nothing depends on encoder dropout and the
    term is a real number under ``eval()``.

    The inner radius is **derived, not configured**: ``ring_inner_hops: 0`` takes the local
    component's reach off the module being trained (:func:`~interscale.tl.local_reach_hops`), the
    same number the mask is built with. A term making a claim about the mask should not be able to
    disagree with it. A module without a local component (a GlobalModel, reach 0) has no such
    number and no core at 0 hops: it must set ``ring_inner_hops`` >= 1 itself (refused otherwise).

    ``ring_outer_hops`` is the parameter with no safe default. It decides how far out the term
    pushes; unbounded would make the positive the slide mean.
    """

    requires_views = 1

    def __init__(self, cfg, module=None):
        super().__init__()
        from interscale.tl.utils import local_reach_hops

        contrastive = cfg.optim.contrastive
        self.temperature = float(contrastive.temperature)
        self.embedding = contrastive.embedding
        self.n_anchors = int(contrastive.n_anchors)
        self.n_negatives = int(contrastive.ring_n_negatives)
        self.masked_only = bool(contrastive.anchors_masked_only)

        configured_inner = int(contrastive.ring_inner_hops)
        self.derived_inner = configured_inner == 0
        # What the local component mixed, read off the module this term trains: the number the
        # attention mask was built with. 0 is a real value -- no local component (GlobalModel), or
        # one that does no message passing -- but the core excludes the anchor (`ring_membership`),
        # so a 0-hop core is EMPTY: every anchor would be dropped and the term would be 0 in every
        # step. That is refused below; such a model takes an explicit `ring_inner_hops`.
        reach = local_reach_hops(module) if module is not None else None
        if self.derived_inner and reach is None:
            raise ValueError(
                "ring_nce derives its inner radius from the module's local reach "
                "(optim.contrastive.ring_inner_hops: 0), so it must be built with the module: "
                "build_aux_losses(cfg, module)."
            )
        self.inner_hops = reach if self.derived_inner else configured_inner
        self.outer_hops = int(contrastive.ring_outer_hops)

        if self.inner_hops == 0:
            # Until 2026-12-02 this trained silently with the term at 0 (bench_contrastive's
            # transformer-only ring arms: `_ring_nce_kept` 0.0 throughout).
            raise ValueError(
                "ring_nce: the module has no local reach (0 hops: no local component), so the derived "
                "inner radius is 0 and the core -- the term's negative, which excludes the anchor -- is "
                "empty for every anchor; the term would be 0 in every step. Set "
                "optim.contrastive.ring_inner_hops >= 1 explicitly (e.g. the GCN's reach, 2, to match "
                "the dual model's ring)."
            )

        if self.outer_hops <= self.inner_hops:
            raise ValueError(
                f"optim.contrastive.ring_outer_hops ({self.outer_hops}) must exceed the inner "
                f"radius ({self.inner_hops}"
                + (", derived from the local component's reach" if self.derived_inner else "")
                + "), or the ring is empty for every anchor."
            )
        if self.n_negatives < 1:
            raise ValueError(f"optim.contrastive.ring_n_negatives must be >= 1, got {self.n_negatives}.")

        # Only a module with a local reach has a mask's edge to disagree with; without one (reach 0)
        # the explicit radius is the only valid setting, not an ablation.
        if not self.derived_inner and reach and configured_inner != reach:
            warnings.warn(
                f"optim.contrastive.ring_inner_hops is {configured_inner} but the local component "
                f"mixes {reach} hops, which is what the attention mask blocks, so the ring does not "
                "start where the local component's receptive field ends. Below the mask, the "
                "positive contains cells the transformer cannot attend to; above it, a band is left "
                "out of the objective entirely. Set it to 0 to derive it.",
                UserWarning,
                stacklevel=2,
            )
        if not self.masked_only:
            warnings.warn(
                "ring_nce with anchors_masked_only: False. The GCN puts a cell's own expression "
                "inside its neighbours' embeddings, so an unmasked anchor is detectable in its own "
                "core -- which is this term's NEGATIVE, making it identifiable by self-detection.",
                UserWarning,
                stacklevel=2,
            )

        n_embed = getattr(module, "n_embed", None) if module is not None else None
        self.projector = build_projector(n_embed, list(contrastive.projector_dims)) if n_embed else nn.Identity()

    def _features(self, out: StepOutput) -> tuple[torch.Tensor, torch.Tensor]:
        """``([N_rows, E], [N_rows])`` -- the embedding to contrast and each row's batch node id."""
        view = out.view
        wants_global = self.embedding == "global" or (self.embedding == "auto" and view.global_embedding is not None)

        if wants_global:
            if view.global_embedding is None:
                raise ValueError(
                    "optim.contrastive.embedding is 'global' but this module produced none. Use "
                    "'local' or 'auto' for a LocalModel."
                )
            if view.padded_node_idx is None:
                raise ValueError(
                    "ring_nce needs padded_node_idx to map tokens onto edge_index; graph-level "
                    "prediction does not gather per-cell tokens. The term is node-level only."
                )
            return view.tokens(), view.padded_node_idx

        if view.local_embedding is None:
            raise ValueError(
                "optim.contrastive.embedding is 'local' but this module produced none. Use "
                "'global' or 'auto' for a GlobalModel."
            )
        local = view.local_embedding
        return local, torch.arange(local.shape[0], device=local.device)

    def _anchor_pool(self, batch, node_idx: torch.Tensor) -> torch.Tensor:
        """``[N_rows]`` boolean: which rows may serve as anchors."""
        if not self.masked_only:
            return torch.ones(len(node_idx), dtype=torch.bool, device=node_idx.device)
        mask = getattr(batch, "mask", None)
        if mask is None:
            return torch.ones(len(node_idx), dtype=torch.bool, device=node_idx.device)
        return mask.bool()[node_idx]

    @staticmethod
    def _sample(pool: torch.Tensor, n: int) -> torch.Tensor:
        if n <= 0 or len(pool) <= n:
            return pool
        return pool[torch.randperm(len(pool), device=pool.device)[:n]]

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        """InfoNCE over anchors from every slide in the batch, pooled into one scalar."""
        features, node_idx = self._features(out)
        projected = self.projector(features)
        n_tokens = projected.shape[0]

        inverse = build_inverse(node_idx, int(batch.num_nodes))
        token_edges = to_token_edges(batch.edge_index, inverse)
        slides = slide_codes(batch, node_idx, n_tokens)
        if slides is None:
            slides = torch.zeros(n_tokens, dtype=torch.long, device=projected.device)
        eligible = self._anchor_pool(batch, node_idx)

        losses: list[torch.Tensor] = []
        gaps: list[torch.Tensor] = []
        kept: list[torch.Tensor] = []

        for slide in slides.unique():
            rows = (slides == slide).nonzero(as_tuple=True)[0]
            anchor_pool = rows[eligible[rows]]
            if len(anchor_pool) == 0:
                continue

            anchors = self._sample(anchor_pool, self.n_anchors)
            ring, core = ring_membership(anchors, token_edges, n_tokens, self.inner_hops, self.outer_hops)
            ring_pooled, core_pooled, keep = pooled_ring_and_core(ring, core, projected)

            kept.append(keep.to(projected.dtype))
            if not bool(keep.any()):
                continue

            anchors = anchors[keep]
            ring_pooled, core_pooled = ring_pooled[keep], core_pooled[keep]
            z = projected[anchors]

            # The anchor's own core is always negative 0; the rest, if any, are other anchors'
            # cores, so every negative remains "a neighbourhood the GNN already covers".
            negatives = torch.cat(
                [core_pooled.unsqueeze(1), extra_negatives(core_pooled, self.n_negatives - 1)], dim=1
            )
            losses.append(info_nce(z, ring_pooled, negatives, self.temperature))
            gaps.append(similarity_gap(z, ring_pooled, core_pooled).detach())

        if not losses:
            zero = projected.sum() * 0.0
            return {"ring_nce": zero, "_ring_nce_gap": zero.detach(), "_ring_nce_kept": zero.detach()}

        return {
            "ring_nce": torch.stack(losses).mean(),
            # Not summed: diagnostics. `gap` is cos(anchor, ring) - cos(anchor, core), which starts
            # NEGATIVE -- spatial autocorrelation and the GCN aggregate both make the core the more
            # similar of the two -- so what matters is whether it rises, not its sign. `kept` is the
            # fraction of anchors that had both a ring and a core; a low value means ring_outer_hops
            # reaches past the slide, or the graph is too sparse to form an annulus.
            "_ring_nce_gap": torch.cat(gaps).mean().detach() if gaps else projected.sum().detach() * 0.0,
            "_ring_nce_kept": torch.cat(kept).mean().detach(),
        }


# ------------------------------------------------------------------------------- orthogonality (decoder_plan.md, D4)


def _is_dual(module) -> bool:
    from interscale.module.combined_module import DualDecoderCombinedModule

    return isinstance(module, DualDecoderCombinedModule)


def _is_global(module) -> bool:
    from interscale.module.base import GlobalModule

    return isinstance(module, GlobalModule)


def _linear_loading(decoder, name: str) -> torch.Tensor:
    """The ``[genes, dims]`` weight of a linear decoder; a nonlinear one has no loadings to compare."""
    from interscale.nn import LinearDecoder

    if isinstance(decoder, LinearDecoder):
        return decoder.decoder.weight
    raise ValueError(f"{name} reads gene loadings, which only a linear decoder has (model.decoder.type: linear).")


def part_loadings(module, name: str = "the term") -> dict[str, torch.Tensor]:
    """The ``[genes, dims]`` loadings through which each part of a decomposable head reaches the prediction.

    The additive or residual dual decoder: ``local`` and ``global``; a global-only model with the own-cell skip:
    ``context`` and ``own_cell``.
    """
    if _is_dual(module):
        if not module.global_is_sum:
            raise ValueError(
                f"{name} reads the two parts of one prediction; the dual decoder's heads each predict the whole "
                "target. Set model.decoder.additive (or global_residual)."
            )
        return {
            "local": _linear_loading(module.local_module.decoder, name),
            "global": _linear_loading(module.global_module.decoder, name),
        }
    if _is_global(module) and module.own_cell_skip:
        return {"context": _linear_loading(module.decoder, name), "own_cell": module.own_skip_weight}
    raise ValueError(
        f"{name} reads the two parts of a decomposable prediction: the additive or residual dual decoder, or a "
        "global-only model with model.decoder.own_cell_skip."
    )


def global_loading(module, name: str = "the term") -> torch.Tensor:
    """The ``[genes, dims]`` loadings of the decoder that reads the global part."""
    if _is_dual(module):
        return _linear_loading(module.global_module.decoder, name)
    if _is_global(module):
        return _linear_loading(module.decoder, name)
    raise ValueError(f"{name} reads the global part's decoder; this model has none of its own.")


class OrthogonalityTerm(AuxLoss):
    """Base of the ``orth_*`` terms: orthogonality between the parts of a prediction, or within the global part.

    decoder_plan.md, D4; the functions are in :mod:`interscale.train.orthogonality`. Each term reports one value in
    [0, 1] under its name. The rows are the cells whose predictions the loss reads (any entry in ``entry_mask``), each
    graph centred on its own; the pairwise terms read at most ``optim.orthogonality.subsample`` of them, drawn from a
    private generator seeded with ``optim.seed``, so the global generators are never touched.

    A term that reads decoder weights reads them off the module that holds it. The module is kept in a tuple, which
    ``nn.Module`` does not register: it is neither a child of its own term (the terms live on the module, and a
    registered back-reference would make the state dict recurse) nor in the state dict, and a deep copy of the module
    points the copy's term at the copy. A term whose model lacks what it reads refuses at construction.
    """

    requires_views = 1
    #: The name it is registered, weighted and reported under.
    name = ""
    #: Whether the term reads embeddings or predictions of cells (all but the loading terms, which read weights).
    reads_cells = True

    def __init__(self, cfg, module=None):
        super().__init__()
        settings = cfg.optim.orthogonality
        self.subsample = int(settings.subsample)
        self.ridge = float(settings.ridge)
        self._seed = int(cfg.optim.seed)
        self._draws = 0
        if self.reads_cells and self.dropout(cfg) > 0:
            # Measured on a toy dual model (decoder_plan.md, D4): with dropout 0.1 the training value of orth_cka fell
            # to 0.02 while the validation value stayed at 0.999 -- dropout noise is independent between the two parts,
            # so the model meets the term with noise that evaluation removes. Without dropout it fell to 0.10 in
            # validation.
            raise ValueError(
                f"{self.name} reads cells, and with dropout ({self.dropout(cfg):g}) on their path training meets it "
                "with noise that evaluation removes. Set model.local_component.parameters.dropout_local and "
                "model.global_component.parameters.dropout_global to 0 (and the same in the arms it is compared with)."
            )
        self._owner = (module,) if module is not None else ()
        if module is not None:
            self.check(module)

    @staticmethod
    def dropout(cfg) -> float:
        """The largest dropout rate on the path from the input to what the term reads: the encoder's."""
        return _encoder_dropout(cfg)

    def check(self, module) -> None:
        """Raise when ``module`` lacks what the term reads."""

    @property
    def owner(self):
        if not self._owner:
            raise ValueError(f"{self.name} reads the model's decoders: build it with build_aux_losses(cfg, module).")
        return self._owner[0]

    def value(self, out: StepOutput, batch) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        return {self.name: self.value(out, batch)}

    # ------------------------------------------------------------------ rows

    def _layout(self, out: StepOutput, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``(padded_node_idx, [N] rows the loss reads, [N] graph of each row or None)``, in token order."""
        idx = out.view.padded_node_idx
        if idx is None:
            raise ValueError(f"{self.name} is per cell, and a graph-level prediction gathers no cells.")
        if out.entry_mask is None:
            rows = torch.ones(len(idx), dtype=torch.bool, device=idx.device)
        else:
            rows = out.entry_mask[: len(idx)].bool().any(dim=1)
        graph = getattr(batch, "batch", None) if batch is not None else None
        return idx, rows, (graph[idx] if graph is not None else None)

    def _embeddings(self, out: StepOutput, batch):
        """The dual model's local and global embedding of the rows the loss reads, and each row's graph."""
        idx, rows, groups = self._layout(out, batch)
        view = out.view
        if view.local_embedding is None or view.global_embedding is None:
            raise ValueError(f"{self.name} reads a local and a global embedding of the same cells: a dual model.")
        local, glob = view.local_embedding[idx][rows], view.tokens()[rows]
        return local, glob, (groups[rows] if groups is not None else None)

    def _subsample(self, *tensors):
        """At most ``subsample`` rows, the same for each tensor, drawn from the term's own generator."""
        n = len(tensors[0])
        if n <= self.subsample:
            return tensors
        generator = torch.Generator().manual_seed(self._seed * 1_000_003 + self._draws)
        self._draws += 1
        pick = torch.randperm(n, generator=generator)[: self.subsample].to(tensors[0].device)
        return tuple(None if t is None else t[pick] for t in tensors)


def _zero(*tensors: torch.Tensor) -> torch.Tensor:
    """A zero that keeps the graph: a step without enough rows contributes nothing, and no NaN."""
    return sum(t.sum() for t in tensors) * 0.0


def _require_dual(module, name: str) -> None:
    if not _is_dual(module):
        raise ValueError(
            f"{name} compares the local and the global embedding of the same cells: a CombinedModel with "
            "model.decoder.dual_decoder."
        )


def _require_parts(module, name: str) -> None:
    """Raise unless ``module`` makes its global head a sum of two parts (the decoders need not be linear)."""
    if _is_dual(module) and module.global_is_sum:
        return
    if _is_global(module) and module.own_cell_skip:
        return
    raise ValueError(
        f"{name} reads the two parts of a decomposable prediction: the additive or residual dual decoder, or a "
        "global-only model with model.decoder.own_cell_skip."
    )


@register_aux_loss("orth_cka")
class OrthCKA(OrthogonalityTerm):
    """Linear CKA of the dual model's local and global embeddings over cells: DSN's subspace orthogonality, normalised.

    Invariant to the scale and rotation of either embedding. It weighs directions by their variance, so a large
    direction the decoder ignores lowers it while a small one carries a copy (``orth_cca`` closes that).
    """

    name = "orth_cka"

    def check(self, module) -> None:
        _require_dual(module, self.name)

    def value(self, out, batch):
        local, glob, groups = self._embeddings(out, batch)
        if len(local) < 3:
            return _zero(local, glob)
        return linear_cka(centre_by_group(local, groups), centre_by_group(glob, groups))


@register_aux_loss("orth_cca")
class OrthCCA(OrthogonalityTerm):
    """Mean squared canonical correlation of the dual model's local and global embeddings over cells.

    Invariant to any invertible linear map of either embedding -- what a linear decoder can undo -- so a copy cannot
    hide in a small direction, down to ``optim.orthogonality.ridge``.
    """

    name = "orth_cca"

    def check(self, module) -> None:
        _require_dual(module, self.name)

    def value(self, out, batch):
        local, glob, groups = self._embeddings(out, batch)
        if len(local) < 3:
            return _zero(local, glob)
        return canonical_overlap(centre_by_group(local, groups), centre_by_group(glob, groups), self.ridge)


@register_aux_loss("orth_kernel_cka")
class OrthKernelCKA(OrthogonalityTerm):
    """RBF kernel CKA (normalised HSIC) of the dual model's local and global embeddings, on a subsample of the cells.

    Sees nonlinear dependence, which the linear terms do not: a global embedding that is a nonlinear function of the
    local one has a linear CKA near 0 and a kernel CKA near 1.
    """

    name = "orth_kernel_cka"

    def check(self, module) -> None:
        _require_dual(module, self.name)

    def value(self, out, batch):
        local, glob, groups = self._subsample(*self._embeddings(out, batch))
        if len(local) < 3:
            return _zero(local, glob)
        return kernel_cka(centre_by_group(local, groups), centre_by_group(glob, groups))


@register_aux_loss("orth_opl")
class OrthOPL(OrthogonalityTerm):
    """OPL's term with the two parts as the classes: the mean ``|cos|`` of every pair of a local and a global vector.

    Raw vectors on a subsample of the cells, as the paper reads them. A control rather than a separator: with two
    decoders, rotating one part into the orthogonal complement of the other meets it without removing any information.
    """

    name = "orth_opl"

    def check(self, module) -> None:
        _require_dual(module, self.name)

    def value(self, out, batch):
        local, glob, _ = self._subsample(*self._embeddings(out, batch))
        if len(local) < 1:
            return _zero(local, glob)
        return cross_cosine(local, glob)


@register_aux_loss("orth_gene_corr")
class OrthGeneCorr(OrthogonalityTerm):
    """Per gene, the squared correlation over cells of the two parts of a decomposable prediction, averaged over genes.

    The additive or residual dual decoder (``local``, ``global``) or a global-only model's own-cell skip (``context``,
    ``own_cell``), on each gene's entries in the loss. At 0 every gene's prediction is an orthogonal sum, so the
    attribution shares have no cross term. Under the residual decoder the local part is detached: only the global part
    moves. Under cell masking a hidden cell's own token is the fill, so the own-cell part is constant on the loss's
    cells and the term is 0: it needs gene masking there.
    """

    name = "orth_gene_corr"

    @staticmethod
    def dropout(cfg) -> float:
        """The encoder's dropout, and a nonlinear decoder's: the parts are the decoders' outputs."""
        decoder = cfg.model.get("decoder", None)
        rate = float(decoder.get("dropout_decoder", 0.0) or 0.0) if decoder is not None else 0.0
        nonlinear = decoder is not None and decoder.get("type", "linear") == "nonlinear"
        return max(_encoder_dropout(cfg), rate if nonlinear else 0.0)

    def check(self, module) -> None:
        _require_parts(module, self.name)

    def value(self, out, batch):
        idx, _, groups = self._layout(out, batch)
        parts = (out.parts or {}).get("global")
        if not parts or len(parts) != 2:
            raise ValueError(
                f"{self.name} reads the two parts of the global head; this step reported {sorted(parts or {})}."
            )
        a, b = parts.values()
        mask = out.entry_mask[: len(idx)] if out.entry_mask is not None else None
        return gene_correlation(a, b, mask, groups)


@register_aux_loss("orth_loadings")
class OrthLoadings(OrthogonalityTerm):
    """The overlap of the two parts' gene-space loadings: the mean squared cosine of their principal angles.

    0 when the two parts' outputs lie in orthogonal gene subspaces -- orthogonal gene programmes. Invariant to any
    invertible linear map of either part's latent space. Two subspaces of the genes can only be orthogonal when their
    dimensions add up to at most the number of genes, so a full-rank part (the raw own-cell skip) is refused.
    """

    name = "orth_loadings"
    reads_cells = False

    def check(self, module) -> None:
        loadings = part_loadings(module, self.name)
        (_, a), (_, b) = loadings.items()
        n_genes = a.shape[0]
        if a.shape[1] + b.shape[1] > n_genes:
            raise ValueError(
                f"{self.name}: the two parts read {a.shape[1]} and {b.shape[1]} dimensions into {n_genes} genes, so "
                "their gene subspaces cannot be orthogonal (a full-rank part, such as own_cell_skip_input: raw, spans "
                "every programme)."
            )

    def value(self, out, batch):
        a, b = part_loadings(self.owner, self.name).values()
        return canonical_overlap(a, b, self.ridge)


@register_aux_loss("orth_decorrelation")
class OrthDecorrelation(OrthogonalityTerm):
    """Mean squared correlation between distinct dimensions of the global embedding over cells (each standardised).

    Within one embedding, so a global-only model has it too: readable dimensions (roadmap.md, task 2), not separation.
    The normalised form of VICReg's covariance term.
    """

    name = "orth_decorrelation"

    def check(self, module) -> None:
        if not (_is_dual(module) or _is_global(module)):
            raise ValueError(f"{self.name} reads the global embedding: a GlobalModel or a dual CombinedModel.")

    def value(self, out, batch):
        _, rows, groups = self._layout(out, batch)
        tokens = out.view.tokens()[rows]
        if len(tokens) < 3:
            return _zero(tokens)
        return decorrelation(tokens, groups[rows] if groups is not None else None)


@register_aux_loss("orth_loading_ortho")
class OrthLoadingOrtho(OrthogonalityTerm):
    """Mean squared cosine between distinct loading vectors of the global part's decoder.

    Each latent dimension then loads its own gene programme: the soft orthogonality of the decoder, columns normalised.
    Within one decoder, so a global-only model has it too.
    """

    name = "orth_loading_ortho"
    reads_cells = False

    def check(self, module) -> None:
        global_loading(module, self.name)

    def value(self, out, batch):
        return loading_orthogonality(global_loading(self.owner, self.name))


@register_aux_loss("sparse_keys")
class SparseKeyPenalty(AuxLoss):
    """Attention mass on cell keys in sparse tissue, each key weighted by how sparse it is (roadmap task 3, 2026-11-09).

    The hierarchical attention computes it in its cell level, on the attention the pass uses (``HierarchicalContext.add_penalty``),
    and hands it out through ``ViewOutput.attn_penalty``: the mean over every cell query, head and layer of ``sum_k a_qk s_k``, with
    ``s_k = clamp(1 - d_k / threshold, 0, 1)`` from the key's relative density ``d_k`` on its whole section (``tl.density``). In
    [0, 1]. CLS is not penalised, so a query with nothing worth reading can put its mass there. Settings: ``optim.sparse_keys``.
    A pass without the density bins (or without a hierarchy) reports 0 with no gradient.
    """

    def __init__(self, cfg, module=None):
        super().__init__()
        hier = cfg.model.global_component.get("parameters", {}).get("hierarchy", None)
        if hier is None or hier.get("kind", "none") == "none":
            raise ValueError("optim.aux_loss_weights.sparse_keys is computed by the hierarchical attention: set hierarchy.kind.")
        if not float(cfg.optim.sparse_keys.threshold) > 0:
            raise ValueError("optim.sparse_keys.threshold must be positive.")
        key = str(cfg.optim.sparse_keys.obs_key)
        if key not in (list(cfg.dataset.get("extra_obs_keys", []) or [])):
            raise ValueError(f"optim.sparse_keys.obs_key {key!r} must reach the graphs: add it to dataset.extra_obs_keys.")

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        penalty = out.view.attn_penalty
        if penalty is None:
            return {"sparse_keys": out.y_pred.new_zeros(())}
        return {"sparse_keys": penalty.to(out.y_pred.dtype)}


def _readout_layers(module) -> list:
    """The read-out attention modules of ``module``'s transformer (``attention.kind readout``), in layer order."""
    encoder = getattr(module, "transformer_encoder", None)
    if encoder is None:
        return []
    return [layer.self_attn for layer in encoder.layers if hasattr(layer.self_attn, "null_key")]


@register_aux_loss("attn_entropy")
class AttentionEntropy(AuxLoss):
    """The read-out attention's normalised row entropy (``.claude/ccc_model_plan.md``; AMICI's attention penalty).

    The mean, over cell queries, heads and read layers, of each attention row's entropy over its open keys and the null key,
    divided by ``log`` of their number: 0 when a row reads one key (or only the null), 1 when it is uniform. Computed inside the
    attention's blocks on the weights the pass uses (``ViewOutput.attn_entropy``). Ramped from 0 to its weight over
    ``optim.attn_entropy.ramp_epochs`` (AMICI: the penalty grows once the model has found its senders); the epoch comes from the
    training plan (``module.training_epoch``). Reported raw as ``_attn_entropy_raw`` (a diagnostic, not in the objective).
    """

    def __init__(self, cfg, module=None):
        super().__init__()
        attention = cfg.model.global_component.parameters.get("attention", None)
        if attention is None or attention.get("kind", "dense") != "readout":
            raise ValueError("optim.aux_loss_weights.attn_entropy is computed by the read-out attention: set attention.kind readout.")
        self.ramp_epochs = int(cfg.optim.get("attn_entropy", {}).get("ramp_epochs", 0))
        # A tuple, not a registered child: the module holds the terms, so a registered back-reference would recurse.
        self._owner = (module,)

    def ramp(self) -> float:
        if self.ramp_epochs <= 0:
            return 1.0
        epoch = int(getattr(self._owner[0], "training_epoch", self.ramp_epochs) or 0) if self._owner[0] is not None else self.ramp_epochs
        return min(1.0, (epoch + 1) / self.ramp_epochs)

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        entropy = out.view.attn_entropy
        if entropy is None:
            zero = out.y_pred.new_zeros(())
            return {"attn_entropy": zero, "_attn_entropy_raw": zero.detach()}
        entropy = entropy.to(out.y_pred.dtype)
        return {"attn_entropy": self.ramp() * entropy, "_attn_entropy_raw": entropy.detach()}


@register_aux_loss("value_l1")
class ValueL1(AuxLoss):
    """The mean absolute value-projection weight of the read-out attention's layers (AMICI's L1 on the values): sparse messages."""

    def __init__(self, cfg, module=None):
        super().__init__()
        attention = cfg.model.global_component.parameters.get("attention", None)
        if attention is None or attention.get("kind", "dense") != "readout":
            raise ValueError("optim.aux_loss_weights.value_l1 reads the read-out attention's values: set attention.kind readout.")
        self._owner = (module,)

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        layers = _readout_layers(self._owner[0]) if self._owner[0] is not None else []
        if not layers:
            return {"value_l1": out.y_pred.new_zeros(())}
        terms = [layer.in_proj_weight.chunk(3)[2].abs().mean() for layer in layers]
        return {"value_l1": torch.stack(terms).mean().to(out.y_pred.dtype)}


@register_aux_loss("sender_sparsity")
class SenderSparsity(AuxLoss):
    """A scale-free group sparsity on the sender genes (fix 2, ``.claude/comparison.md``): the ratio of the L1 to the L2 norm of the per-gene column
    norms of the expression embedding (``input_embedding``, the map from a cell's genes to the token every key and value is built from), divided by
    ``sqrt(G)``, so it lies in ``[1 / sqrt(G), 1]``: 1 when every gene enters the tokens equally, ``1 / sqrt(G)`` when one gene does.

    Why a ratio: the tokens pass the transformer's input LayerNorm, so a plain group lasso is met by shrinking every column alike, which changes no
    prediction and selects nothing. The ratio is unchanged by any common scale; only concentrating the weight on fewer genes lowers it, which pushes
    the model to pick among genes that stand in for each other (a source and its co-varying responses) instead of spreading over all of them.
    """

    def __init__(self, cfg, module=None):
        super().__init__()
        params = cfg.model.global_component.get("parameters", {}) or {}
        if params.get("type_gex_embedding", None) != "Linear":
            raise ValueError(
                "optim.aux_loss_weights.sender_sparsity reads the learned expression embedding: set "
                "model.global_component.parameters.type_gex_embedding Linear (a GlobalModel)."
            )
        self._owner = (module,)

    @staticmethod
    def value(weight: torch.Tensor) -> torch.Tensor:
        """The penalty of an embedding weight ``[n_embed, G]``."""
        norms = weight.norm(dim=0)
        g = norms.numel()
        return norms.sum() / (norms.norm() * (g**0.5)).clamp_min(1e-12)

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        owner = self._owner[0]
        layer = getattr(owner, "input_embedding", None) if owner is not None else None
        if layer is None:
            for child in owner.modules() if owner is not None else []:
                if isinstance(getattr(child, "input_embedding", None), nn.Linear):
                    layer = child.input_embedding
                    break
        if layer is None:
            return {"sender_sparsity": out.y_pred.new_zeros(())}
        return {"sender_sparsity": self.value(layer.weight).to(out.y_pred.dtype)}


@register_aux_loss("field_corr")
class FieldCorrelation(AuxLoss):
    """Rewards attention whose sender fields correlate with the hidden genes (2.3, ``.claude/comparison.md``): for every graph, the genes hidden in
    all its rows (channel masking: the targets ``T``) and those hidden in none (the senders ``S``), the Pearson correlation over the graph's cells
    between each sender field ``f_s`` (``sum_j a_ij x_js``, ``StepOutput.fields``) and each target ``y_t``, centred per graph (or per
    ``optim.field_corr.center_key`` label within the graph: correlation beyond a region). The term is minus the mean over targets of a soft maximum
    over senders, ``sum_s softmax_s(r_st^2 / temperature) r_st^2``: the attention is pushed to read cells whose genes co-vary with what each
    receiver lacks. Only the attention carries gradient (the expression is data). Reported: ``_field_corr_max`` (mean over targets of the best
    sender's ``r^2``). Targets and senders are disjoint gene sets, so no gene is rewarded for predicting itself."""

    def __init__(self, cfg, module=None):
        super().__init__()
        settings = cfg.optim.get("field_corr", None)
        self.temperature = float(settings.get("temperature", 0.05)) if settings is not None else 0.05
        key = str(settings.get("center_key", "") or "") if settings is not None else ""
        if key:
            from interscale.tl.geome_utils import label_attribute

            self.center_attr = label_attribute(cfg, key)
        else:
            self.center_attr = None

    @staticmethod
    def _centre(values: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        codes, inverse = torch.unique(groups, return_inverse=True)
        sums = values.new_zeros(len(codes), values.shape[1]).index_add_(0, inverse, values)
        counts = torch.bincount(inverse, minlength=len(codes)).clamp_min(1).to(values.dtype)
        return values - (sums / counts[:, None])[inverse]

    def forward(self, out: StepOutput, batch) -> dict[str, torch.Tensor]:
        fields = getattr(out, "fields", None)
        if fields is None:
            raise ValueError("optim.aux_loss_weights.field_corr needs StepOutput.fields: a GlobalModel built with the term (dense attention).")
        entry = out.entry_mask
        if entry is None:
            raise ValueError("optim.aux_loss_weights.field_corr needs gene masking (an entry mask).")
        y = out.y_true.detach().to(fields.dtype)
        idx = out.view.padded_node_idx
        graph = getattr(batch, "batch", None)
        n = fields.shape[0]
        graph = torch.zeros(n, dtype=torch.long, device=fields.device) if graph is None else (graph[idx] if idx is not None else graph)
        groups = graph.clone()
        if self.center_attr is not None:
            label = getattr(batch, self.center_attr, None)
            if label is None:
                raise ValueError(f"optim.field_corr.center_key: the graphs carry no {self.center_attr!r} (add it to dataset.extra_obs_keys).")
            label = label.argmax(dim=1) if label.dim() == 2 else label
            label = label[idx] if idx is not None else label
            groups = graph * (int(label.max()) + 1) + label.long()
        losses, best = [], []
        for b in torch.unique(graph).tolist():
            rows = graph == b
            if int(rows.sum()) < 8:
                continue
            e = entry[rows]
            targets = e.all(dim=0)
            senders = ~e.any(dim=0)
            if not bool(targets.any()) or not bool(senders.any()):
                continue
            f = self._centre(fields[rows][:, senders], groups[rows])
            t = self._centre(y[rows][:, targets], groups[rows])
            r = (f.T @ t) / (f.norm(dim=0)[:, None] * t.norm(dim=0)[None, :]).clamp_min(1e-8)  # [S, T]
            r2 = r**2
            weights = torch.softmax(r2 / self.temperature, dim=0)
            losses.append(-(weights * r2).sum(dim=0).mean())
            best.append(r2.max(dim=0).values.mean().detach())
        if not losses:
            zero = fields.sum() * 0.0
            return {"field_corr": zero, "_field_corr_max": zero.detach()}
        return {"field_corr": torch.stack(losses).mean(), "_field_corr_max": torch.stack(best).mean()}
