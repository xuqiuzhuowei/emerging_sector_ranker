"""
================================================================================
 SECTOR RANKER · schemas.py
================================================================================
Types and data structures shared across the whole module. No logic file
(stage0, stage1, momentum, divergence, combination, output) should
redefine these structures: everything imports from here to guarantee
data flows between stages under the same "contract".

(It is named schemas.py rather than types.py on purpose, to avoid
colliding with Python's standard `types` module.)

Contains no calculation logic, only data definitions.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from enum import Enum


# ── Company and universe identification ────────────────────────────────────

@dataclass(frozen=True)
class CompanyIdentifier:
    """Minimal identity of a company as referenced by Bloomberg.

    bbg_ticker: full ticker with yellow key, e.g. "MRNA US Equity".
    gics_sub_industry: GICS sub-industry code, used to confirm sector
        membership on each historical date.
    """
    bbg_ticker: str
    name: str
    gics_sub_industry: str | None = None


class ExitReason(str, Enum):
    """Reason a company stops being active in the universe.

    Distinguishing the reason is necessary because the point-in-time
    universe module must retain both bankruptcies and acquisitions in
    the history: both are relevant information for avoiding
    survivorship bias, but they are treated differently in the
    analyst's subsequent qualitative analysis (an acquisition is not a
    failure signal).
    """
    NONE = "none"                 # still active
    BANKRUPTCY = "bankruptcy"
    ACQUIRED = "acquired"
    MERGED = "merged"
    DELISTED_OTHER = "delisted_other"


@dataclass(frozen=True)
class CompanyRecord:
    """State of a company on a specific date within the sector universe."""
    identifier: CompanyIdentifier
    as_of_date: date
    market_cap: float | None
    currency: str | None
    is_active: bool
    exit_reason: ExitReason = ExitReason.NONE
    exit_date: date | None = None


@dataclass(frozen=True)
class UniverseSnapshot:
    """Full sector universe reconstructed for a given historical date.

    Includes both companies active on as_of_date and companies that
    were active on as_of_date but are no longer active today
    (bankrupt, acquired, delisted) — that is precisely the
    anti-survivorship-bias purpose of this structure.
    """
    sector_id: str
    as_of_date: date
    companies: tuple[CompanyRecord, ...]


# ── Stage -1: archetype ─────────────────────────────────────────────────────────

class Archetype(str, Enum):
    """Company archetype, detected by observable RULES (not ML).

    Determines which buckets are active in the Stage 1 combination
    (see config.ARCHETYPE_BUCKET_ACTIVATION) and which gate Stage 0
    uses (see stage0_survival/survival_gate.py).

    SCALING: TTM revenue > 0 and stable/growing over 3+ quarters.
    PRE_REVENUE_PIPELINE: revenue ≈ 0 or sporadic + high R&D spend
        relative to total opex.
    HYBRID_TRANSITION: meets both conditions at once (e.g. a division
        with already-scaling revenue coexisting with an early-stage
        pipeline that is still R&D-intensive).
    """
    SCALING = "scaling"
    PRE_REVENUE_PIPELINE = "pre_revenue_pipeline"
    HYBRID_TRANSITION = "hybrid_transition"


@dataclass(frozen=True)
class ArchetypeResult:
    """Result of Stage -1 for a company on as_of_date.

    rule_inputs: raw values used for the classification (e.g.
        revenue_stable_or_growing_quarters, revenue_near_zero, rd_to_opex_ratio),
        kept so the analyst can audit why the archetype was assigned
        — the classification is 100% rule-based, never a black box.
    """
    ticker: str
    as_of_date: date
    archetype: Archetype
    rule_inputs: dict[str, float | bool]


# ── Stage 0: survival ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SurvivalScore:
    """Result of Stage 0. The method used depends on the archetype
    detected in Stage -1 (see stage0_survival/survival_gate.py):

    - SCALING / HYBRID_TRANSITION -> Merton/KMV-style distance-to-default,
      PERMISSIVE: elevated_risk_flag is purely informational, excluded is
      always False, no later stage should use it to discard the company.
    - PRE_REVENUE_PIPELINE -> cash runway as a DOMINANT gate: this is the
      only branch of Stage 0 that can set excluded=True (runway below
      the configured threshold AND no recently announced financing).
      Here it is a deliberate binary cutoff, unlike the rest of Stage
      0's design.

    distance_to_default/prob_default_implied remain None when the
    applied method is "cash_runway_gate" (Merton is not computed for
    pre-revenue); cash_runway_months/recent_financing_detected remain
    None when the applied method is "merton_kmv".
    """
    ticker: str
    as_of_date: date
    method: str  # "merton_kmv" | "cash_runway_gate"
    distance_to_default: float | None
    prob_default_implied: float | None
    elevated_risk_flag: bool
    cash_runway_months: float | None = None
    recent_financing_detected: bool | None = None
    excluded: bool = False
    exclusion_reason: str | None = None


# ── Stage 1: factor buckets ────────────────────────────────────────────────────

@dataclass(frozen=True)
class FactorScore:
    """A company's score within a factor bucket, across its different
    normalization phases.

    raw_value: factor value before normalization (factor's own units).
    cross_sectional_z: z-score calculated against the rest of the sector on as_of_date.
    size_neutralized_z: cross_sectional_z after neutralizing the size
        effect (market cap), which is the figure actually used downstream.
    """
    ticker: str
    as_of_date: date
    bucket_name: str
    raw_value: float | None
    cross_sectional_z: float | None
    size_neutralized_z: float | None


@dataclass(frozen=True)
class BucketResult:
    """Result of a factor bucket for the whole universe on as_of_date."""
    bucket_name: str
    as_of_date: date
    scores: dict[str, FactorScore] = field(default_factory=dict)


# ── Momentum and divergence ──────────────────────────────────────────────────────

class DivergenceLevel(str, Enum):
    """Alert level for the price-vs-fundamentals divergence, for manual
    review by the analyst. Does not affect the combined score."""
    NONE = "none"
    WATCH = "watch"
    HIGH = "high"


@dataclass(frozen=True)
class DivergenceFlag:
    """Flag for the divergence between price momentum and the composite
    fundamental score.

    divergence_score = z(momentum) - z(composite fundamental score). This
    field is a side output for the analyst: it never feeds into the
    combined score from the combination stage.

    divergence_score_cross_sectional: divergence_score RE-normalized
    cross-sectionally over the whole universe before classifying into
    NONE/WATCH/HIGH (see divergence/divergence_flag.py, classify_divergence
    and Methodology Memo §5.9). Necessary because z(momentum) - z(fundamental)
    does NOT have a standard deviation of 1 even though both terms do
    individually (Var(diff) = 2·(1-ρ), and the fundamental composite
    averages several buckets, with σ<1) — without this second
    normalization, "1.5" does not mean 1.5 standard deviations of the
    sector's actual divergence distribution, and it means something
    different on every run depending on how correlated momentum and
    fundamentals are that day. It is this field, not divergence_score,
    that is compared against the thresholds in
    config.DivergenceConfig.
    """
    ticker: str
    as_of_date: date
    momentum_z: float
    fundamental_composite_z: float
    divergence_score: float
    divergence_score_cross_sectional: float
    level: DivergenceLevel


# ── Cross-cutting legal/regulatory risk flag ────────────────────────────

class LegalRiskLevel(str, Enum):
    """Level of the legal/regulatory risk flag (litigation, warning
    letters, lawsuits). It is cross-cutting and NOT coupled to any
    scoring bucket or the combined score — it is purely informational
    for the analyst, same as DivergenceLevel."""
    NONE = "none"
    WATCH = "watch"
    HIGH = "high"


@dataclass(frozen=True)
class LegalRiskFlag:
    """A company's legal/regulatory risk flag, built solely from
    Bloomberg fields (active litigation, regulatory warning letters,
    recent lawsuits). Not derived from text analysis or sources outside
    Bloomberg for now.

    Deliberately independent from any Stage 1 bucket and from the
    combined score: it is a separate due-diligence layer for the
    analyst, not a scoring signal.
    """
    ticker: str
    as_of_date: date
    has_active_litigation: bool
    has_recent_warning_letter: bool
    has_recent_lawsuit: bool
    level: LegalRiskLevel


# ── Combination and output ────────────────────────────────────────────────────────

class WeightingMode(str, Enum):
    """Weighting mode used in a specific run of the combination stage
    (see combination/risk_parity.py).

    PROVISIONAL: there was not enough bucket_history (fewer than
        CombinationConfig.min_bucket_history_quarters quarters) to
        reliably estimate each bucket's volatility, so equal weights
        were used across active buckets (momentum is still capped by
        MomentumConfig.bucket_weight_cap).
    CALIBRATED: there was enough history and real risk parity was used
        (weight ∝ 1/bucket volatility).

    This mode must remain visible in the final output (AnalystRankingRow):
    the analyst needs to know whether that run's ranking relied on
    calibrated weights or on the provisional fallback.
    """
    PROVISIONAL = "provisional"
    CALIBRATED = "calibrated"


@dataclass(frozen=True)
class CombinedScore:
    """A company's combined score after risk-parity weighting
    (or, in the future, Information-Coefficient weighting) of the
    Stage 1 buckets plus momentum.

    weights_used and bucket_contributions only include buckets with
    available data for this company (size_neutralized_z not null): the
    weights are RENORMALIZED over those available buckets before
    combining, instead of imputing 0 for missing ones (see
    combination/risk_parity.py, combine_buckets — corrects the
    mean-reversion bias documented in Methodology Memo §5.8: an
    imputed z=0 is the sector MEAN, not an absence of information).
    buckets_used makes explicit how many buckets actually went into
    combined_score, so that two companies with a different number of
    available buckets are not read as directly comparable without
    nuance.
    """
    ticker: str
    as_of_date: date | None
    combined_score: float
    weights_used: dict[str, float]
    bucket_contributions: dict[str, float]
    weighting_mode: WeightingMode
    buckets_used: int


@dataclass(frozen=True)
class AnalystRankingRow:
    """Final row of the output table consumed by the human analyst.

    Each bucket appears in its own column (not just the total score) so
    the analyst can see where the ranking comes from, and the
    divergence and legal/regulatory risk flags are shown separately,
    never mixed into combined_score. detected_archetype and
    survival_method make it traceable which weight profile and which
    survival gate were applied.
    """
    rank: int
    ticker: str
    name: str
    detected_archetype: Archetype
    combined_score: float
    quality_growth_score: float | None
    innovation_score: float | None
    pipeline_score: float | None
    informed_sentiment_score: float | None
    momentum_score: float | None
    survival_method: str
    survival_distance_to_default: float | None
    survival_elevated_risk_flag: bool | None
    survival_cash_runway_months: float | None
    divergence_level: DivergenceLevel
    divergence_score: float | None
    legal_risk_level: LegalRiskLevel
    weighting_mode: WeightingMode
    buckets_used: int
