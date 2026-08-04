"""
================================================================================
 SECTOR RANKER · config.py
================================================================================
All module configuration lives here. The sector to analyze is a prior
human decision (the system does not choose it): SectorConfig simply
formalizes it so the rest of the modules know which universe, which
reference index, and which pipeline granularity to use.

Modifying this file is enough to adapt the ranking to a different sector
without touching the architecture.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from enum import Enum


class PipelineGranularity(str, Enum):
    """Granularity at which the probabilistic pipeline bucket is evaluated
    (see stage1_factors/pipeline_probabilistic.py).

    PROJECT_LEVEL: one item per individual project/molecule/patent — suited
        for biotech or sectors with discrete, publicly trackable assets
        (e.g. FDA clinical phases).
    CATEGORY_LEVEL: one item per program category/archetype — suited for
        sectors where project-by-project detail is not publicly
        observable or not comparable across companies (e.g. aerospace,
        where items are grouped by contract/program type instead of by
        individual program).
    """
    PROJECT_LEVEL = "project_level"
    CATEGORY_LEVEL = "category_level"


@dataclass(frozen=True)
class SectorConfig:
    """Definition of the target sector, decided externally by the analyst.

    IMPORTANT (module input, for now): the live execution of the
    ranking (pipeline.run_sector_ranking) ALWAYS receives a list of
    tickers already resolved by hand by the analyst (see
    universe.point_in_time.build_snapshot_from_ticker_list) — the module
    does not build or assume any automatic universe-resolution logic
    yet. bbg_index_ticker/gics_codes/custom_peer_tickers are reserved
    exclusively for a future automatic point-in-time reconstruction
    used in validation/backtesting (see
    universe.point_in_time.get_active_constituents_asof and
    pipeline.run_universe_only), which today does NOT take part in the
    live execution.

    sector_id: short internal identifier, e.g. "biotech_us_smallcap".
    bbg_index_ticker: Bloomberg index or basket that would define sector
        membership for the future automatic reconstruction (optional today).
    gics_codes: GICS codes (sub-industry or industry), reserved for that
        same future automatic reconstruction.
    custom_peer_tickers: reserved for the future automatic reconstruction;
        NOT the current ticker-input mechanism (see
        pipeline.run_sector_ranking, which receives `tickers: list[str]`
        directly).
    currency: reference currency for comparing market caps and monetary
        magnitudes across companies in the sector.
    pipeline_granularity: see PipelineGranularity.
    """
    sector_id: str
    bbg_index_ticker: str | None = None
    gics_codes: tuple[str, ...] = ()
    custom_peer_tickers: tuple[str, ...] = ()
    currency: str = "USD"
    pipeline_granularity: PipelineGranularity = PipelineGranularity.PROJECT_LEVEL


@dataclass(frozen=True)
class UniverseConfig:
    """Parameters for the point-in-time universe reconstruction.

    lookback_years: how many years back the historical universe is
        reconstructed (for point 1: validating future backtests without
        survivorship bias).
    rebalance_frequency: frequency at which the historical universe
        snapshot is recalculated ("M", "Q", ...); does not affect the
        live ranking, which always uses a single as_of_date.
    """
    lookback_years: int = 10
    rebalance_frequency: str = "Q"


@dataclass(frozen=True)
class ArchetypeConfig:
    """Parameters for Stage -1 (rule-based archetype detection, not ML).

    All thresholds are starting heuristics, pending calibration
    with real usage data — same as DivergenceConfig.

    lookback_quarters: quarterly history window evaluated to
        classify the archetype.
    min_stable_growth_quarters: minimum number of consecutive quarters with
        TTM revenue > 0 and stable/growing to qualify as "scaling".
    revenue_near_zero_threshold: quarterly revenue level, IN
        MILLIONS of the sector's currency (same scale as returned by
        Bloomberg for SALES_REV_TURN via BDH — confirmed 2026-07-10:
        AAPL is around 90,000-140,000, i.e. ~$90-140B/quarter in
        millions, not raw currency), below which revenue is
        considered "≈ 0" for the purpose of detecting the
        "pre-revenue/pipeline" archetype.
    rd_to_opex_high_threshold: R&D/opex ratio above which R&D spend
        is considered "high" (also part of the "pre-revenue/pipeline"
        condition). It's a ratio between two fields with the same
        scale, so it doesn't depend on whether they're in millions or not.
    """
    lookback_quarters: int = 8
    min_stable_growth_quarters: int = 3
    revenue_near_zero_threshold: float = 1.0
    rd_to_opex_high_threshold: float = 0.40


# Bucket activation by archetype for Stage 1: ONLY a boolean per
# (archetype, bucket) — not a table of numeric weights. A bucket with
# False is left out of the combination for that archetype (its weight
# is redistributed among the active buckets via risk parity, see
# combination/risk_parity.py, apply_archetype_weight_priors); with True
# it participates normally.
#
# Only deactivation: pipeline_probabilistic is False for "scaling" —
# a company with already-established revenue (e.g. HIMS) has no trial/
# approval-phase pipeline worth valuing, so the bucket adds no
# information for that archetype. It remains True for "pre_revenue_pipeline"
# (where it is central) and for "hybrid_transition" (attenuated, not
# disabled, via HYBRID_PIPELINE_ATTENUATION_FACTOR). The rest of the
# buckets (quality_growth, innovation, informed_sentiment) are active
# across all three archetypes.
#
# Bucket keys used: "quality_growth", "innovation",
# "pipeline_probabilistic", "informed_sentiment", "momentum".
ARCHETYPE_BUCKET_ACTIVATION: dict[str, dict[str, bool]] = {
    "scaling": {
        "quality_growth": True,
        "innovation": True,
        "pipeline_probabilistic": False,
        "informed_sentiment": True,
        "momentum": True,
    },
    "pre_revenue_pipeline": {
        "quality_growth": True,
        "innovation": True,
        "pipeline_probabilistic": True,
        "informed_sentiment": True,
        "momentum": True,
    },
    "hybrid_transition": {
        "quality_growth": True,
        "innovation": True,
        "pipeline_probabilistic": True,
        "informed_sentiment": True,
        "momentum": True,
    },
}

# Single attenuation multiplier (not a table): halves the
# risk-parity weight of the "pipeline_probabilistic" bucket, and ONLY
# for the "hybrid_transition" archetype — does not apply to scaling or
# pre_revenue_pipeline. See combination/risk_parity.py,
# apply_archetype_weight_priors.
HYBRID_PIPELINE_ATTENUATION_FACTOR: float = 0.5


@dataclass(frozen=True)
class CashRunwayConfig:
    """Parameters for the cash runway gate, used in Stage 0 ONLY for
    companies with the PRE_REVENUE_PIPELINE archetype (see
    stage0_survival/cash_runway_gate.py). Unlike Merton/KMV, this gate
    CAN exclude companies from the ranking.

    Provisional/heuristic values, pending calibration.

    min_runway_months: threshold of remaining cash-runway months below
        which the company is flagged as a candidate for exclusion.
    recent_financing_lookback_days: lookback window in which a recently
        announced financing event is searched for (capital raise, round,
        etc.); if one exists, the company is NOT excluded even if its
        runway is below the threshold, because the balance sheet does
        not yet reflect the newly raised cash.
    financing_surplus_materiality_pct: materiality threshold for the
        recent-financing PROXY (see
        stage0_survival/cash_runway_gate.py::has_recent_financing_announcement).
        There is no confirmed structured Bloomberg field for "announced
        financing", so it is inferred from balance-sheet dynamics
        itself: a quarter counts as financing if the cash increase
        exceeds what operating cash flow alone would explain by more
        than this % of the prior quarter's cash. Starting heuristic,
        pending calibration.
    """
    min_runway_months: float = 12.0
    recent_financing_lookback_days: int = 180
    financing_surplus_materiality_pct: float = 0.10


@dataclass(frozen=True)
class SurvivalConfig:
    """Parameters for the Merton/KMV branch of Stage 0, applied to
    companies with the SCALING or HYBRID_TRANSITION archetype (see
    stage0_survival/survival_gate.py). PRE_REVENUE_PIPELINE companies
    use CashRunwayConfig instead.

    horizon_years: horizon of the Merton/KMV calculation (typically 1 year).
    equity_vol_lookback_days: window for estimating equity volatility
        used as an input to the model.
    elevated_risk_zscore_threshold: threshold used only to flag
        elevated_risk_flag informationally — never to exclude companies.
        The design is deliberately permissive: the cost of excluding a
        valid company in this branch is higher than that of letting a
        dubious one through to Stage 1.
    """
    horizon_years: float = 1.0
    equity_vol_lookback_days: int = 252
    elevated_risk_zscore_threshold: float = -1.5


@dataclass(frozen=True)
class InformedSentimentConfig:
    """Parameters for reconciling the frequency mismatch between
    analyst revisions (daily) and institutional/insider ownership
    (quarterly). See stage1_factors/informed_sentiment.py for the
    detail of the problem and the alignment strategy.

    ownership_max_staleness_days: after how many days without a new
        quarterly figure the data is considered "stale" and given less weight.
    ownership_decay_halflife_days: half-life of the age-based weighting
        applied to the latest available quarterly figure.
    """
    ownership_max_staleness_days: int = 120
    ownership_decay_halflife_days: int = 45


@dataclass(frozen=True)
class MomentumConfig:
    """Parameters for the momentum bucket (confirmation, not ranking driver).

    momentum_window_days / vol_window_days: windows for volatility-adjusted
        momentum (not raw return).
    bucket_weight_cap: weight ceiling that momentum can receive in the
        final combination, to ensure it acts as confirmation and
        not as a ranking driver.
    """
    momentum_window_days: int = 252
    vol_window_days: int = 63
    bucket_weight_cap: float = 0.10


@dataclass(frozen=True)
class DivergenceConfig:
    """Classification thresholds for the price-vs-fundamentals
    divergence flag (see schemas.DivergenceLevel).

    The default values are starting HEURISTICS, pending calibration
    with real usage data — they are not a validated statistical
    result over this universe.

    watch_zscore_threshold: |divergence| threshold (in cross-sectional
        standard deviations) above which WATCH is flagged.
        Starting value: 1.5.
    high_zscore_threshold: |divergence| threshold above which
        HIGH is flagged.
    tracking_window_days: tracking window over which the persistence of
        the divergence is followed (not just the instantaneous cut at
        as_of_date). Starting value: ~1 quarter (63 sessions).
    """
    watch_zscore_threshold: float = 1.5
    high_zscore_threshold: float = 2.0
    tracking_window_days: int = 63


@dataclass(frozen=True)
class CombinationConfig:
    """Parameters for the bucket-combination stage.

    bucket_vol_lookback_days: history window used to estimate the
        volatility of each bucket (risk parity = weight ∝ 1/vol).
    min_bucket_history_quarters: minimum number of bucket_history
        quarters needed to consider each bucket's estimated volatility
        reliable. Below this threshold, combination/risk_parity.py uses
        PROVISIONAL mode (equal weights across active buckets) instead
        of real risk parity (CALIBRATED mode) — see
        schemas.WeightingMode. Heuristic value within the requested
        4-8 quarter range; 6 as a starting midpoint.
    use_ic_weighting: switch to enable Information-Coefficient-based
        weighting in the future (see combination/ic_weighting.py).
        Must remain False until sufficient panel history is available;
        the extension point is already prepared but not implemented.
    """
    bucket_vol_lookback_days: int = 252
    min_bucket_history_quarters: int = 6
    use_ic_weighting: bool = False


@dataclass(frozen=True)
class OutputConfig:
    """Parameters for the analyst-facing output table.

    The output is ALWAYS an Excel file (not CSV, not a dashboard): the
    analyst opens the resulting .xlsx directly. export_format is
    intentionally fixed to "xlsx" — it is not a menu of options.

    Execution is on demand (the analyst launches it whenever they want
    to analyze a sector): this module neither includes nor assumes any
    scheduler/cron; every run of pipeline.run_sector_ranking produces
    a new file.
    """
    top_n: int = 5
    output_dir: str = "output"
    export_format: str = "xlsx"


@dataclass(frozen=True)
class RankingConfig:
    """Aggregate configuration grouping all of the above for a
    specific ranking run. It is the only object pipeline.py
    needs to receive besides SectorConfig and the analysis date."""
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    archetype: ArchetypeConfig = field(default_factory=ArchetypeConfig)
    cash_runway: CashRunwayConfig = field(default_factory=CashRunwayConfig)
    survival: SurvivalConfig = field(default_factory=SurvivalConfig)
    informed_sentiment: InformedSentimentConfig = field(default_factory=InformedSentimentConfig)
    momentum: MomentumConfig = field(default_factory=MomentumConfig)
    divergence: DivergenceConfig = field(default_factory=DivergenceConfig)
    combination: CombinationConfig = field(default_factory=CombinationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
