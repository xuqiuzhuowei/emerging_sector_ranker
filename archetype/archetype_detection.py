"""
================================================================================
 SECTOR RANKER · archetype/archetype_detection.py
================================================================================
Stage -1 (before Stage 0): per-company archetype detection, based on
observable rules — NO machine learning, NO clustering. Each rule is
explicit and auditable directly from raw Bloomberg data.

    "Scaling" (Archetype.SCALING):
        TTM revenue > 0 and stable/growing over 3+ quarters.
    "Pre-revenue/pipeline" (Archetype.PRE_REVENUE_PIPELINE):
        revenue ≈ 0 or sporadic + high R&D spend relative to opex.
    "Hybrid transition" (Archetype.HYBRID_TRANSITION):
        meets both conditions simultaneously.

The archetype detected here determines, downstream:
    - which gate Stage 0 uses (see stage0_survival/survival_gate.py):
      permissive Merton/KMV for SCALING/HYBRID_TRANSITION, cash runway
      as the dominant gate for PRE_REVENUE_PIPELINE.
    - which buckets are active in the combination stage (see
      config.ARCHETYPE_BUCKET_ACTIVATION) and, only for HYBRID_TRANSITION,
      the pipeline_probabilistic attenuation (see
      config.HYBRID_PIPELINE_ATTENUATION_FACTOR and
      combination/risk_parity.py, apply_archetype_weight_priors).

This stage does NOT modify the internal calculation logic of any Stage 1
bucket (quality_growth, innovation, pipeline_probabilistic,
informed_sentiment): those files remain unchanged.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date

import pandas as pd

from bloomberg_client import get_historical_data_with_periodicity_fallback
from config import ArchetypeConfig
from schemas import Archetype, ArchetypeResult, UniverseSnapshot

# Mnemonics confirmed 2026-07-10 against AAPL US Equity (see
# verify_bloomberg_fields.py / bloomberg_client.FIELD_MNEMONICS). Bloomberg
# returns these three in millions of the sector's currency (AAPL: ~90,000-
# 140,000 = ~$90-140B/quarter) — ArchetypeConfig.revenue_near_zero_threshold
# is on the same scale, no conversion needed here.
_REVENUE_FIELD = "SALES_REV_TURN"
_RD_FIELD = "IS_RD_EXPEND"
_OPEX_FIELD = "IS_OPERATING_EXPN"


@dataclass(frozen=True)
class ArchetypeInputs:
    """Series required to apply the classification rules.

    revenue_history: TTM revenue (or quarterly, to be defined at
        implementation time) for the last cfg.lookback_quarters quarters.
    rd_expense_history / opex_history: used to build the R&D/opex ratio.
    """
    ticker: str
    revenue_history: pd.Series
    rd_expense_history: pd.Series
    opex_history: pd.Series


def fetch_archetype_inputs(
    ticker: str,
    as_of_date: date,
    cfg: ArchetypeConfig,
) -> ArchetypeInputs:
    """Downloads from Bloomberg the periodic series required for
    rule-based classification: revenue, R&D expense, and opex for the
    last cfg.lookback_quarters periods preceding as_of_date.

    Uses bloomberg_client.get_historical_data_with_periodicity_fallback:
    not all markets report quarterly (Australia, Hong Kong, etc. typically
    report semi-annually/annually — confirmed 2026-07-15 with LYC AU
    Equity and 9660/9880 HK Equity, which returned 0 rows when a fixed
    QUARTERLY periodicity was requested, despite being normal operating
    companies), so QUARTERLY -> SEMI_ANNUALLY -> YEARLY is tried in order
    and the first one that returns data is used. None of the
    classification rules (is_revenue_stable_or_growing,
    is_revenue_near_zero_or_sporadic, is_rd_intensity_high) assume "4
    periods = 1 year", so ArchetypeInputs does not need to know which
    periodicity was detected — unlike quality_growth.py, which does need
    it for the year-over-year acceleration calculation.

    Returns
    -------
    ArchetypeInputs with the three series aligned by period, each
    trimmed to the last cfg.lookback_quarters periods available (there
    may be fewer if the issuer has less history, e.g. a recent IPO).
    """
    df, _periodicity, _periods_per_year = get_historical_data_with_periodicity_fallback(
        tickers=[ticker],
        fields=[_REVENUE_FIELD, _RD_FIELD, _OPEX_FIELD],
        as_of_date=as_of_date,
        lookback_periods=cfg.lookback_quarters,
    )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    def _series_for(field: str) -> pd.Series:
        series = df.loc[df["field"] == field].set_index("date")["value"]
        return series.iloc[-cfg.lookback_quarters :]

    return ArchetypeInputs(
        ticker=ticker,
        revenue_history=_series_for(_REVENUE_FIELD),
        rd_expense_history=_series_for(_RD_FIELD),
        opex_history=_series_for(_OPEX_FIELD),
    )


def is_revenue_stable_or_growing(revenue_history: pd.Series, min_quarters: int) -> bool:
    """"Scaling" rule: True if there are at least min_quarters consecutive
    quarters (the most recent ones) with TTM revenue > 0 and no declines
    (stable or growing quarter over quarter).

    Assumes revenue_history is sorted in ascending chronological order
    (the most recent quarter is the last element) — a contract that
    fetch_archetype_inputs must honor.

    Returns
    -------
    True/False according to the rule above.
    """
    if len(revenue_history) < min_quarters:
        return False
    recent = revenue_history.iloc[-min_quarters:]
    if (recent <= 0).any():
        return False
    return bool((recent.diff().dropna() >= 0).all())


def is_revenue_near_zero_or_sporadic(revenue_history: pd.Series, near_zero_threshold: float) -> bool:
    """"Pre-revenue/pipeline" rule: True if recent revenue is
    consistently below near_zero_threshold, or if the series is erratic
    (quarters with revenue and quarters without, typical of one-off
    milestone/licensing payments rather than recurring sales).

    "Erratic" is interpreted as: at least one quarter below the
    threshold AND at least one quarter above it, within the available
    history — the mix is the signal, not the average level.

    Returns
    -------
    True/False according to the rule above.
    """
    if revenue_history.empty:
        return True

    below = revenue_history < near_zero_threshold
    latest_near_zero = bool(below.iloc[-1])
    sporadic = bool(below.any() and (~below).any())
    return latest_near_zero or sporadic


def is_rd_intensity_high(
    rd_expense_history: pd.Series,
    opex_history: pd.Series,
    rd_to_opex_high_threshold: float,
) -> bool:
    """"Pre-revenue/pipeline" rule: True if the recent R&D/opex ratio
    exceeds rd_to_opex_high_threshold.

    "Recent" = the latest quarter available in both series (not a
    historical average, so as to react quickly to a real change in R&D
    intensity rather than smoothing it out).

    Returns
    -------
    True/False according to the rule above.
    """
    if rd_expense_history.empty or opex_history.empty:
        return False
    latest_opex = opex_history.iloc[-1]
    if latest_opex is None or pd.isna(latest_opex) or latest_opex == 0:
        return False
    latest_rd = rd_expense_history.iloc[-1]
    if latest_rd is None or pd.isna(latest_rd):
        return False
    return bool((latest_rd / latest_opex) > rd_to_opex_high_threshold)


def classify_archetype(inputs: ArchetypeInputs, cfg: ArchetypeConfig) -> ArchetypeResult:
    """Applies the three rules (is_revenue_stable_or_growing,
    is_revenue_near_zero_or_sporadic, is_rd_intensity_high) and determines
    the archetype using the following exhaustive, deterministic partition:

        pre_revenue_signature = near_zero_or_sporadic AND rd_high
        stable = stable_or_growing

        stable and pre_revenue_signature       -> HYBRID_TRANSITION
            (meets both conditions "simultaneously": revenue already
            scaling while still carrying an R&D-intensive profile)
        stable and NOT pre_revenue_signature   -> SCALING
        NOT stable and pre_revenue_signature   -> PRE_REVENUE_PIPELINE
        NOT stable and NOT pre_revenue_signature -> case not explicitly
            covered by the original definition (existing revenue but
            neither stable/growing nor with a high R&D profile — e.g. a
            mature company in decline with no relevant pipeline).
            Deterministic fallback: SCALING if revenue is NOT
            near_zero/sporadic (it is still, in essence, a business with
            established revenue, even if not growing), PRE_REVENUE_PIPELINE
            otherwise. This is recorded in rule_inputs["fallback_applied"]
            so the analyst can detect and review these edge cases.

    Returns
    -------
    ArchetypeResult with the assigned archetype and rule_inputs containing
    the raw values/booleans used, so the analyst can audit the
    classification.
    """
    stable = is_revenue_stable_or_growing(inputs.revenue_history, cfg.min_stable_growth_quarters)
    near_zero_or_sporadic = is_revenue_near_zero_or_sporadic(
        inputs.revenue_history, cfg.revenue_near_zero_threshold
    )
    rd_high = is_rd_intensity_high(
        inputs.rd_expense_history, inputs.opex_history, cfg.rd_to_opex_high_threshold
    )
    pre_revenue_signature = near_zero_or_sporadic and rd_high

    fallback_applied = False
    if stable and pre_revenue_signature:
        archetype = Archetype.HYBRID_TRANSITION
    elif stable:
        archetype = Archetype.SCALING
    elif pre_revenue_signature:
        archetype = Archetype.PRE_REVENUE_PIPELINE
    else:
        fallback_applied = True
        archetype = (
            Archetype.PRE_REVENUE_PIPELINE if near_zero_or_sporadic else Archetype.SCALING
        )

    as_of_date = (
        inputs.revenue_history.index[-1]
        if not inputs.revenue_history.empty
        else date.today()
    )
    return ArchetypeResult(
        ticker=inputs.ticker,
        as_of_date=as_of_date,
        archetype=archetype,
        rule_inputs={
            "revenue_stable_or_growing": stable,
            "revenue_near_zero_or_sporadic": near_zero_or_sporadic,
            "rd_intensity_high": rd_high,
            "fallback_applied": fallback_applied,
        },
    )


def detect_archetypes_for_universe(
    snapshot: UniverseSnapshot,
    cfg: ArchetypeConfig,
) -> dict[str, ArchetypeResult]:
    """Orchestrates Stage -1 for all companies in the snapshot:
    fetch_archetype_inputs -> classify_archetype.

    A ticker that fails here (e.g. no fundamental data in Bloomberg — a
    money market fund, ETF, or other vehicle that slipped into a ticker
    list imported from an index/basket) cannot be classified and
    therefore cannot continue in the pipeline (Stage 0 depends on the
    archetype to choose its gate). A warning is logged and the ticker is
    OMITTED from the returned dictionary instead of aborting the
    calculation for the entire universe over a single problematic ticker;
    it is the caller's responsibility (see pipeline.run_sector_ranking)
    to filter the snapshot down to the tickers present in the result
    before continuing to Stage 0.

    Returns
    -------
    Dictionary {ticker: ArchetypeResult} for the companies in the
    snapshot that could be classified (may be a subset if some failed).
    """
    result: dict[str, ArchetypeResult] = {}
    for company in snapshot.companies:
        ticker = company.identifier.bbg_ticker
        try:
            inputs = fetch_archetype_inputs(ticker, snapshot.as_of_date, cfg)
            result[ticker] = classify_archetype(inputs, cfg)
        except Exception as exc:
            print(f"[warning] {ticker}: could not detect archetype, excluded from ranking ({exc})")
    return result


def get_bucket_activation_profile(
    archetype: Archetype,
    activation_table: dict[str, dict[str, bool]],
) -> dict[str, bool]:
    """Looks up in activation_table (normally
    config.ARCHETYPE_BUCKET_ACTIVATION) which buckets are active (True) or
    inactive (False) for the given archetype. There are no numeric weights
    here — only the activation boolean; the 0.5x attenuation of
    pipeline_probabilistic for HYBRID_TRANSITION is a separate case
    (config.HYBRID_PIPELINE_ATTENUATION_FACTOR), not an entry in this
    table.

    Returns
    -------
    Dictionary {bucket_name: active/inactive}, exactly as defined in
    activation_table for that archetype (not yet combined with risk
    parity volatility; that happens in
    combination.risk_parity.apply_archetype_weight_priors).
    """
    return activation_table[archetype.value]
