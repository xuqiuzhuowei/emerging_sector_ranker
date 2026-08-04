"""
================================================================================
 SECTOR RANKER · stage1_factors/quality_growth.py
================================================================================
Stage 1 "Quality/growth" bucket. Deliberately measures TRAJECTORY, not
level: a company with a low but consistently improving margin scores
better than one with a high but flat or deteriorating margin. Same for
revenue: acceleration (second derivative) matters, not just the
year-over-year growth rate.

Depends on bloomberg_client.py for the historical series and on
normalization.py to go from raw_value to FactorScore.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from bloomberg_client import get_historical_data_with_periodicity_fallback
from config import SectorConfig
from schemas import BucketResult, FactorScore, UniverseSnapshot
from stage1_factors.normalization import cross_sectional_percentile, normalize_factor

# OPER_MARGIN: operating margin, a standard Bloomberg fundamental field
# (confirmed via research, not yet tested live by
# verify_bloomberg_fields.py). Preferred over GROSS_MARGIN for the MVP
# for being more robust when comparing operating quality across sectors.
# SALES_REV_TURN: same revenue field as archetype_detection.py.
_MARGIN_FIELD = "OPER_MARGIN"
_REVENUE_FIELD = "SALES_REV_TURN"


@dataclass(frozen=True)
class QualityGrowthInputs:
    """Periodic series needed for the bucket.

    margin_history: margin (gross or operating, to be decided at
        implementation time) for the last N periods.
    revenue_history: revenue for the last N periods, used to measure
        acceleration, not just growth level.
    periods_per_year: reporting cadence detected for this ticker (4 =
        quarterly, 2 = semi-annual, 1 = annual — not all markets report
        quarterly, see
        bloomberg_client.get_historical_data_with_periodicity_fallback).
        Needed so that compute_revenue_acceleration_score computes
        year-over-year growth correctly regardless of cadence.
    """
    ticker: str
    margin_history: pd.Series
    revenue_history: pd.Series
    periods_per_year: int


def fetch_quality_growth_inputs(
    ticker: str,
    as_of_date: date,
    lookback_quarters: int,
) -> QualityGrowthInputs:
    """Downloads from Bloomberg the periodic margin and revenue history
    needed to evaluate trajectory (not level).

    Uses bloomberg_client.get_historical_data_with_periodicity_fallback
    over OPER_MARGIN (operating margin) and SALES_REV_TURN (revenue):
    tries QUARTERLY -> SEMI_ANNUALLY -> YEARLY, since not all markets
    report quarterly (see note in
    archetype_detection.py::fetch_archetype_inputs).

    Returns
    -------
    QualityGrowthInputs with the two series aligned by period, each
    trimmed to the last lookback_quarters available periods, and the
    detected cadence (periods_per_year).
    """
    df, _periodicity, periods_per_year = get_historical_data_with_periodicity_fallback(
        tickers=[ticker],
        fields=[_MARGIN_FIELD, _REVENUE_FIELD],
        as_of_date=as_of_date,
        lookback_periods=lookback_quarters,
    )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    def _series_for(field: str) -> pd.Series:
        series = df.loc[df["field"] == field].set_index("date")["value"]
        return series.iloc[-lookback_quarters:]

    return QualityGrowthInputs(
        ticker=ticker,
        margin_history=_series_for(_MARGIN_FIELD),
        revenue_history=_series_for(_REVENUE_FIELD),
        periods_per_year=periods_per_year,
    )


def compute_margin_trajectory_score(margin_history: pd.Series) -> float:
    """Quantifies the margin trajectory (slope/trend of the series, not
    its average level or its last value).

    Slope of a ROBUST regression (Theil-Sen: median of the slopes across
    all pairs of points) of margin against time (period index 0..n-1)
    over the available window, so that a sustained improving trend
    scores higher than a high but static or declining level. Requires at
    least 2 non-null periods.

    FIXED (2026-07-20, see Methodology Memo §4.1 and §7#7): previously an
    OLS slope (np.polyfit) was used, which over ~12 points is not robust
    — a single anomalous period (an accounting reversal, an impairment
    charge) moves the slope disproportionately, and unlike a
    cross-sectional outlier, normalization across companies does NOT
    protect against this (it operates on the final result across
    companies, not on each company's time series). Theil-Sen is robust to
    that kind of single-point outlier within the series itself.

    Returns
    -------
    Raw value (raw_value) of the margin trajectory, before normalizing.
    NaN if there isn't enough history.
    """
    clean = margin_history.dropna()
    if len(clean) < 2:
        return float("nan")
    x = np.arange(len(clean))
    slope, _intercept, _low, _high = theilslopes(clean.to_numpy(), x)
    return float(slope)


def compute_revenue_acceleration_score(revenue_history: pd.Series, periods_per_year: int) -> float:
    """Quantifies revenue acceleration: the period-over-period change in
    the year-over-year growth RATE (second derivative), not the growth
    level itself.

    Computes year-over-year growth (revenue_history.pct_change(periods_per_year):
    periods_per_year periods = 1 year, regardless of this company's
    reporting cadence — 4 if quarterly, 2 if semi-annual, 1 if annual,
    see QualityGrowthInputs.periods_per_year) and then its
    period-over-period change (.diff()); raw_value is the mean of that
    series of changes over the available window. Requires at least
    periods_per_year + 2 periods (periods_per_year for the first YoY + 2
    to be able to difference that series once).

    Returns
    -------
    Raw value (raw_value) of revenue acceleration, before normalizing.
    NaN if there isn't enough history.
    """
    clean = revenue_history.dropna()
    if len(clean) < periods_per_year + 2:
        return float("nan")
    yoy_growth = clean.pct_change(periods_per_year)
    acceleration = yoy_growth.diff().dropna()
    if acceleration.empty:
        return float("nan")
    return float(acceleration.mean())


def compute_quality_growth_bucket(
    snapshot: UniverseSnapshot,
    sector_cfg: SectorConfig,
    lookback_quarters: int = 12,
) -> BucketResult:
    """Orchestrates the full bucket for all companies in the snapshot:
    fetch_quality_growth_inputs -> compute_margin_trajectory_score +
    compute_revenue_acceleration_score -> combines both sub-scores into
    the bucket's single raw_value -> normalization.normalize_factor.

    The two sub-scores are in incompatible units (margin slope vs.
    revenue growth-rate change), so they can't be averaged raw: each is
    first converted to a cross-sectional percentile rank separately
    (cross_sectional_percentile, robust to outliers in small universes —
    see normalization.py) and the bucket's final raw_value is the simple
    average of those two. That already-combined raw_value is what feeds
    into normalize_factor (which applies size neutralization + a final
    percentile pass).

    Returns
    -------
    BucketResult with one FactorScore per ticker (bucket_name="quality_growth").
    """
    tickers = [c.identifier.bbg_ticker for c in snapshot.companies]
    market_cap = pd.Series(
        {c.identifier.bbg_ticker: c.market_cap for c in snapshot.companies}
    )

    margin_trajectory = pd.Series(dtype=float)
    revenue_acceleration = pd.Series(dtype=float)
    for ticker in tickers:
        try:
            inputs = fetch_quality_growth_inputs(ticker, snapshot.as_of_date, lookback_quarters)
            margin_trajectory[ticker] = compute_margin_trajectory_score(inputs.margin_history)
            revenue_acceleration[ticker] = compute_revenue_acceleration_score(
                inputs.revenue_history, inputs.periods_per_year
            )
        except Exception as exc:
            # The company is not excluded from the ranking for this: only
            # this bucket is left without data for it (raw/cross_z/size_z
            # left as None below, via .get()) — other buckets can still contribute.
            print(f"[warning] {ticker}: no data for quality_growth, bucket left blank for this company ({exc})")

    combined_raw = (
        cross_sectional_percentile(margin_trajectory) + cross_sectional_percentile(revenue_acceleration)
    ) / 2.0

    cross_sectional_z, size_neutralized_z = normalize_factor(combined_raw, market_cap)

    scores = {
        ticker: FactorScore(
            ticker=ticker,
            as_of_date=snapshot.as_of_date,
            bucket_name="quality_growth",
            raw_value=combined_raw.get(ticker),
            cross_sectional_z=cross_sectional_z.get(ticker),
            size_neutralized_z=size_neutralized_z.get(ticker),
        )
        for ticker in tickers
    }
    return BucketResult(bucket_name="quality_growth", as_of_date=snapshot.as_of_date, scores=scores)
