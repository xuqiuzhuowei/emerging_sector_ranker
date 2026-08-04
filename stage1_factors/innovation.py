"""
================================================================================
 SECTOR RANKER · stage1_factors/innovation.py
================================================================================
Stage 1 "Innovation" bucket: R&D intensity (trend, not just level) and
patent activity when the sector makes it relevant and the data is
available in Bloomberg. In sectors where patent data doesn't apply or
isn't reliable, the patent sub-score is skipped (None) and the bucket
relies solely on R&D — normalization.py must tolerate raw_value=None in
that case.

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

# Confirmed 2026-07-10 against AAPL US Equity.
_RD_FIELD = "IS_RD_EXPEND"
_REVENUE_FIELD = "SALES_REV_TURN"

# BS_PATENTS_TRADEMARKS_COPY_RGHTS (BM803, confirmed in FLDS 2026-07-20):
# balance-sheet value of intellectual property (patents + trademarks +
# copyrights combined), in millions — NOT a patent count, it's an
# accounting valuation. Still, it's the best proxy Bloomberg exposes as a
# fundamental field: there is no "patent count" field as such. Not all
# companies report this balance-sheet line (Bloomberg returns N.A. for
# many) — when unavailable, patent_count_history is left as None, treated
# exactly the same as "sector with no applicable patent data" (see
# compute_patent_activity_score).
_PATENT_IP_VALUE_FIELD = "BS_PATENTS_TRADEMARKS_COPY_RGHTS"


@dataclass(frozen=True)
class InnovationInputs:
    """Series needed for the innovation bucket.

    rd_expense_history / revenue_history: used to build the R&D/revenue
        ratio and its trend over time.
    patent_count_history: optional series (None if the sector/company has
        no useful patent data in Bloomberg).
    """
    ticker: str
    rd_expense_history: pd.Series
    revenue_history: pd.Series
    patent_count_history: pd.Series | None


def fetch_innovation_inputs(
    ticker: str,
    as_of_date: date,
    sector_cfg: SectorConfig,
    lookback_quarters: int,
) -> InnovationInputs:
    """Downloads R&D expense, revenue, and (if applicable to the sector)
    patent count from Bloomberg.

    Uses bloomberg_client.get_historical_data_with_periodicity_fallback
    for R&D/revenue (IS_RD_EXPEND / SALES_REV_TURN, both confirmed
    2026-07-10): tries QUARTERLY -> SEMI_ANNUALLY -> YEARLY, since not
    all markets report quarterly (see note in
    archetype_detection.py::fetch_archetype_inputs). The R&D/revenue
    trend (compute_rd_intensity_trend_score) is a simple slope over the
    available periods, agnostic to whether they are quarters, half-years,
    or years — unlike quality_growth.py, there's no need to propagate the
    detected cadence here.

    Patents: BS_PATENTS_TRADEMARKS_COPY_RGHTS (confirmed in FLDS
    2026-07-20 — see note next to _PATENT_IP_VALUE_FIELD: it's a
    balance-sheet value, not a patent count, but the best proxy
    available). Not all companies report this line; when Bloomberg
    returns no data (N.A.), patent_count_history is left as None (the
    module's design already tolerates this:
    compute_patent_activity_score and compute_innovation_bucket treat
    None as "no patent data for this company/sector", not as an error) —
    no artificial value is forced.

    Returns
    -------
    InnovationInputs with the aligned series.
    """
    df, _periodicity, _periods_per_year = get_historical_data_with_periodicity_fallback(
        tickers=[ticker],
        fields=[_RD_FIELD, _REVENUE_FIELD],
        as_of_date=as_of_date,
        lookback_periods=lookback_quarters,
    )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    def _series_for(field: str) -> pd.Series:
        series = df.loc[df["field"] == field].set_index("date")["value"]
        return series.iloc[-lookback_quarters:]

    return InnovationInputs(
        ticker=ticker,
        rd_expense_history=_series_for(_RD_FIELD),
        revenue_history=_series_for(_REVENUE_FIELD),
        patent_count_history=_fetch_patent_proxy(ticker, as_of_date, lookback_quarters),
    )


def _fetch_patent_proxy(
    ticker: str,
    as_of_date: date,
    lookback_quarters: int,
) -> pd.Series | None:
    """Historical series of BS_PATENTS_TRADEMARKS_COPY_RGHTS for ticker,
    or None if Bloomberg doesn't have it available for this company
    (normal case: many companies don't report this line — it's not an
    error, it's "no patent/IP data for this company").

    Returns
    -------
    Series indexed by period, or None.
    """
    try:
        df, _periodicity, _periods_per_year = get_historical_data_with_periodicity_fallback(
            tickers=[ticker],
            fields=[_PATENT_IP_VALUE_FIELD],
            as_of_date=as_of_date,
            lookback_periods=lookback_quarters,
        )
    except RuntimeError:
        return None
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    series = df.set_index("date")["value"].iloc[-lookback_quarters:]
    return series if not series.empty else None


def compute_rd_intensity_trend_score(
    rd_expense_history: pd.Series,
    revenue_history: pd.Series,
) -> float:
    """Quantifies the TREND of the R&D/revenue ratio over time (not its
    absolute level), analogous in spirit to
    quality_growth.compute_margin_trajectory_score.

    Builds the quarterly R&D/revenue ratio (revenue <= 0 is treated as
    NaN, undefined ratio) and returns the ROBUST slope (Theil-Sen, see
    quality_growth.compute_margin_trajectory_score for the rationale — a
    single anomalous quarter should not dominate the slope) of that ratio
    against time. Requires at least 2 valid quarters.

    Returns
    -------
    Raw value (raw_value) of the R&D intensity trend. NaN if there isn't
    enough history.
    """
    ratio = (rd_expense_history / revenue_history.where(revenue_history > 0)).dropna()
    if len(ratio) < 2:
        return float("nan")
    x = np.arange(len(ratio))
    slope, _intercept, _low, _high = theilslopes(ratio.to_numpy(), x)
    return float(slope)


def compute_patent_activity_score(patent_count_history: pd.Series | None) -> float | None:
    """Quantifies recent patent activity (trend of the
    application/grant count, same slope logic as the rest of the
    trajectory sub-scores) when the data exists.

    Returns
    -------
    Raw value (raw_value) of patent activity, or None if
    patent_count_history is None (sector with no applicable patent data)
    or if there aren't at least 2 valid quarters.
    """
    if patent_count_history is None:
        return None
    clean = patent_count_history.dropna()
    if len(clean) < 2:
        return None
    x = np.arange(len(clean))
    slope, _intercept, _low, _high = theilslopes(clean.to_numpy(), x)
    return float(slope)


def compute_innovation_bucket(
    snapshot: UniverseSnapshot,
    sector_cfg: SectorConfig,
    lookback_quarters: int = 12,
) -> BucketResult:
    """Orchestrates the full bucket: fetch_innovation_inputs ->
    compute_rd_intensity_trend_score (+ compute_patent_activity_score if
    applicable) -> combines into the bucket's single raw_value ->
    normalization.normalize_factor.

    As with quality_growth, both sub-scores are first converted to a
    cross-sectional percentile rank separately (cross_sectional_percentile;
    incompatible units: R&D/revenue ratio slope vs. balance-sheet IP
    value slope) before combining them. If NO company in the universe has
    patent data, the bucket relies solely on the R&D component for all of
    them. If patent data exists for the sector but is missing for a
    specific company (patent_activity_z = NaN), that company's raw_value
    uses only its R&D z-score, without penalizing it for the missing
    data — the rest of the companies do combine both.

    Returns
    -------
    BucketResult with one FactorScore per ticker (bucket_name="innovation").
    """
    tickers = [c.identifier.bbg_ticker for c in snapshot.companies]
    market_cap = pd.Series(
        {c.identifier.bbg_ticker: c.market_cap for c in snapshot.companies}
    )

    rd_trend = pd.Series(dtype=float)
    patent_activity = pd.Series(dtype=float)
    for ticker in tickers:
        try:
            inputs = fetch_innovation_inputs(ticker, snapshot.as_of_date, sector_cfg, lookback_quarters)
            rd_trend[ticker] = compute_rd_intensity_trend_score(inputs.rd_expense_history, inputs.revenue_history)
            patent_activity[ticker] = compute_patent_activity_score(inputs.patent_count_history)
        except Exception as exc:
            # The company is not excluded from the ranking for this: only
            # this bucket is left blank for it — other buckets can still contribute.
            print(f"[warning] {ticker}: no data for innovation, bucket left blank for this company ({exc})")

    rd_z = cross_sectional_percentile(rd_trend)
    if patent_activity.notna().any():
        patent_z = cross_sectional_percentile(patent_activity)
        combined_raw = rd_z.combine(patent_z, lambda r, p: r if pd.isna(p) else (r + p) / 2.0)
    else:
        combined_raw = rd_z

    cross_sectional_z, size_neutralized_z = normalize_factor(combined_raw, market_cap)

    scores = {
        ticker: FactorScore(
            ticker=ticker,
            as_of_date=snapshot.as_of_date,
            bucket_name="innovation",
            raw_value=combined_raw.get(ticker),
            cross_sectional_z=cross_sectional_z.get(ticker),
            size_neutralized_z=size_neutralized_z.get(ticker),
        )
        for ticker in tickers
    }
    return BucketResult(bucket_name="innovation", as_of_date=snapshot.as_of_date, scores=scores)
