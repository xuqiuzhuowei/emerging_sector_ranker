"""
================================================================================
 SECTOR RANKER · momentum/price_momentum.py
================================================================================
MOMENTUM bucket: confirmation, not ranking. Uses volatility-adjusted
momentum (return / realized volatility, not raw return) and enters the
final combination with a reduced weight relative to the four Stage 1
buckets (see config.MomentumConfig.bucket_weight_cap and
combination/risk_parity.py, which must respect that cap).

This bucket is also the price input for the divergence score (see
divergence/divergence_flag.py) — it is computed once here and reused in
both places to avoid duplicating the price download.
================================================================================
"""
from __future__ import annotations
from datetime import date, timedelta

import pandas as pd

from bloomberg_client import get_historical_data
from config import MomentumConfig
from schemas import BucketResult, FactorScore, UniverseSnapshot
from stage1_factors.normalization import normalize_factor

# TOT_RETURN_INDEX_GROSS_DVDS confirmed in the Terminal (2026-07-20): total
# return index with gross dividends reinvested, the same field already
# used by the ETF selector (Pipeline/data_loader.py). Replaces PX_LAST
# (used previously as an approximation): with PX_LAST, a company with a
# high dividend yield would see its momentum systematically understated
# relative to one that pays no dividends — a bias unrelated to the price
# trend this bucket is meant to measure.
_PRICE_FIELD = "TOT_RETURN_INDEX_GROSS_DVDS"


def fetch_price_history(
    ticker: str,
    as_of_date: date,
    lookback_days: int,
) -> pd.Series:
    """Total-return price series (TOT_RETURN_INDEX_GROSS_DVDS, to avoid
    distorting momentum with dividends) via
    bloomberg_client.get_historical_data, with lookback_days sessions
    prior to as_of_date.

    Returns
    -------
    Price series indexed by date (ascending DatetimeIndex).
    """
    # lookback_days are SESSIONS, not calendar days: ~252 sessions/year ≈
    # 365 calendar days; +15 days of margin for holidays/non-trading days.
    calendar_days = int(lookback_days * 365 / 252) + 15
    start_date = as_of_date - timedelta(days=calendar_days)
    df = get_historical_data(
        tickers=[ticker], fields=[_PRICE_FIELD], start_date=start_date, end_date=as_of_date
    )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    return df.set_index("date")["value"]


def compute_volatility_adjusted_momentum(
    prices: pd.Series,
    momentum_window_days: int,
    vol_window_days: int,
) -> float:
    """Computes volatility-adjusted momentum: the cumulative return over
    momentum_window_days divided by the realized volatility over
    vol_window_days (analogous to a short-term Sharpe ratio), instead of
    using the raw return.

    Returns
    -------
    Raw value (raw_value) of the momentum bucket for that company.
    """
    if len(prices) < momentum_window_days + 1:
        return float("nan")
    cumulative_return = float(prices.iloc[-1] / prices.iloc[-momentum_window_days - 1] - 1.0)

    daily_returns = prices.pct_change().dropna()
    if len(daily_returns) < vol_window_days:
        return float("nan")
    realized_vol = float(daily_returns.iloc[-vol_window_days:].std())
    if realized_vol == 0 or pd.isna(realized_vol):
        return float("nan")

    return cumulative_return / realized_vol


def compute_momentum_bucket(
    snapshot: UniverseSnapshot,
    as_of_date: date,
    cfg: MomentumConfig,
) -> BucketResult:
    """Orchestrates the full bucket: fetch_price_history ->
    compute_volatility_adjusted_momentum -> normalization.normalize_factor.

    The resulting BucketResult is used in two distinct places downstream:
    (a) as one more bucket in combination/risk_parity.py, with its weight
    capped by cfg.bucket_weight_cap; (b) as the input for z(momentum) in
    divergence/divergence_flag.py. It should not be recomputed separately
    in each place.

    Returns
    -------
    BucketResult with one FactorScore per ticker (bucket_name="momentum").
    """
    tickers = [c.identifier.bbg_ticker for c in snapshot.companies]
    market_cap = pd.Series(
        {c.identifier.bbg_ticker: c.market_cap for c in snapshot.companies}
    )

    lookback_days = max(cfg.momentum_window_days, cfg.vol_window_days) + 10
    raw_value = pd.Series(dtype=float)
    for ticker in tickers:
        try:
            prices = fetch_price_history(ticker, as_of_date, lookback_days)
            raw_value[ticker] = compute_volatility_adjusted_momentum(
                prices, cfg.momentum_window_days, cfg.vol_window_days
            )
        except Exception as exc:
            # The company is not excluded from the ranking because of this:
            # only this bucket is left without data for it — other buckets
            # can still contribute.
            print(f"[warning] {ticker}: no data for momentum, bucket left blank for this company ({exc})")

    cross_sectional_z, size_neutralized_z = normalize_factor(raw_value, market_cap)

    scores = {
        ticker: FactorScore(
            ticker=ticker,
            as_of_date=snapshot.as_of_date,
            bucket_name="momentum",
            raw_value=raw_value.get(ticker),
            cross_sectional_z=cross_sectional_z.get(ticker),
            size_neutralized_z=size_neutralized_z.get(ticker),
        )
        for ticker in tickers
    }
    return BucketResult(bucket_name="momentum", as_of_date=snapshot.as_of_date, scores=scores)
