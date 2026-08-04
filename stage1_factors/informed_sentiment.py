"""
================================================================================
 SECTOR RANKER · stage1_factors/informed_sentiment.py
================================================================================
Stage 1 "Informed sentiment" bucket: combines FOUR signals with very
different update frequencies:

    - Consensus EPS revision (BEST_EPS): DAILY frequency.
    - Target price revision (BEST_TARGET_3MO_CHG): DAILY frequency.
    - Net insider activity (NUM_INSIDER_SHARES_PURCH/SOLD): reporting
      frequency (quarterly-ish, forward-filled by Bloomberg).
    - % institutional ownership (EQY_INST_PCT_SH_OUT): WEEKLY frequency
      (confirmed available since March 2010, 2026-07-20).

DESIGN PROBLEM TO EXPLICITLY SOLVE (align_mixed_frequency_signals): a
naive forward-fill of the low-frequency data onto the daily grid would
make that data look like it "updates" every day when in reality it can
be weeks/months stale as of any given as_of_date. That silently
overweights a stale source relative to a fresh one if both are combined
with the same fixed weight. The strategy:
    1. do not interpolate values that don't exist: keep the last observed
       value (forward-fill) but ALWAYS alongside its actual age
       (data_age_days);
    2. apply a decay weighting (half-life
       InformedSentimentConfig.ownership_decay_halflife_days) over that
       age, so the sub-score loses weight as the data gets older;
    3. if data_age_days exceeds ownership_max_staleness_days, the
       sub-score is marked as unavailable instead of keeping it with
       indefinite residual weight.

The two DAILY signals (EPS and target price) don't have this problem —
they always enter with full weight when available. The two ownership
signals (insiders and institutional) do have it and go through the
decay; institutional, being weekly, rarely accumulates enough staleness
in practice for the decay to matter, but it's handled with the same
mechanism for consistency and simplicity (a single code path, not two).

This must be visible in the output (staleness metadata), not just in the
internal computation, so the analyst can judge how much to weight the
bucket when ownership data is stale.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from bloomberg_client import get_historical_data
from config import InformedSentimentConfig
from schemas import BucketResult, FactorScore, UniverseSnapshot
from stage1_factors.normalization import cross_sectional_percentile, normalize_factor

# NUM_INSIDER_SHARES_PURCH/SOLD confirmed 2026-07-10 as a BDH series
# (forward-filled between actual reports — see fetch_ownership_series).
_INSIDER_PURCH_FIELD = "NUM_INSIDER_SHARES_PURCH"
_INSIDER_SOLD_FIELD = "NUM_INSIDER_SHARES_SOLD"

# BEST_EPS confirmed in FLDS (analyst consensus family "BEST_"). The
# revision is measured as an absolute DIFFERENCE (not % change) of the
# consensus _REVISION_WINDOW_DAYS apart: for companies with a negative
# estimated EPS (typical in the pre-revenue archetype), a % change can
# misleadingly flip sign when crossing zero; the absolute difference
# doesn't have that problem, and the bucket already normalizes
# cross-sectionally before combining, so the absolute scale isn't an
# issue here.
_ANALYST_EPS_FIELD = "BEST_EPS"
_REVISION_WINDOW_DAYS = 21  # ~1 month of sessions, standard "revision factor" window

# BEST_TARGET_3MO_CHG (BE967, confirmed in FLDS 2026-07-20): change in
# consensus target price over the last 3 months — this already comes
# PRE-COMPUTED by Bloomberg as a revision, no need to difference it here
# (unlike BEST_EPS, which is a level). Requires the
# BEST_DATA_SOURCE_OVERRIDE="BST" override to pin the consensus source to
# 12 months (see the BE090/BE963/BE967 FLDS screen); without the
# override, Bloomberg may return the account's default source, which is
# less consistent across tickers.
_ANALYST_TARGET_PRICE_CHG_FIELD = "BEST_TARGET_3MO_CHG"
_BEST_SOURCE_OVERRIDE = {"BEST_DATA_SOURCE_OVERRIDE": "BST"}

# EQY_INST_PCT_SH_OUT (DS211, confirmed in FLDS 2026-07-20): % of shares
# outstanding held by institutions, WEEKLY series with real history since
# March 2010 — unlike TOP_20_HOLDERS_PUBLIC_FILINGS (bulk, point-in-time
# snapshot only, confirmed NOT available via BDH, 0 rows), this is a
# scalar field with genuine BDH history. It's the "institutional leg"
# the original design called for and that was previously missing (see
# Methodology Memo §4.4).
_INSTITUTIONAL_OWNERSHIP_FIELD = "EQY_INST_PCT_SH_OUT"
_INSTITUTIONAL_REVISION_WINDOW_WEEKS = 13  # ~1 quarter, traditional 13F cadence


@dataclass(frozen=True)
class AlignedSentimentInputs:
    """Result of aligning the mixed-frequency signals for a company as of
    as_of_date.

    eps_revision_value / target_price_revision_value: DAILY analyst
        sub-scores as of as_of_date, with no alignment issue.
    insider_value: latest net insider activity value available on or
        before as_of_date (may be None if no data or if it exceeded
        ownership_max_staleness_days).
    insider_data_age_days / insider_decay_weight: actual age of the
        insider data and the decay weight derived from it.
    institutional_value / institutional_data_age_days /
        institutional_decay_weight: same as insider_*, for the %
        institutional ownership (EQY_INST_PCT_SH_OUT).
    """
    ticker: str
    as_of_date: date
    eps_revision_value: float | None
    target_price_revision_value: float | None
    insider_value: float | None
    insider_data_age_days: int | None
    insider_decay_weight: float
    institutional_value: float | None
    institutional_data_age_days: int | None
    institutional_decay_weight: float


def fetch_analyst_revision_series(
    ticker: str,
    start_date: date,
    end_date: date,
) -> pd.Series:
    """DAILY consensus EPS revision series (BEST_EPS).

    The "revision value" for each date is the difference between the
    consensus and _REVISION_WINDOW_DAYS sessions earlier (not the EPS
    level itself, nor a % change — see the note next to
    _REVISION_WINDOW_DAYS on why an absolute rather than relative
    difference is used).

    Returns
    -------
    Series indexed by date (daily/trading frequency), with NaN at the
    first _REVISION_WINDOW_DAYS points (no full window to compute the
    difference) already dropped.
    """
    raw = get_historical_data(
        tickers=[ticker], fields=[_ANALYST_EPS_FIELD], start_date=start_date, end_date=end_date
    )
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values("date")
    eps_consensus = raw.set_index("date")["value"]
    revision = eps_consensus.diff(periods=_REVISION_WINDOW_DAYS)
    return revision.dropna()


def fetch_target_price_revision_series(
    ticker: str,
    start_date: date,
    end_date: date,
) -> pd.Series:
    """DAILY consensus target price revision series
    (BEST_TARGET_3MO_CHG, confirmed in FLDS 2026-07-20) — this is ALREADY
    a revision pre-computed by Bloomberg (3-month change), not a level:
    unlike fetch_analyst_revision_series, there's no need to difference
    anything here, just take the value as-is on each date.

    Returns
    -------
    Series indexed by date (daily/trading frequency).
    """
    raw = get_historical_data(
        tickers=[ticker],
        fields=[_ANALYST_TARGET_PRICE_CHG_FIELD],
        start_date=start_date,
        end_date=end_date,
        overrides=_BEST_SOURCE_OVERRIDE,
    )
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values("date")
    return raw.set_index("date")["value"].dropna()


def fetch_ownership_series(
    ticker: str,
    start_date: date,
    end_date: date,
) -> pd.Series:
    """Net insider activity series (NUM_INSIDER_SHARES_PURCH/SOLD).

    Confirmed 2026-07-10 against AAPL US Equity: both fields return a
    series via BDH, but Bloomberg repeats the same value across the
    requested grid between actual reports (forward-fill) instead of
    returning just one row per report. Here both fields are combined into
    a single "net insider activity" signal (NUM_INSIDER_SHARES_SOLD
    already arrives with a negative sign — see
    bloomberg_client.FIELD_MNEMONICS — so summing both gives purchases
    minus sales) and the repeated stretches are deduplicated to keep only
    the actual report dates: otherwise align_mixed_frequency_signals
    would underestimate the data's age (it would see a row "as of today"
    even though it's the same report from weeks ago).

    Returns
    -------
    Series indexed by actual report date (irregular frequency).
    """
    df = get_historical_data(
        tickers=[ticker],
        fields=[_INSIDER_PURCH_FIELD, _INSIDER_SOLD_FIELD],
        start_date=start_date,
        end_date=end_date,
    )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    purchases = df.loc[df["field"] == _INSIDER_PURCH_FIELD].set_index("date")["value"]
    sold = df.loc[df["field"] == _INSIDER_SOLD_FIELD].set_index("date")["value"]
    net_activity = purchases.add(sold, fill_value=0.0)
    if net_activity.empty:
        return net_activity

    # Deduplicate Bloomberg's forward-fill: keep only the first row of
    # each constant-value stretch (actual report date).
    is_new_report = net_activity.ne(net_activity.shift(1))
    is_new_report.iloc[0] = True
    return net_activity[is_new_report]


def fetch_institutional_ownership_series(
    ticker: str,
    start_date: date,
    end_date: date,
) -> pd.Series:
    """WEEKLY % institutional ownership series (EQY_INST_PCT_SH_OUT,
    confirmed in FLDS 2026-07-20: real history available weekly since
    March 2010, accessible every Sunday). Unlike
    TOP_20_HOLDERS_PUBLIC_FILINGS (bulk, point-in-time snapshot only,
    confirmed NOT available via BDH — 0 rows), this is a scalar field
    with genuine BDH history, with no artificial forward-fill to
    deduplicate.

    The "revision value" is the change in % institutional ownership
    _INSTITUTIONAL_REVISION_WINDOW_WEEKS weeks apart (~1 quarter,
    traditional 13F reporting cadence) — what matters is the trend
    (institutional money flowing in or out), not the ownership level
    itself, same spirit as the rest of this bucket's sub-scores.

    Returns
    -------
    Series indexed by date (weekly), with NaN at the first
    _INSTITUTIONAL_REVISION_WINDOW_WEEKS rows (no full window to compute
    the difference) already dropped.
    """
    raw = get_historical_data(
        tickers=[ticker],
        fields=[_INSTITUTIONAL_OWNERSHIP_FIELD],
        start_date=start_date,
        end_date=end_date,
    )
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values("date")
    pct_ownership = raw.set_index("date")["value"]
    revision = pct_ownership.diff(periods=_INSTITUTIONAL_REVISION_WINDOW_WEEKS)
    return revision.dropna()


def _align_stale_series(
    series: pd.Series,
    as_of_ts: pd.Timestamp,
    cfg: InformedSentimentConfig,
) -> tuple[float | None, int | None, float]:
    """Aligns a low-frequency series (insiders or institutional
    ownership) to as_of_date: takes the last value available on or before
    as_of_ts, computes its actual age, and derives an exponential decay
    weight (half-life cfg.ownership_decay_halflife_days). If the age
    exceeds cfg.ownership_max_staleness_days, returns (None, None, 0.0)
    instead of a value with indefinite residual weight.

    Factored out as a helper because both insiders and institutional
    ownership need exactly this same logic (see fetch_ownership_series
    and fetch_institutional_ownership_series).

    Returns
    -------
    Tuple (value, age_in_days, decay_weight).
    """
    available = series.loc[series.index <= as_of_ts] if not series.empty else series
    if available.empty:
        return None, None, 0.0

    last_date = available.index[-1]
    age_days = (as_of_ts - last_date).days
    if age_days > cfg.ownership_max_staleness_days:
        return None, None, 0.0

    decay_weight = 0.5 ** (age_days / cfg.ownership_decay_halflife_days)
    return float(available.iloc[-1]), age_days, decay_weight


def align_mixed_frequency_signals(
    ticker: str,
    analyst_daily: pd.Series,
    target_price_daily: pd.Series,
    ownership_quarterly: pd.Series,
    institutional_weekly: pd.Series,
    as_of_date: date,
    cfg: InformedSentimentConfig,
) -> AlignedSentimentInputs:
    """Resolves the frequency misalignment described in the module
    docstring for the four signals: the two daily ones (analyst_daily,
    target_price_daily) simply take the last value on or before
    as_of_date, with no staleness issue; the two low-frequency ones
    (ownership_quarterly, institutional_weekly) go through
    _align_stale_series (age + decay + hard cutoff).

    Returns
    -------
    AlignedSentimentInputs ready to be combined into the bucket's single
    raw_value.
    """
    as_of_ts = pd.Timestamp(as_of_date)

    def _latest_daily(series: pd.Series) -> float | None:
        if series.empty:
            return None
        available = series.loc[series.index <= as_of_ts]
        return float(available.iloc[-1]) if not available.empty else None

    eps_revision_value = _latest_daily(analyst_daily)
    target_price_revision_value = _latest_daily(target_price_daily)

    insider_value, insider_age, insider_decay = _align_stale_series(ownership_quarterly, as_of_ts, cfg)
    institutional_value, institutional_age, institutional_decay = _align_stale_series(
        institutional_weekly, as_of_ts, cfg
    )

    return AlignedSentimentInputs(
        ticker=ticker,
        as_of_date=as_of_date,
        eps_revision_value=eps_revision_value,
        target_price_revision_value=target_price_revision_value,
        insider_value=insider_value,
        insider_data_age_days=insider_age,
        insider_decay_weight=insider_decay,
        institutional_value=institutional_value,
        institutional_data_age_days=institutional_age,
        institutional_decay_weight=institutional_decay,
    )


def compute_informed_sentiment_bucket(
    snapshot: UniverseSnapshot,
    cfg: InformedSentimentConfig,
) -> BucketResult:
    """Orchestrates the full bucket: fetch_analyst_revision_series +
    fetch_target_price_revision_series + fetch_ownership_series +
    fetch_institutional_ownership_series -> align_mixed_frequency_signals
    -> combines the four signals into a single raw_value ->
    normalization.normalize_factor.

    The four signals are in mutually incompatible units, so each one is
    first converted to a cross-sectional percentile rank separately
    (cross_sectional_percentile) and then combined via a weighted average
    computed ONLY over the signals available for each company (same
    principle as combination/risk_parity.py::combine_buckets: do not
    impute 0 for missing data, renormalize over what's available):

        weight(eps_revision) = 1.0            (daily, no staleness)
        weight(target_price_revision) = 1.0   (daily, no staleness)
        weight(insider) = insider_decay_weight
        weight(institutional) = institutional_decay_weight

    If ALL available signals have a decay weight of ~0 (edge case:
    ownership data right at the edge of ownership_max_staleness_days),
    it falls back to equal weights among the available signals instead
    of an undefined combined_raw.

    Returns
    -------
    BucketResult with one FactorScore per ticker
    (bucket_name="informed_sentiment"). The age of the ownership data
    (insider_data_age_days / institutional_data_age_days) must remain
    available for the output layer, even though it is not part of the
    normalized FactorScore itself.
    """
    tickers = [c.identifier.bbg_ticker for c in snapshot.companies]
    market_cap = pd.Series(
        {c.identifier.bbg_ticker: c.market_cap for c in snapshot.companies}
    )
    lookback_start = snapshot.as_of_date - timedelta(days=400)

    eps_raw = pd.Series(dtype=float)
    target_price_raw = pd.Series(dtype=float)
    insider_raw = pd.Series(dtype=float)
    institutional_raw = pd.Series(dtype=float)
    insider_decay: dict[str, float] = {}
    institutional_decay: dict[str, float] = {}

    for ticker in tickers:
        try:
            analyst_daily = fetch_analyst_revision_series(ticker, lookback_start, snapshot.as_of_date)
            target_price_daily = fetch_target_price_revision_series(
                ticker, lookback_start, snapshot.as_of_date
            )
            ownership_quarterly = fetch_ownership_series(ticker, lookback_start, snapshot.as_of_date)
            institutional_weekly = fetch_institutional_ownership_series(
                ticker, lookback_start, snapshot.as_of_date
            )
            aligned = align_mixed_frequency_signals(
                ticker,
                analyst_daily,
                target_price_daily,
                ownership_quarterly,
                institutional_weekly,
                snapshot.as_of_date,
                cfg,
            )
            eps_raw[ticker] = aligned.eps_revision_value if aligned.eps_revision_value is not None else float("nan")
            target_price_raw[ticker] = (
                aligned.target_price_revision_value
                if aligned.target_price_revision_value is not None
                else float("nan")
            )
            insider_raw[ticker] = aligned.insider_value if aligned.insider_value is not None else float("nan")
            institutional_raw[ticker] = (
                aligned.institutional_value if aligned.institutional_value is not None else float("nan")
            )
            insider_decay[ticker] = aligned.insider_decay_weight
            institutional_decay[ticker] = aligned.institutional_decay_weight
        except Exception as exc:
            # The company is not excluded from the ranking for this: only
            # this bucket is left blank for it — other buckets can still contribute.
            print(f"[warning] {ticker}: no data for informed_sentiment, bucket left blank for this company ({exc})")

    eps_z = cross_sectional_percentile(eps_raw)
    target_price_z = cross_sectional_percentile(target_price_raw)
    insider_z = cross_sectional_percentile(insider_raw)
    institutional_z = cross_sectional_percentile(institutional_raw)

    def _blend(ticker: str) -> float:
        terms: list[tuple[float, float]] = []
        for value, weight in (
            (eps_z.get(ticker), 1.0),
            (target_price_z.get(ticker), 1.0),
            (insider_z.get(ticker), insider_decay.get(ticker, 0.0)),
            (institutional_z.get(ticker), institutional_decay.get(ticker, 0.0)),
        ):
            if pd.notna(value):
                terms.append((weight, value))

        if not terms:
            return float("nan")
        total_weight = sum(weight for weight, _ in terms)
        if total_weight <= 0:
            return sum(value for _, value in terms) / len(terms)
        return sum(weight * value for weight, value in terms) / total_weight

    combined_raw = pd.Series({ticker: _blend(ticker) for ticker in tickers})
    cross_sectional_z, size_neutralized_z = normalize_factor(combined_raw, market_cap)

    scores = {
        ticker: FactorScore(
            ticker=ticker,
            as_of_date=snapshot.as_of_date,
            bucket_name="informed_sentiment",
            raw_value=combined_raw.get(ticker),
            cross_sectional_z=cross_sectional_z.get(ticker),
            size_neutralized_z=size_neutralized_z.get(ticker),
        )
        for ticker in tickers
    }
    return BucketResult(bucket_name="informed_sentiment", as_of_date=snapshot.as_of_date, scores=scores)
