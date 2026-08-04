"""
================================================================================
 SECTOR RANKER · stage0_survival/cash_runway_gate.py
================================================================================
Survival gate for companies with the PRE_REVENUE_PIPELINE archetype
(see archetype/archetype_detection.py). Unlike the Merton/KMV branch
(distance_to_default.py, deliberately permissive), this gate CAN
exclude a company from the ranking:

    exclude  <=>  cash_runway_months < cfg.min_runway_months
                  AND NOT has_recent_financing_announcement(...)

The reason for treating this archetype differently: for a company without
significant revenue, Merton/KMV distance-to-default is not very informative
(the asset value observed via equity may not properly reflect the actual
risk of running out of cash); cash runway is the direct and dominant
signal of whether the company can keep operating. Recent financing is
checked separately because the reported balance sheet may not yet reflect
an already-announced round/capital raise.

Depends on bloomberg_client.py for the raw balance-sheet and corporate
announcement data.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from bloomberg_client import get_historical_data_with_periodicity_fallback, get_reference_data
from config import CashRunwayConfig
from schemas import SurvivalScore

# Mnemonics confirmed 2026-07-10 against AAPL US Equity (see
# verify_bloomberg_fields.py / bloomberg_client.FIELD_MNEMONICS). Both in
# millions of the sector's currency, same scaling as the rest of the
# balance/income statement fields used in this module.
_CASH_FIELD = "BS_CASH_NEAR_CASH_ITEM"
_OCF_FIELD = "CF_CASH_FROM_OPER"


@dataclass(frozen=True)
class CashRunwayInputs:
    """Raw inputs for the cash runway gate.

    cash_and_equivalents: cash and short-term investments from the most
        recent balance sheet available as of as_of_date.
    quarterly_burn_rate_history: historical cash consumption by period
        (e.g. operating cash flow variation), used to estimate the
        representative burn rate. Despite the name (kept for backward
        compatibility), the actual period depends on periods_per_year: not
        all markets report quarterly.
    periods_per_year: reporting cadence detected for this ticker (4 =
        quarterly, 2 = semi-annual, 1 = annual — see
        bloomberg_client.get_historical_data_with_periodicity_fallback).
        Needed so that compute_cash_runway_months correctly converts the
        per-period burn to a MONTHLY burn.
    """
    ticker: str
    cash_and_equivalents: float
    quarterly_burn_rate_history: pd.Series
    periods_per_year: int


def fetch_cash_runway_inputs(ticker: str, as_of_date: date) -> CashRunwayInputs:
    """Fetches from Bloomberg the available cash and periodic burn-rate
    history needed to estimate runway.

    Uses bloomberg_client.get_reference_data for the most recent
    balance-sheet cash (BS_CASH_NEAR_CASH_ITEM) and
    bloomberg_client.get_historical_data_with_periodicity_fallback (tries
    QUARTERLY -> SEMI_ANNUALLY -> YEARLY, see note in
    archetype_detection.py::fetch_archetype_inputs) for the operating cash
    flow history (CF_CASH_FROM_OPER) — both mnemonics confirmed
    2026-07-10.

    quarterly_burn_rate_history carries Bloomberg's NATIVE sign for
    operating cash flow (negative = the company burns cash that period,
    positive = generates cash) — the sign is not flipped here; the
    conversion to "positive burn" happens in compute_cash_runway_months.

    Returns
    -------
    CashRunwayInputs ready for compute_cash_runway_months.
    """
    reference = get_reference_data([ticker], [_CASH_FIELD])
    cash_and_equivalents = float(reference.loc[ticker, _CASH_FIELD])

    # 4 periods of OCF history is enough for a representative burn-rate
    # average without diluting it with data that is too old.
    lookback_periods = 4
    ocf, _periodicity, periods_per_year = get_historical_data_with_periodicity_fallback(
        tickers=[ticker],
        fields=[_OCF_FIELD],
        as_of_date=as_of_date,
        lookback_periods=lookback_periods,
    )
    ocf = ocf.copy()
    ocf["date"] = pd.to_datetime(ocf["date"])
    ocf = ocf.sort_values("date")
    quarterly_burn_rate_history = ocf.set_index("date")["value"].iloc[-lookback_periods:]

    return CashRunwayInputs(
        ticker=ticker,
        cash_and_equivalents=cash_and_equivalents,
        quarterly_burn_rate_history=quarterly_burn_rate_history,
        periods_per_year=periods_per_year,
    )


def compute_cash_runway_months(inputs: CashRunwayInputs) -> float:
    """Estimates the months of cash remaining: cash_and_equivalents divided
    by the representative monthly burn rate (derived from
    quarterly_burn_rate_history, e.g. the average of the most recent
    periods).

    quarterly_burn_rate_history is expected in the native sign of operating
    cash flow (negative = burning cash); it is flipped here to get a
    positive "burn". The per-period burn is converted to a MONTHLY burn
    using inputs.periods_per_year (12/periods_per_year months per period:
    3 if quarterly, 6 if semi-annual, 12 if annual) — previously a fixed
    quarterly assumption (÷3) was used, which produced an incorrect
    runway for markets that don't report quarterly. If the recent average
    is net cash generation (burn <= 0), runway is not bounded by this
    metric and +inf is returned instead of a meaningless negative number.

    Returns
    -------
    Estimated months of runway (+inf if the company is not burning cash
    according to recent history; NaN if no history is available).
    """
    periodic_ocf = inputs.quarterly_burn_rate_history.dropna()
    if periodic_ocf.empty:
        return float("nan")

    periodic_burn = -periodic_ocf.mean()
    if periodic_burn <= 0:
        return float("inf")

    months_per_period = 12.0 / inputs.periods_per_year
    monthly_burn = periodic_burn / months_per_period
    return inputs.cash_and_equivalents / monthly_burn


def has_recent_financing_announcement(
    ticker: str,
    as_of_date: date,
    lookback_days: int,
    materiality_pct: float,
) -> bool:
    """Checks whether the company has announced recent financing (capital
    increase, private placement, funding round, etc.) within the last
    lookback_days relative to as_of_date.

    BALANCE-SHEET PROXY, not an event/announcement: there is no confirmed
    structured Bloomberg field for "announced financing" (investigated in
    FLDS with no result — it's more of a news event than a fundamental
    data point). Explicit design decision: instead of blocking this
    function, financing is inferred from BS_CASH_NEAR_CASH_ITEM and
    CF_CASH_FROM_OPER, both already confirmed. For each quarter within the
    lookback_days window:

        surplus_t = (cash_t - cash_(t-1)) - ocf_t

    If that surplus exceeds materiality_pct of the prior quarter's cash,
    it is interpreted as an inflow of external capital (debt or equity)
    that operating cash flow alone does not explain, and marked True.

    Known limitations of the proxy (documented for the analyst, not
    resolved here): it can produce a false positive from a one-off asset
    divestiture (which would also generate a surplus not explained by
    OCF), and a false negative if the financing was received and spent
    within the same quarter (netting to ~0 in cash). Since this only
    applies to PRE_REVENUE_PIPELINE companies, where revenue from
    divesting operating assets is rare, the false-positive risk is low in
    practice, but the analyst should be able to see
    SurvivalScore.recent_financing_detected to audit the case if it comes
    up.

    Returns
    -------
    True if any period within the window shows a cash surplus not
    explained by OCF, above materiality_pct.
    """
    # +1 period of margin so we can difference (needs the balance sheet
    # of the period before the first one in the window). lookback_periods
    # is sized assuming quarters; if the actual detected cadence is
    # semi-annual/annual, get_historical_data_with_periodicity_fallback
    # already widens the date window proportionally.
    lookback_periods = lookback_days // 90 + 1

    # Both fields in a SINGLE call to guarantee they share the same
    # detected periodicity (if requested separately, they could in theory
    # land on different periodicities and misalign the subtraction).
    df, _periodicity, _periods_per_year = get_historical_data_with_periodicity_fallback(
        tickers=[ticker],
        fields=[_CASH_FIELD, _OCF_FIELD],
        as_of_date=as_of_date,
        lookback_periods=lookback_periods,
    )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    cash_history = df.loc[df["field"] == _CASH_FIELD].set_index("date")["value"]
    ocf_history = df.loc[df["field"] == _OCF_FIELD].set_index("date")["value"]

    cash_change = cash_history.diff()
    surplus = (cash_change - ocf_history).dropna()
    prior_cash = cash_history.shift(1).reindex(surplus.index)

    window_start = pd.Timestamp(as_of_date) - timedelta(days=lookback_days)
    recent_surplus = surplus.loc[surplus.index >= window_start]
    recent_prior_cash = prior_cash.loc[recent_surplus.index]

    if recent_surplus.empty:
        return False

    threshold = materiality_pct * recent_prior_cash.abs()
    return bool((recent_surplus > threshold).any())


def evaluate_cash_runway_gate(
    ticker: str,
    as_of_date: date,
    cfg: CashRunwayConfig,
) -> SurvivalScore:
    """Orchestrates the full gate for a company: fetch_cash_runway_inputs
    -> compute_cash_runway_months -> has_recent_financing_announcement ->
    decide excluded per the rule in the module docstring.

    Returns
    -------
    SurvivalScore with method="cash_runway_gate", distance_to_default and
    prob_default_implied set to None, and excluded/exclusion_reason
    populated when applicable.
    """
    inputs = fetch_cash_runway_inputs(ticker, as_of_date)
    runway_months = compute_cash_runway_months(inputs)

    low_runway = bool(runway_months < cfg.min_runway_months)
    recent_financing = (
        has_recent_financing_announcement(
            ticker, as_of_date, cfg.recent_financing_lookback_days, cfg.financing_surplus_materiality_pct
        )
        if low_runway
        else False
    )
    excluded = low_runway and not recent_financing
    exclusion_reason = (
        f"cash_runway_months={runway_months:.1f} < min_runway_months={cfg.min_runway_months} "
        "and no recent financing announced"
        if excluded
        else None
    )

    return SurvivalScore(
        ticker=ticker,
        as_of_date=as_of_date,
        method="cash_runway_gate",
        distance_to_default=None,
        prob_default_implied=None,
        elevated_risk_flag=low_runway,
        cash_runway_months=runway_months,
        recent_financing_detected=recent_financing if low_runway else None,
        excluded=excluded,
        exclusion_reason=exclusion_reason,
    )
