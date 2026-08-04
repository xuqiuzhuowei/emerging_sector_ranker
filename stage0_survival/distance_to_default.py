"""
================================================================================
 SECTOR RANKER · stage0_survival/distance_to_default.py
================================================================================
Stage 0: PERMISSIVE survival filter. Computes Merton/KMV-style
distance-to-default (DD) from balance sheet and equity volatility data,
and turns it into a continuous risk score — not a binary cutoff.

Deliberate design: no function in this file removes companies from the
universe. The cost of excluding a valid company here (false positive on
insolvency risk) is higher than the cost of letting a doubtful one
through to Stage 1, where the remaining buckets and the human analyst
have more context to judge it. `elevated_risk_flag` is purely
informational and travels through to the final output table, but must
never be used anywhere in the pipeline to filter the universe.

Depends on bloomberg_client.py for the raw balance-sheet/market data.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import fsolve
from scipy.stats import norm

from bloomberg_client import get_historical_data, get_reference_data
from config import SurvivalConfig
from schemas import SurvivalScore, UniverseSnapshot

# Short-term sovereign debt ticker used as a risk-free rate proxy
# (3-month US Treasury bill) — confirmed 2026-07-10 via PX_LAST BDP
# (observed value: 3.7583, i.e. a yield in PERCENTAGE POINTS, not
# decimal; see conversion in fetch_merton_inputs).
_RISK_FREE_TICKER = "USGG3M Index"
# CUR_MKT_CAP / BS_ST_BORROW / BS_LT_BORROW: CUR_MKT_CAP is a universal
# Bloomberg mnemonic (did not require verify_bloomberg_fields.py, same
# criterion as universe/point_in_time.py); BS_ST_BORROW and BS_LT_BORROW
# confirmed in FLDS (NOT "BS_ST_DEBT", corrected after verification).
_MARKET_CAP_FIELD = "CUR_MKT_CAP"
_SHORT_TERM_DEBT_FIELD = "BS_ST_BORROW"
_LONG_TERM_DEBT_FIELD = "BS_LT_BORROW"


@dataclass(frozen=True)
class MertonInputs:
    """Raw Merton/KMV model inputs for a company as of as_of_date.

    equity_value: market capitalization (proxy for the market value of equity).
    equity_volatility: annualized equity volatility, estimated over
        SurvivalConfig.equity_vol_lookback_days.
    short_term_debt / long_term_debt: balance-sheet debt components, used
        to build the "default point" (KMV: short term + 0.5 × long term,
        the standard convention).
    risk_free_rate: risk-free rate for the calculation horizon.
    horizon_years: model horizon (SurvivalConfig.horizon_years).
    """
    equity_value: float
    equity_volatility: float
    short_term_debt: float
    long_term_debt: float
    risk_free_rate: float
    horizon_years: float


def fetch_merton_inputs(
    ticker: str,
    as_of_date: date,
    survival_cfg: SurvivalConfig,
) -> MertonInputs:
    """Fetches from Bloomberg the raw inputs needed for Merton/KMV.

    Uses bloomberg_client.get_reference_data for market cap (CUR_MKT_CAP)
    and debt components (BS_ST_BORROW / BS_LT_BORROW, most recent
    available balance sheet) and bloomberg_client.get_historical_data for
    the daily price series (PX_LAST) used to estimate equity_volatility
    over the configured window (survival_cfg.equity_vol_lookback_days
    sessions).

    risk_free_rate comes from the most recent PX_LAST of USGG3M Index
    (3-month US Treasury bill), NOT from a field of the company itself.
    Bloomberg returns that PX_LAST as a yield in percentage points (e.g.
    3.7583 = 3.7583%, confirmed 2026-07-10) — it is divided by 100 here to
    get the decimal rate expected by the Merton equations.

    Returns
    -------
    MertonInputs ready to pass to solve_asset_value_and_volatility.
    """
    reference = get_reference_data(
        [ticker], [_MARKET_CAP_FIELD, _SHORT_TERM_DEBT_FIELD, _LONG_TERM_DEBT_FIELD]
    )
    equity_value = float(reference.loc[ticker, _MARKET_CAP_FIELD])
    short_term_debt = float(reference.loc[ticker, _SHORT_TERM_DEBT_FIELD])
    long_term_debt = float(reference.loc[ticker, _LONG_TERM_DEBT_FIELD])

    # ~252 sessions/year ≈ 365 calendar days; +15 days of margin for
    # holidays/non-trading days within the requested window.
    lookback_days = int(survival_cfg.equity_vol_lookback_days * 365 / 252) + 15
    price_start = as_of_date - timedelta(days=lookback_days)
    prices = get_historical_data(
        tickers=[ticker], fields=["PX_LAST"], start_date=price_start, end_date=as_of_date
    )
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values("date")
    price_series = prices.set_index("date")["value"].iloc[-survival_cfg.equity_vol_lookback_days :]
    daily_returns = price_series.pct_change().dropna()
    equity_volatility = float(daily_returns.std() * np.sqrt(252))

    risk_free = get_reference_data([_RISK_FREE_TICKER], ["PX_LAST"])
    risk_free_rate = float(risk_free.loc[_RISK_FREE_TICKER, "PX_LAST"]) / 100.0

    return MertonInputs(
        equity_value=equity_value,
        equity_volatility=equity_volatility,
        short_term_debt=short_term_debt,
        long_term_debt=long_term_debt,
        risk_free_rate=risk_free_rate,
        horizon_years=survival_cfg.horizon_years,
    )


def _default_point(inputs: MertonInputs) -> float:
    """Standard KMV default point: the entirety of short-term debt plus
    half of long-term debt (the portion of long-term debt assumed to be
    due within the model's typical 1-year horizon)."""
    return inputs.short_term_debt + 0.5 * inputs.long_term_debt


def _merton_equations(
    x: tuple[float, float],
    equity_value: float,
    equity_volatility: float,
    default_point: float,
    risk_free_rate: float,
    horizon_years: float,
) -> tuple[float, float]:
    """System of 2 Merton equations (equity as a call option on assets +
    the volatility relationship via Black-Scholes delta), evaluated at
    the candidate point x = (asset_value, asset_volatility). Zero when
    both equations are satisfied simultaneously — this is the function
    that fsolve tries to zero out."""
    asset_value, asset_volatility = x
    if asset_value <= 0 or asset_volatility <= 0:
        # Steers the solver back to the valid region without raising an
        # exception (log/sqrt of non-positive values would break fsolve
        # mid-iteration).
        return 1e10, 1e10

    sqrt_t = np.sqrt(horizon_years)
    d1 = (
        np.log(asset_value / default_point)
        + (risk_free_rate + 0.5 * asset_volatility**2) * horizon_years
    ) / (asset_volatility * sqrt_t)
    d2 = d1 - asset_volatility * sqrt_t

    eq_equity_value = (
        asset_value * norm.cdf(d1)
        - default_point * np.exp(-risk_free_rate * horizon_years) * norm.cdf(d2)
        - equity_value
    )
    eq_equity_volatility = norm.cdf(d1) * asset_volatility * asset_value - equity_volatility * equity_value
    return eq_equity_value, eq_equity_volatility


def solve_asset_value_and_volatility(inputs: MertonInputs) -> tuple[float, float, bool]:
    """Solves the simultaneous Merton system (iterative KMV-style
    procedure) to obtain the ASSET value and volatility of the company
    from the observed EQUITY value and volatility.

    Equity is modeled as a call option on the assets with a strike equal
    to the "default point"; this solver iterates (via
    scipy.optimize.fsolve) until the implied asset value and volatility
    are consistent with the observed equity (equity_value,
    equity_volatility from MertonInputs).

    Degenerate case: if the "default point" (see _default_point) is 0 or
    negative (company with essentially no debt), the model collapses —
    there is no leverage separating equity from assets — and
    (equity_value, equity_volatility, True) is returned directly, without
    needing to solve the system — it's not a numerical solve, so there is
    no convergence to check, and the result is exact by construction.

    CONVERGENCE CHECK (2026-07-20, see Methodology Memo §5.3 and §7#3):
    fsolve does not guarantee convergence. Previously full_output/ier was
    ignored and the result was used as-is, so a failed solve produced a
    DD that looked like a perfectly normal number and silently
    contaminated prob_default_implied. Now full_output=True is requested
    and ier == 1 (MINPACK success code) is checked; the caller
    (score_universe_merton) must discard the result if converged=False,
    instead of publishing it as if it were reliable.

    Returns
    -------
    Tuple (asset_value, asset_volatility, converged).
    """
    default_point = _default_point(inputs)
    if default_point <= 0:
        return inputs.equity_value, inputs.equity_volatility, True

    initial_asset_value = inputs.equity_value + default_point
    initial_asset_volatility = (
        inputs.equity_volatility * inputs.equity_value / initial_asset_value
        if initial_asset_value > 0
        else inputs.equity_volatility
    )

    solution, _info, ier, _mesg = fsolve(
        _merton_equations,
        x0=[initial_asset_value, initial_asset_volatility],
        args=(
            inputs.equity_value,
            inputs.equity_volatility,
            default_point,
            inputs.risk_free_rate,
            inputs.horizon_years,
        ),
        full_output=True,
    )
    asset_value, asset_volatility = solution
    converged = ier == 1
    return float(asset_value), float(abs(asset_volatility)), converged


def compute_distance_to_default(
    asset_value: float,
    asset_volatility: float,
    default_point: float,
    risk_free_rate: float,
    horizon_years: float,
) -> float:
    """Computes the classic Merton/KMV distance-to-default:

        DD = [ln(asset_value / default_point) + (risk_free_rate - 0.5 * asset_volatility**2) * horizon_years]
             / (asset_volatility * sqrt(horizon_years))

    The higher the DD, the farther the company is from the default point.
    If default_point <= 0 (company with no meaningful debt) or the other
    inputs are degenerate, +inf is returned: with no debt there is, by
    definition, no default point to move toward or away from.

    Returns
    -------
    Distance-to-default in standard-deviation units.
    """
    if (
        asset_value <= 0
        or asset_volatility <= 0
        or default_point <= 0
        or horizon_years <= 0
    ):
        return float("inf")

    numerator = (
        np.log(asset_value / default_point)
        + (risk_free_rate - 0.5 * asset_volatility**2) * horizon_years
    )
    denominator = asset_volatility * np.sqrt(horizon_years)
    return numerator / denominator


def distance_to_default_to_score(
    distance_to_default: float,
    survival_cfg: SurvivalConfig,
) -> tuple[float, bool]:
    """Translates distance-to-default into (a) an implied default
    probability (via the standard normal CDF: prob_default = N(-DD)) and
    (b) an informational elevated_risk_flag when DD falls below
    survival_cfg.elevated_risk_zscore_threshold.

    Important: elevated_risk_flag is only a label for the analyst. It
    must not be interpreted or used downstream as an exclusion criterion.

    Returns
    -------
    Tuple (prob_default_implied, elevated_risk_flag).
    """
    if distance_to_default == float("inf"):
        return 0.0, False

    prob_default_implied = float(norm.cdf(-distance_to_default))
    elevated_risk_flag = bool(distance_to_default < survival_cfg.elevated_risk_zscore_threshold)
    return prob_default_implied, elevated_risk_flag


def score_universe_merton(
    snapshot: UniverseSnapshot,
    survival_cfg: SurvivalConfig,
) -> dict[str, SurvivalScore]:
    """Orchestrates the Merton/KMV branch for all companies in snapshot:
    fetch_merton_inputs -> solve_asset_value_and_volatility ->
    compute_distance_to_default -> distance_to_default_to_score.

    The caller of this function (stage0_survival/survival_gate.py) must
    have already filtered the snapshot to include only companies with the
    SCALING or HYBRID_TRANSITION archetype; PRE_REVENUE_PIPELINE ones use
    cash_runway_gate.evaluate_cash_runway_gate instead.

    A ticker that fails here (e.g. no market cap/debt available in
    Bloomberg) is logged with a warning and OMITTED from the returned
    dictionary instead of bringing down all of Stage 0 for a single
    company.

    Returns
    -------
    Dictionary {ticker: SurvivalScore} with method="merton_kmv" and
    excluded=False always (this branch never excludes — see the module
    docstring and schemas.SurvivalScore) for the companies that could be
    evaluated (may be a subset of snapshot.companies if some failed).
    If fsolve did not converge for a company (see
    solve_asset_value_and_volatility), distance_to_default and
    prob_default_implied are left as None and elevated_risk_flag as
    False, instead of publishing a DD that might not mean anything (see
    Methodology Memo §5.3).
    """
    result: dict[str, SurvivalScore] = {}
    for company in snapshot.companies:
        ticker = company.identifier.bbg_ticker
        try:
            inputs = fetch_merton_inputs(ticker, snapshot.as_of_date, survival_cfg)
            asset_value, asset_volatility, converged = solve_asset_value_and_volatility(inputs)

            if not converged:
                print(f"[warning] {ticker}: fsolve did not converge in Merton/KMV, DD left as None")
                result[ticker] = SurvivalScore(
                    ticker=ticker,
                    as_of_date=snapshot.as_of_date,
                    method="merton_kmv",
                    distance_to_default=None,
                    prob_default_implied=None,
                    elevated_risk_flag=False,
                    excluded=False,
                )
                continue

            default_point = _default_point(inputs)
            dd = compute_distance_to_default(
                asset_value,
                asset_volatility,
                default_point,
                inputs.risk_free_rate,
                inputs.horizon_years,
            )
            prob_default_implied, elevated_risk_flag = distance_to_default_to_score(dd, survival_cfg)
            result[ticker] = SurvivalScore(
                ticker=ticker,
                as_of_date=snapshot.as_of_date,
                method="merton_kmv",
                distance_to_default=dd,
                prob_default_implied=prob_default_implied,
                elevated_risk_flag=elevated_risk_flag,
                excluded=False,
            )
        except Exception as exc:
            print(f"[warning] {ticker}: could not evaluate Merton/KMV, excluded from ranking ({exc})")
    return result
