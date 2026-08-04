"""
================================================================================
 SECTOR RANKER · universe/point_in_time.py
================================================================================
Reconstructs the sector universe of companies AS IT EXISTED on each
historical date, including companies that later went bankrupt, were
acquired, or delisted. The sole purpose is to avoid survivorship bias in
any future validation (backtest, weight calibration, etc.).

INPUT FOR THE LIVE RANKING (for now): build_snapshot_from_ticker_list is
the only function used by pipeline.run_sector_ranking. It receives a list
of tickers ALREADY RESOLVED BY HAND by the analyst — there is no
automatic universe resolution logic (neither by index nor by GICS) in
this path. The index-based functions (get_active_constituents_asof,
build_point_in_time_snapshot, build_universe_history) are reserved for a
future automatic point-in-time reconstruction for validation/backtesting
purposes (pipeline.run_universe_only) and TODAY do not participate in the
live execution.

Depends solely on bloomberg_client.py for the raw data.
================================================================================
"""
from __future__ import annotations
from datetime import date, timedelta

import pandas as pd

from bloomberg_client import get_historical_data, get_reference_data
from config import SectorConfig, UniverseConfig
from schemas import CompanyIdentifier, CompanyRecord, ExitReason, UniverseSnapshot

# Standard Bloomberg BDP reference fields (do not require prior
# verification via verify_bloomberg_fields.py: these are universal
# Bloomberg mnemonics, unlike the DY/RR/BS/IS codes in
# bloomberg_client.FIELD_MNEMONICS, which were ambiguous and were
# explicitly verified against the Terminal).
# CUR_MKT_CAP does NOT belong here: name and currency don't change with
# the date (today's BDP is a reasonable approximation), but market cap
# does — see _fetch_market_cap_asof.
_REFERENCE_FIELDS = ["NAME", "CRNCY"]

# Same mnemonic already confirmed (CUR_MKT_CAP), requested via BDH instead
# of BDP to resolve the look-ahead described below.
_MARKET_CAP_FIELD = "CUR_MKT_CAP"
# Calendar margin to find the last session with data before as_of_date
# (weekends/holidays) without having to request a full year.
_MARKET_CAP_LOOKBACK_DAYS = 15


def _fetch_market_cap_asof(tickers: list[str], as_of_date: date) -> dict[str, float | None]:
    """Market cap of each ticker AT as_of_date, not today's value.

    UPDATED (2026-07-20, see Methodology Memo §5.4 and §7#4): previously
    CUR_MKT_CAP was requested via BDP (get_reference_data), which returns
    the MOST RECENT value regardless of the as_of_date requested — for a
    live run (as_of_date = today) this is harmless, but using this
    function with a past date leaked FUTURE market cap into
    neutralize_by_size, contaminating the size neutralization of ALL
    buckets without it being noticeable in the output. Now the same
    mnemonic is requested via BDH (historical) with end_date=as_of_date,
    and the last value available on or before that date is taken — for
    as_of_date = today the result is identical to before (no regression
    for normal live use), but it is now also correct for past dates,
    which is the requirement for building bucket_history without
    look-ahead bias (unlocking CALIBRATED mode, see
    combination/risk_parity.py).

    Returns
    -------
    Dictionary {ticker: market_cap or None if no data is available in
    the window}.
    """
    start_date = as_of_date - timedelta(days=_MARKET_CAP_LOOKBACK_DAYS)
    result: dict[str, float | None] = {ticker: None for ticker in tickers}
    try:
        history = get_historical_data(
            tickers=tickers,
            fields=[_MARKET_CAP_FIELD],
            start_date=start_date,
            end_date=as_of_date,
        )
    except RuntimeError:
        return result

    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    for ticker, group in history.groupby("ticker"):
        series = group.sort_values("date")["value"].dropna()
        if not series.empty:
            result[ticker] = float(series.iloc[-1])
    return result

# Eligibility filter requested by the user (2026-07-15): exclude from the
# ranking any company with less than ~1 year of trading history as of
# as_of_date. EQY_IPO_DT does not exist as a Bloomberg field (confirmed
# on the first real attempt) -- a PX_LAST-based proxy is used instead
# (already confirmed): if Bloomberg does not return at least
# _MIN_PUBLIC_TRADING_DAYS price sessions looking back, then the company
# has not been trading that long (or there isn't enough price coverage,
# which would prevent computing momentum/volatility further downstream
# anyway).
_MIN_PUBLIC_TRADING_DAYS = 252


def _has_min_trading_history(ticker: str, as_of_date: date) -> bool:
    """True if Bloomberg returns at least _MIN_PUBLIC_TRADING_DAYS
    sessions of PX_LAST looking back from as_of_date (proxy for "has been
    trading publicly for >=1 year" — see note next to
    _MIN_PUBLIC_TRADING_DAYS).

    If get_historical_data fails (0 rows or another error), it is
    interpreted as "does not meet the minimum", not as a failure that
    should propagate: that is exactly the signal this filter is looking
    for (insufficient price history), and a company without PX_LAST
    could not compute momentum/volatility further downstream either.
    """
    lookback_days = int(_MIN_PUBLIC_TRADING_DAYS * 365 / 252) + 15
    start_date = as_of_date - timedelta(days=lookback_days)
    try:
        prices = get_historical_data(
            tickers=[ticker], fields=["PX_LAST"], start_date=start_date, end_date=as_of_date
        )
    except RuntimeError:
        return False
    return len(prices) >= _MIN_PUBLIC_TRADING_DAYS


def build_snapshot_from_ticker_list(
    tickers: list[str],
    sector_id: str,
    as_of_date: date,
) -> UniverseSnapshot:
    """Builds the UniverseSnapshot from a list of tickers already
    resolved by hand by the analyst — WITHOUT any automatic universe
    resolution (neither by index nor by GICS). This is the only universe
    entry point currently used by pipeline.run_sector_ranking.

    For each ticker, fetches from Bloomberg the current name and currency
    (via bloomberg_client.get_reference_data — these don't change with
    the date) and the market cap AT as_of_date, not today's (via
    _fetch_market_cap_asof, BDH — see Methodology Memo §5.4 and §7#4).
    is_active is always set to True and exit_reason to ExitReason.NONE:
    this function builds a LIVE snapshot of candidates the analyst
    already considers relevant today, not a historical reconstruction —
    classifying inactive companies (bankruptcy/acquisition/delisting) is
    the exclusive responsibility of
    get_historical_exits/classify_exit_reason, reserved for the future
    backtest (pipeline.run_universe_only), not for this live path.

    Only filter applied: any ticker with fewer than
    _MIN_PUBLIC_TRADING_DAYS (~1 year) available PX_LAST sessions looking
    back from as_of_date is excluded (see _has_min_trading_history) —
    with a console warning, following the same failure-isolation pattern
    as the rest of the pipeline. Outside of this filter, no ticker is
    filtered out or added beyond what the analyst explicitly included in
    `tickers`.

    Parameters
    ----------
    tickers : list of full Bloomberg tickers (yellow key) pasted by hand
        by the analyst, e.g. ["MRNA US Equity", "MDGL US Equity", ...].
    sector_id : sector identifier (for traceability in the resulting
        UniverseSnapshot only; not used to resolve membership).
    as_of_date : reference date stored in each CompanyRecord. market_cap
        is requested point-in-time (last session available on or before
        as_of_date, via BDH) — not today's value.

    Returns
    -------
    UniverseSnapshot with one CompanyRecord per eligible ticker from the
    list received (may be a subset if any were excluded due to a recent
    IPO).
    """
    reference = get_reference_data(tickers, _REFERENCE_FIELDS)

    missing = [t for t in tickers if t not in reference.index]
    if missing:
        raise RuntimeError(
            f"Bloomberg did not return reference data for: {missing}. "
            "Check that the ticker is spelled correctly (full yellow key, "
            "e.g. 'MRNA US Equity')."
        )

    market_caps = _fetch_market_cap_asof(tickers, as_of_date)

    eligible_tickers = []
    for ticker in tickers:
        if _has_min_trading_history(ticker, as_of_date):
            eligible_tickers.append(ticker)
        else:
            print(
                f"[warning] {ticker}: fewer than {_MIN_PUBLIC_TRADING_DAYS} "
                "PX_LAST sessions available (recent IPO or insufficient price "
                "coverage) -- excluded"
            )

    companies = tuple(
        CompanyRecord(
            identifier=CompanyIdentifier(
                bbg_ticker=ticker,
                name=str(reference.loc[ticker, "NAME"]),
            ),
            as_of_date=as_of_date,
            market_cap=market_caps.get(ticker),
            currency=(
                str(reference.loc[ticker, "CRNCY"])
                if pd.notna(reference.loc[ticker, "CRNCY"])
                else None
            ),
            is_active=True,
            exit_reason=ExitReason.NONE,
            exit_date=None,
        )
        for ticker in eligible_tickers
    )
    return UniverseSnapshot(sector_id=sector_id, as_of_date=as_of_date, companies=companies)


# ── Reserved for future automatic reconstruction (validation/backtest) ────────
# The following functions resolve the universe via index/GICS. They are not
# used by the live execution (see the note at the top of this module).

def get_active_constituents_asof(
    sector_cfg: SectorConfig,
    as_of_date: date,
) -> list[str]:
    """Companies that belonged to the sector at as_of_date, viewed from
    that same date (with no knowledge of what happened afterward).

    Combines bloomberg_client.get_index_members_asof(sector_cfg.bbg_index_ticker,
    as_of_date) with sector_cfg.gics_codes (to filter/confirm membership
    when the index is broader than the exact sector) and adds
    sector_cfg.custom_peer_tickers if the analyst has set them by hand.

    Returns
    -------
    List of Bloomberg tickers active in the sector as of that date.
    """
    raise NotImplementedError


def get_historical_exits(
    sector_cfg: SectorConfig,
    start_date: date,
    end_date: date,
) -> list[CompanyRecord]:
    """Companies that at some point between start_date and end_date
    belonged to the sector but, viewed from today, are no longer active.

    This is the piece that avoids survivorship bias: without this
    function, a universe reconstructed only from "who is trading today
    and belonged to the index on date X" would systematically exclude
    bankrupt/acquired companies, artificially inflating the sector's
    historical average performance.

    Uses bloomberg_client.get_security_status to identify which tickers
    from the index composition history are no longer active, and
    classify_exit_reason to label the reason for each exit.

    Returns
    -------
    List of CompanyRecord with is_active=False and exit_reason/exit_date
    filled in.
    """
    raise NotImplementedError


def classify_exit_reason(ticker: str, as_of_date: date) -> tuple[ExitReason, date | None]:
    """Determines why a company stopped being active.

    Relies on bloomberg_client.get_security_status to distinguish between
    bankruptcy, acquisition/merger (with a successor ticker), and
    delisting for other reasons (e.g. failure to meet listing
    requirements, go-private).

    Returns
    -------
    Tuple (ExitReason, exit date or None if still active).
    """
    raise NotImplementedError


def build_point_in_time_snapshot(
    sector_cfg: SectorConfig,
    as_of_date: date,
) -> UniverseSnapshot:
    """Builds the complete snapshot of the sector universe at as_of_date:
    active at that moment (get_active_constituents_asof) + those that had
    already exited before as_of_date but were still part of the sector at
    that instant according to the historical index.

    This is the function consumed by Stages 0 and 1 of the pipeline to
    always work with the correct universe for a specific date.

    Returns
    -------
    UniverseSnapshot with the complete list of CompanyRecord for that
    date.
    """
    raise NotImplementedError


def build_universe_history(
    sector_cfg: SectorConfig,
    universe_cfg: UniverseConfig,
    start_date: date,
    end_date: date,
) -> dict[date, UniverseSnapshot]:
    """Generates a series of UniverseSnapshot at the
    universe_cfg.rebalance_frequency frequency between start_date and
    end_date.

    Sole use: laying the groundwork for future ranking
    validations/backtests (not used in the live execution, which only
    needs build_point_in_time_snapshot for a single date). Keeping it
    separate from the live execution avoids accidentally building a full
    historical series every time an analyst simply wants today's
    ranking.

    Returns
    -------
    Dictionary {rebalance_date: UniverseSnapshot}.
    """
    raise NotImplementedError
