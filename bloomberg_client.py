"""
================================================================================
 SECTOR RANKER · bloomberg_client.py
================================================================================
Thin layer over xbbg. The whole module fetches its data EXCLUSIVELY
through the functions in this file — no other file should import
xbbg directly. This allows:
    - switching from Bloomberg Terminal to another data source down the
      line by touching a single file;
    - inserting cache/logging/retry at a single point;
    - testing the rest of the module with mocked data without touching xbbg.

Requires: pip install xbbg (needs an active Bloomberg Terminal + DAPI on
the machine where it runs).

No business logic (ratios, scores, etc.) is implemented here:
only BDP / BDH / BDS requests and minimal normalization of the output
DataFrame (index/columns) so the rest of the module receives a
consistent format.
================================================================================
"""
from __future__ import annotations
from datetime import date, timedelta

import pandas as pd

# Reference mapping from screen field code -> API mnemonic, verified with
# verify_bloomberg_fields.py against the terminal (AAPL US Equity, 2026-07-10).
# It is not used by the functions in this module (which receive the mnemonic
# directly) but it documents the translation for the rest of sector_ranker.
#
# NUM_INSIDER_SHARES_SOLD: Bloomberg returns it signed (sale = negative,
# e.g. -396485.0 in the test AAPL run) — take the absolute value if the
# share count is needed, don't assume it's always positive.
FIELD_MNEMONICS: dict[str, str] = {
    "DY651": "TOP_20_HOLDERS_PUBLIC_FILINGS",
    "DY182": "NUM_INSIDER_SHARES_PURCH",
    "DY183": "NUM_INSIDER_SHARES_SOLD",
    "RR723": "TOT_DEBT_TO_TOT_CAP",
    "RR253": "BS_CASH_NEAR_CASH_ITEM",
    "BS015": "BS_TOT_ASSET",
    "IS072": "IS_RD_EXPEND",
    # No source screen code — added directly for
    # archetype_detection.py / cash_runway_gate.py / distance_to_default.py.
    # Key = the mnemonic itself (there is no DY/RR/BS/IS code to translate).
    "SALES_REV_TURN": "SALES_REV_TURN",
    "IS_OPERATING_EXPN": "IS_OPERATING_EXPN",
    "CF_CASH_FROM_OPER": "CF_CASH_FROM_OPER",
    "BS_ST_BORROW": "BS_ST_BORROW",  # NOT "BS_ST_DEBT" (corrected after verification in FLDS)
    "BS_LT_BORROW": "BS_LT_BORROW",
    "BEST_EPS": "BEST_EPS",
    "OPER_MARGIN": "OPER_MARGIN",
}


def _get_blp():
    try:
        from xbbg import blp
    except ImportError as exc:
        raise RuntimeError(
            "xbbg is not installed, or there is no active Bloomberg "
            "Terminal + DAPI on this machine. Install with `pip install xbbg` "
            "and run on the machine with the terminal."
        ) from exc
    return blp


def _safe_call(fn, **kwargs) -> pd.DataFrame:
    """Invokes a blp.bdp/bdh/bds function and validates the response.

    xbbg can return something other than a non-empty DataFrame when the
    mnemonic is invalid or the ticker has no data for that field; without
    this check, the failure shows up later as a confusing AttributeError
    instead of a clear error about which field/ticker failed.
    """
    # xbbg >=1.0 returns a narwhals.DataFrame by default (not pandas), which
    # is also called "DataFrame" but doesn't have .empty or the rest of the
    # pandas API -> always force the pandas backend explicitly.
    kwargs.setdefault("backend", "pandas")
    # Turns an invalid mnemonic into an explicit error instead of an
    # empty DataFrame indistinguishable from "this ticker has no such data".
    kwargs.setdefault("validate_fields", True)
    try:
        result = fn(**kwargs)
    except Exception as exc:
        raise RuntimeError(f"Bloomberg API error in {fn.__name__}: {exc}") from exc

    if not isinstance(result, pd.DataFrame):
        raise RuntimeError(
            f"{fn.__name__} returned {type(result).__name__!r} instead of "
            f"a DataFrame for flds={kwargs.get('flds')!r} "
            f"tickers={kwargs.get('tickers')!r} (invalid mnemonic or no data)"
        )
    if result.empty:
        raise RuntimeError(
            f"{fn.__name__} returned an empty DataFrame for "
            f"flds={kwargs.get('flds')!r} tickers={kwargs.get('tickers')!r}"
        )
    return result


def get_reference_data(
    tickers: list[str],
    fields: list[str],
    overrides: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Point-in-time reference data (xbbg BDP: `xbbg.blp.bdp`).

    Typical use: current market cap, total debt, rating, status flags.

    Parameters
    ----------
    tickers : full Bloomberg tickers with yellow key, e.g. "MRNA US Equity".
    fields : Bloomberg field mnemonics, e.g. ["CUR_MKT_CAP", "TOT_DEBT_TOT_ASSET"].
    overrides : Bloomberg field overrides (e.g. {"EQY_FUND_RELATIVE_INDEX": "..."},
        or to pin a reference date with REFERENCE_DATE / END_DATE_OVERRIDE).

    Returns
    -------
    DataFrame indexed by ticker, one column per field. xbbg (pandas
    backend) returns BDP in "long" format (ticker/field/value columns,
    one row per combination — confirmed 2026-07-10 against AAPL US
    Equity); this function pivots it here into the wide shape promised by
    this docstring, so the rest of the module (see
    universe.point_in_time.build_snapshot_from_ticker_list) can index
    directly by ticker and field without knowing xbbg's raw format.
    Columns are always normalized to uppercase (some xbbg versions
    return field names in lowercase).
    """
    blp = _get_blp()
    result = _safe_call(blp.bdp, tickers=tickers, flds=fields, **(overrides or {}))
    wide = result.pivot(index="ticker", columns="field", values="value")
    wide.columns = [str(c).upper() for c in wide.columns]
    return wide


def get_historical_data(
    tickers: list[str],
    fields: list[str],
    start_date: date,
    end_date: date,
    overrides: dict[str, str] | None = None,
    periodicity: str = "DAILY",
) -> pd.DataFrame:
    """Historical time series (xbbg BDH: `xbbg.blp.bdh`).

    Typical use: prices, historical equity volatility, quarterly margins,
    R&D spend per period.

    Parameters
    ----------
    tickers, fields : same as get_reference_data.
    start_date, end_date : date range to request.
    periodicity : "DAILY" | "WEEKLY" | "MONTHLY" | "QUARTERLY" | "YEARLY".

    Returns
    -------
    DataFrame in "long" format (ticker/date/field/value columns, one
    row per date×ticker×field combination, RangeIndex) — confirmed
    2026-07-10 against AAPL US Equity with several fields at once; there
    is NO column MultiIndex or DatetimeIndex. `date` arrives with dtype
    `object`; convert with pd.to_datetime before sorting/indexing by
    date (see archetype.archetype_detection.fetch_archetype_inputs for
    the parsing pattern).
    """
    blp = _get_blp()
    all_overrides = {"periodicitySelection": periodicity, **(overrides or {})}
    return _safe_call(
        blp.bdh,
        tickers=tickers,
        flds=fields,
        start_date=start_date,
        end_date=end_date,
        **all_overrides,
    )


# Fundamental reporting periodicities to try in order, with their
# corresponding "periods per year". Not all markets report
# quarterly: Australia and Hong Kong, for example, usually report
# semi-annually/annually (unlike the US, where the SEC requires quarterly) —
# forcing QUARTERLY for those companies returns 0 rows even though they do
# report normally. Confirmed 2026-07-15 (LYC AU Equity, 9660/9880 HK Equity).
_FUNDAMENTAL_PERIODICITIES: list[tuple[str, int]] = [
    ("QUARTERLY", 4),
    ("SEMI_ANNUALLY", 2),
    ("YEARLY", 1),
]


def get_historical_data_with_periodicity_fallback(
    tickers: list[str],
    fields: list[str],
    as_of_date: date,
    lookback_periods: int,
    overrides: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, str, int]:
    """Like get_historical_data, but for periodic FUNDAMENTAL data
    (not daily prices): tries QUARTERLY, then SEMI_ANNUALLY, then
    YEARLY, and returns the first non-empty result along with the
    detected periodicity and the corresponding periods_per_year (4/2/1), so
    the caller can adapt formulas that assume "N periods = 1 year"
    (e.g. year-over-year growth) to that company's actual reporting
    cadence instead of always assuming quarterly.

    The date window is recalculated for each periodicity tried
    (~365/periods_per_year days per period), to keep covering
    lookback_periods periods of THAT cadence — not the same fixed window
    designed for quarterly.

    Parameters
    ----------
    lookback_periods : number of historical periods desired, in the
        cadence ultimately detected (e.g. 8 = 8 quarters if the
        company reports quarterly, but 8 years if it only reports annually).

    Returns
    -------
    Tuple (DataFrame in get_historical_data's long format, detected
    periodicity, periods_per_year). Raises RuntimeError if none of the
    three periodicities returns data.
    """
    for periodicity, periods_per_year in _FUNDAMENTAL_PERIODICITIES:
        days_per_period = 365 // periods_per_year
        start_date = as_of_date - timedelta(days=days_per_period * (lookback_periods + 2))
        try:
            df = get_historical_data(
                tickers=tickers,
                fields=fields,
                start_date=start_date,
                end_date=as_of_date,
                overrides=overrides,
                periodicity=periodicity,
            )
            return df, periodicity, periods_per_year
        except RuntimeError:
            continue
    raise RuntimeError(
        f"No fundamental data at any periodicity (QUARTERLY/SEMI_ANNUALLY/"
        f"YEARLY) for flds={fields!r} tickers={tickers!r}"
    )


def get_bulk_data(
    tickers: list[str],
    field: str,
    overrides: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Bulk/set-type data (xbbg BDS: `xbbg.blp.bds`).

    Typical use: index members, institutional holders, R&D pipeline
    (e.g. clinical project fields), analyst recommendation history by
    research house.

    Parameters
    ----------
    tickers : can be a single ticker (e.g. an index) or several.
    field : Bloomberg bulk field mnemonic, e.g. "INDX_MEMBERS",
        "HOLDER_INSTITUTIONAL", "BEST_ANALYST_RECS".
    overrides : e.g. {"END_DATE_OVERRIDE": "YYYYMMDD"} to request an
        index's composition as of a specific historical date.

    Returns
    -------
    "Long" DataFrame: one row per returned element, columns depending on
    the content of the requested bulk field itself.
    """
    blp = _get_blp()
    return _safe_call(blp.bds, tickers=tickers, flds=field, **(overrides or {}))


def get_index_members_asof(index_ticker: str, as_of_date: date) -> list[str]:
    """Composition of a Bloomberg index/basket as of a specific historical date.

    This is the base building block for the point-in-time reconstruction
    of the universe (see universe/point_in_time.py): it uses get_bulk_data
    with the index members field and the corresponding historical date
    override, so the result reflects who belonged to the index on that
    date, not the current composition.

    Parameters
    ----------
    index_ticker : Bloomberg ticker of the index or basket, e.g. "SPX Index"
        or the ticker of a custom basket created in PORT/MEMB.
    as_of_date : historical date for which the composition is requested.

    Returns
    -------
    List of full Bloomberg tickers (yellow key) that were members of the
    index on as_of_date.
    """
    raise NotImplementedError


def get_security_status(tickers: list[str], as_of_date: date) -> pd.DataFrame:
    """Status of each security (active / delisted / merged / bankrupt)
    as seen from today, so a company that belonged to the sector on
    as_of_date but no longer trades can be classified by its exit reason.

    Combines Bloomberg reference fields related to listing status and
    corporate events (e.g. listing status, successor ticker in case of
    merger/acquisition, delisting date).

    Parameters
    ----------
    tickers : full Bloomberg tickers, including already-inactive tickers
        (Bloomberg retains the history of dead securities).
    as_of_date : reference date against which status is evaluated.

    Returns
    -------
    DataFrame indexed by ticker with status, event date, and successor
    ticker columns where applicable.
    """
    raise NotImplementedError
