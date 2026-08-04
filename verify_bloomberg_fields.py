"""
================================================================================
 SECTOR RANKER · verify_bloomberg_fields.py
================================================================================
Verification script run PRIOR to implementing bloomberg_client.py. Checks,
with a single call per field against a known ticker, that the mnemonics
identified in FLDS return non-empty data via xbbg — before locking in
the foundation of bloomberg_client.py, to avoid having to redo it if some
screen code doesn't match the API mnemonic.

RUN ON A MACHINE WITH AN ACTIVE BLOOMBERG TERMINAL + DAPI:

    pip install xbbg
    python verify_bloomberg_fields.py
    python verify_bloomberg_fields.py --ticker "OTHER US Equity"

Fields to verify — API mnemonics (the "Mnemonic" column in FLDS),
not the original DY/RR/BS/IS screen codes anymore. All confirmed
against AAPL US Equity on 2026-07-10 (the two insider fields, found
directly in FLDS <GO>, not yet tested by this script):
    - TOP_20_HOLDERS_PUBLIC_FILINGS  (DY651  top 20 holders)         -> bulk, BDS — OK
    - NUM_INSIDER_SHARES_PURCH       (DY182  Insider buys)           -> bulk, BDS — from FLDS, pending run
    - NUM_INSIDER_SHARES_SOLD        (DY183  Insider sells)          -> bulk, BDS — from FLDS, pending run
    - TOT_DEBT_TO_TOT_CAP            (RR723  Total debt/capital)     -> simple, BDH — OK
    - BS_CASH_NEAR_CASH_ITEM         (RR253  Cash)                   -> simple, BDH — OK
    - BS_TOT_ASSET                   (BS015  Total assets)           -> simple, BDH — OK
    - IS_RD_EXPEND                   (IS072  R&D)                    -> simple, BDH — OK
    - SALES_REV_TURN                 (for archetype_detection)       -> simple, BDH — OK
    - IS_OPERATING_EXPN              (for archetype_detection)       -> simple, BDH — OK
    - CF_CASH_FROM_OPER              (for cash_runway_gate)          -> simple, BDH — OK
    - BS_ST_BORROW                   (for distance_to_default)       -> simple, BDH — OK (NOT "BS_ST_DEBT")
    - BS_LT_BORROW                   (for distance_to_default)       -> simple, BDH — OK

The 12 mnemonics above are confirmed against AAPL US Equity
(2026-07-10) — see bloomberg_client.py::FIELD_MNEMONICS.

Additionally, for the risk_free_rate in Merton/KMV (distance_to_default.py),
the company field is not used, but rather the price of a short-term
sovereign debt ticker (candidate: "USGG3M Index"). Verify it separately
with:

    python verify_bloomberg_fields.py --ticker "USGG3M Index"

(the PX_LAST sanity check already covers this for any --ticker
passed in, no new field is needed in the mapping).

If any field returns empty or errors: re-check FLDS, the mnemonic
may have a different variant depending on the security type or the
test ticker's market.

NOTE (2026-07-10): xbbg >=1.0 (Rust rewrite) returns a
narwhals.DataFrame by default instead of a pandas.DataFrame — same
"DataFrame" class name but without `.empty` or the rest of the pandas
API, which produces the false positive "AttributeError: 'DataFrame'
object has no attribute 'empty'" on ALL fields alike, unrelated to the
mnemonics. That's why every call in this script forces
`backend="pandas"`. If the "no attribute" error reappears, install the
extra with `pip install "xbbg[pandas]"`.
================================================================================
"""
from __future__ import annotations
import argparse
import sys
import traceback
from datetime import date, timedelta

DEBUG = False

# "Simple" fields (one value per date): tested with blp.bdh.
# key = API mnemonic, value = description / original screen code.
BDH_FIELDS: dict[str, str] = {
    "TOT_DEBT_TO_TOT_CAP": "Total debt to total capital (RR723)",
    "BS_CASH_NEAR_CASH_ITEM": "Cash (RR253)",
    "BS_TOT_ASSET": "Total assets (BS015)",
    "IS_RD_EXPEND": "R&D (IS072)",
    # Confirmed 2026-07-10 against AAPL — needed for
    # archetype/archetype_detection.py::fetch_archetype_inputs (quarterly
    # revenue and opex, for the archetype rules).
    "SALES_REV_TURN": "Total revenue (for archetype_detection)",
    "IS_OPERATING_EXPN": "Total opex (for archetype_detection)",
    # Confirmed 2026-07-10 against AAPL — needed for
    # stage0_survival/cash_runway_gate.py::fetch_cash_runway_inputs
    # (operating cash flow, to estimate burn rate) and
    # stage0_survival/distance_to_default.py::fetch_merton_inputs (short-
    # and long-term debt, for the Merton/KMV "default point").
    "CF_CASH_FROM_OPER": "Operating cash flow (for cash_runway_gate)",
    "BS_ST_BORROW": "Short-term debt (for distance_to_default; NOT 'BS_ST_DEBT')",
    "BS_LT_BORROW": "Long-term debt (for distance_to_default)",
    # Confirmed by research in FLDS (not yet tested live by
    # this script) — needed for
    # stage1_factors/informed_sentiment.py::fetch_analyst_revision_series.
    "BEST_EPS": "Consensus estimated EPS (for informed_sentiment, BEST_ family)",
    # Confirmed by research in FLDS (not yet tested live by
    # this script) — needed for
    # stage1_factors/quality_growth.py::fetch_quality_growth_inputs.
    # OPER_MARGIN was chosen over GROSS_MARGIN for the MVP: more robust
    # for comparing operating quality across sectors.
    "OPER_MARGIN": "Operating margin (for quality_growth)",
    # Already implemented and in use (legal_risk_flag.py), but never tested by
    # THIS script against the Terminal — confirm it just like the rest.
    "IS_LEGAL_LITIG_SETTLE_BASIC_SH": "Litigation settlement per share (for legal_risk)",
    # PENDING confirmation: candidate to replace PX_LAST in
    # momentum/price_momentum.py. Needed before applying the module to
    # any sector with a relevant dividend yield (see price_momentum.py
    # docstring) — the same field already used by the ETF selector
    # (Pipeline/data_loader.py) for total return index.
    "TOT_RETURN_INDEX_GROSS_DVDS": "Total return index with dividends (for momentum, replaces PX_LAST)",
    # Confirmed in FLDS on 2026-07-20 (user screenshots), already
    # implemented in informed_sentiment.py/innovation.py, pending live
    # testing by this script.
    # NOTE: in production (informed_sentiment.py) this field is requested with
    # the BEST_DATA_SOURCE_OVERRIDE="BST" override (see FLDS BE090/BE967);
    # this script tests it WITHOUT that override (it doesn't support
    # per-field overrides), so it may return a different value or an
    # empty result even if the mnemonic is correct — if it fails here,
    # try it by hand in the Terminal with the override before ruling it out.
    "BEST_TARGET_3MO_CHG": "3-month price target revision, BE967 (for informed_sentiment)",
    "EQY_INST_PCT_SH_OUT": "% institutional ownership, DS211, weekly since 2010 (for informed_sentiment)",
    "BS_PATENTS_TRADEMARKS_COPY_RGHTS": "Balance-sheet IP value, BM803 (patent proxy for innovation)",
}

# "Bulk" fields (list/table): tested with blp.bds.
BDS_FIELDS: dict[str, str] = {
    "TOP_20_HOLDERS_PUBLIC_FILINGS": "Top 20 holders, public filings (DY651)",
}

# NUM_INSIDER_SHARES_PURCH/SOLD (found in FLDS) came back EMPTY as BDS:
# the name ("number of shares") indicates they are simple aggregates, not
# tables -> tested as BDP instead of bulk.
BDP_FIELDS: dict[str, str] = {
    "NUM_INSIDER_SHARES_PURCH": "Insider buys (DY182)",
    "NUM_INSIDER_SHARES_SOLD": "Insider sells (DY183)",
    # Confirmed in FLDS on 2026-07-20, already implemented in legal_risk_flag.py,
    # pending live testing by this script. Current value only (not BDH).
    "T12_PROPERTY_PATENT_LITIGATION": "Patent litigation, trailing 12M, LW002 (for legal_risk)",
}

DEFAULT_TICKER = "IBRX US Equity"

# Alternative candidates for mnemonics not yet confirmed. Candidates
# already ruled out on 2026-07-10 against AAPL US Equity
# (INSIDER_BUY_TRANSACTIONS, INSIDER_SELL_TRANSACTIONS, INSIDER_TRANSACTIONS)
# have been removed from the list so they aren't retried for nothing — add
# new candidates here if identified in FLDS <GO> before rerunning the probe.
PROBE_CANDIDATES: dict[str, list[tuple[str, str]]] = {}


def _report_exc(exc: Exception) -> None:
    print(f"ERROR: {type(exc).__name__}: {exc}")
    if DEBUG:
        traceback.print_exc()


def _check_bdh(blp, ticker: str, field: str, label: str) -> bool:
    # Fundamental fields (balance sheet / income statement) only have one
    # value per quarter, not daily: without explicit start_date/end_date/
    # periodicity, bdh's default range (DAILY, short window) returns 0
    # rows even if the mnemonic is correct. We request 3 years, quarterly.
    end_date = date.today()
    start_date = end_date - timedelta(days=3 * 365)
    print(f"  BDH  {field:<8} ({label}) ... ", end="", flush=True)
    try:
        df = blp.bdh(
            tickers=ticker,
            flds=field,
            start_date=start_date,
            end_date=end_date,
            backend="pandas",
            periodicitySelection="QUARTERLY",
            validate_fields=True,
        )
        if df is None or df.empty:
            print("EMPTY — check the API mnemonic in FLDS (or try "
                  "another ticker: this issuer may not report this field)")
            return False
        print(f"OK ({len(df)} rows)")
        return True
    except Exception as exc:
        _report_exc(exc)
        return False


def _check_bds(blp, ticker: str, field: str, label: str) -> bool:
    print(f"  BDS  {field:<8} ({label}) ... ", end="", flush=True)
    try:
        df = blp.bds(tickers=ticker, flds=field, backend="pandas", validate_fields=True)
        if df is None or df.empty:
            print("EMPTY — check the API mnemonic in FLDS (or try "
                  "another ticker: this issuer may have no data for "
                  "this field, e.g. no recent insider transactions)")
            return False
        print(f"OK ({len(df)} rows)")
        return True
    except Exception as exc:
        _report_exc(exc)
        return False


def _check_bdp(blp, ticker: str, field: str, label: str) -> bool:
    print(f"  BDP  {field:<8} ({label}) ... ", end="", flush=True)
    try:
        df = blp.bdp(tickers=ticker, flds=field, backend="pandas", validate_fields=True)
        if df is None or df.empty:
            print("EMPTY — check the API mnemonic in FLDS (or try "
                  "another ticker: this issuer may have no data for "
                  "this field)")
            return False
        print(f"OK\n{df}")
        return True
    except Exception as exc:
        _report_exc(exc)
        return False


def _sanity_check(blp, ticker: str) -> bool:
    """Tests PX_LAST/NAME, trivial mnemonics that exist for any
    equity. If this also fails with the same error as the mapping's
    fields, the problem is connection/library-version related, not mnemonics.
    """
    print(f"Sanity check ({ticker}, PX_LAST via BDP) ... ", end="", flush=True)
    try:
        df = blp.bdp(tickers=ticker, flds="PX_LAST", backend="pandas")
        if df is None or df.empty:
            print("EMPTY — PX_LAST itself returns no data: "
                  "Bloomberg connection/session problem, not mnemonics")
            return False
        print(f"OK\n{df}\n")
        return True
    except Exception as exc:
        _report_exc(exc)
        print("PX_LAST also fails -> the problem is NOT mnemonics, it is "
              "a DAPI connection issue or an xbbg/pdblp/blpapi/pandas version issue.\n")
        return False


def _probe_candidate(blp, ticker: str, field: str, kind: str) -> str | None:
    """Tests a candidate mnemonic. Returns None if invalid/empty,
    or a short description of the result if Bloomberg accepts it.
    """
    end_date = date.today()
    start_date = end_date - timedelta(days=3 * 365)
    try:
        if kind == "BDH":
            df = blp.bdh(
                tickers=ticker,
                flds=field,
                start_date=start_date,
                end_date=end_date,
                backend="pandas",
                periodicitySelection="QUARTERLY",
                validate_fields=True,
            )
        else:
            df = blp.bds(tickers=ticker, flds=field, backend="pandas", validate_fields=True)
    except Exception as exc:
        print(f"    {kind:<3} {field:<32} ... INVALID ({exc})")
        return None

    if df is None or df.empty:
        print(f"    {kind:<3} {field:<32} ... valid but EMPTY for {ticker}")
        return None
    print(f"    {kind:<3} {field:<32} ... OK ({len(df)} rows)")
    return field


def _probe_broken_fields(blp, ticker: str, broken: list[str]) -> None:
    print("\n" + "=" * 60)
    print(f"Probing candidates for the fields that failed (against {ticker}):")
    for broken_field in broken:
        candidates = PROBE_CANDIDATES.get(broken_field)
        if not candidates:
            continue
        print(f"\n  {broken_field}:")
        found = None
        for field, kind in candidates:
            result = _probe_candidate(blp, ticker, field, kind)
            if result and found is None:
                found = result
        if found:
            print(f"  -> valid candidate for {broken_field}: {found}")
        else:
            print(f"  -> no known candidate worked for {broken_field}; "
                  f"search FLDS <GO> by keyword in the terminal.")


def main() -> int:
    global DEBUG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ticker",
        default=DEFAULT_TICKER,
        help=f"Bloomberg test ticker (default: {DEFAULT_TICKER})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print the full traceback for each error, not just the message.",
    )
    args = parser.parse_args()
    DEBUG = args.debug

    try:
        from xbbg import blp
    except ImportError:
        print(
            "xbbg is not installed in this interpreter. Run this on the "
            "machine with an active Bloomberg Terminal + DAPI, after "
            "`pip install xbbg`."
        )
        return 1

    for pkg in ("xbbg", "pdblp", "blpapi", "pandas"):
        try:
            mod = __import__(pkg)
            print(f"{pkg}: {getattr(mod, '__version__', '?')}")
        except ImportError:
            print(f"{pkg}: not installed")
    print()

    print(f"Verifying mnemonics against: {args.ticker}\n")

    if not _sanity_check(blp, args.ticker):
        print(
            "The PX_LAST sanity check already failed: fix the "
            "connection first (Bloomberg Terminal logged in, DAPI service "
            "active) or the version issue before checking the mnemonics "
            "below — they will likely fail the same way and it's not because of them.\n"
        )

    print("Simple fields (BDH):")
    bdh_results = {
        field: _check_bdh(blp, args.ticker, field, label)
        for field, label in BDH_FIELDS.items()
    }

    print("\nBulk fields (BDS):")
    bds_results = {
        field: _check_bds(blp, args.ticker, field, label)
        for field, label in BDS_FIELDS.items()
    }

    print("\nSimple fields via BDP (insider aggregates):")
    bdp_results = {
        field: _check_bdp(blp, args.ticker, field, label)
        for field, label in BDP_FIELDS.items()
    }

    all_results = {**bdh_results, **bds_results, **bdp_results}
    failed = [field for field, ok in all_results.items() if not ok]

    print("\n" + "=" * 60)
    if failed:
        print(f"{len(failed)} FIELD(S) FAILED: {', '.join(failed)}")
        print("Check the API mnemonic in FLDS (a different column from the "
              "screen code) before implementing bloomberg_client.py.")
        _probe_broken_fields(blp, args.ticker, failed)
        return 1

    print("All fields returned non-empty data. OK to "
          "implement bloomberg_client.py with these mnemonics.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
