"""
================================================================================
 SECTOR RANKER · legal_risk/legal_risk_flag.py
================================================================================
CROSS-CUTTING flag for legal/regulatory risk (active litigation, regulatory
warning letters, recent lawsuits). Built exclusively from Bloomberg fields,
for now — no NLP on litigation text and no external sources.

Deliberately NOT coupled to any Stage 1 scoring bucket or to the combined
score: it is a separate due-diligence layer for the analyst, of the same
kind as the divergence flag (divergence/divergence_flag.py) but on a
different axis (legal/regulatory, not price-vs-fundamentals).
pipeline.py must treat it as an output annotation, never as an input to
combination/risk_parity.py.
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from bloomberg_client import get_historical_data, get_reference_data
from schemas import LegalRiskFlag, LegalRiskLevel, UniverseSnapshot

# Confirmed 2026-07-10 by the user: litigation settlement amount per share
# (income statement line item) — signal of a litigation event that has
# ALREADY BEEN RESOLVED with financial impact.
_LITIGATION_SETTLEMENT_FIELD = "IS_LEGAL_LITIG_SETTLE_BASIC_SH"

# T12_PROPERTY_PATENT_LITIGATION (LW002, confirmed in FLDS 2026-07-20):
# number of PATENT litigations with the company as a party, filed in the
# last 12 months (fixed Bloomberg window, not configurable). This is the
# first available signal of ACTIVE/ONGOING litigation (as opposed to the
# settlement field, which reflects a litigation that has already closed)
# — it scopes the signal to patents specifically, not litigation in
# general (there is no field for that), but it already enables a real
# WATCH level. Point-in-time value only (BDP, not a historical series).
_PATENT_LITIGATION_FIELD = "T12_PROPERTY_PATENT_LITIGATION"

# Explicit regulatory caveat, see module docstring: there is still no field
# for regulatory warning letters (FDA or equivalent body) or open
# investigations — has_recent_warning_letter always stays False, and that
# should be read as "no data", not "no risk".


@dataclass(frozen=True)
class LegalRegulatoryInputs:
    """Raw Bloomberg inputs for the legal/regulatory flag.

    recent_litigation_settlement: True if Bloomberg reported a non-zero
        litigation settlement amount (IS_LEGAL_LITIG_SETTLE_BASIC_SH) in
        any quarter within lookback_days prior to as_of_date. Litigation
        that has ALREADY BEEN RESOLVED with financial impact.
    patent_litigation_count: number of active patent litigations in the
        last 12 months (T12_PROPERTY_PATENT_LITIGATION), 0 if Bloomberg
        does not report any or the data is unavailable (N.A.) for this
        company. ONGOING litigation, scoped to patents — does not cover
        other types of litigation or regulatory warning letters (see
        module note).
    """
    ticker: str
    as_of_date: date
    lookback_days: int
    recent_litigation_settlement: bool
    patent_litigation_count: int


def fetch_legal_regulatory_inputs(
    ticker: str,
    as_of_date: date,
    lookback_days: int,
) -> LegalRegulatoryInputs:
    """Fetches the litigation settlement amount from Bloomberg
    (IS_LEGAL_LITIG_SETTLE_BASIC_SH) within the lookback_days window
    prior to as_of_date.

    The vast majority of companies never report a litigation settlement:
    Bloomberg returns 0 rows for those, not a mnemonic error —
    bloomberg_client.get_historical_data treats that as a RuntimeError
    (see _safe_call), so it is caught explicitly here and interpreted as
    "no recent settlement" instead of propagating the error, so the
    legal/regulatory flag (cross-cutting and informational) does not
    break on the normal case of a company with no litigation.

    Also fetches T12_PROPERTY_PATENT_LITIGATION (number of patent
    litigations in the last 12 months) via BDP — it is a point-in-time
    value, not a historical series, so it does not use lookback_days.

    Returns
    -------
    LegalRegulatoryInputs with the raw data.
    """
    start_date = as_of_date - timedelta(days=lookback_days)
    try:
        df = get_historical_data(
            tickers=[ticker],
            fields=[_LITIGATION_SETTLEMENT_FIELD],
            start_date=start_date,
            end_date=as_of_date,
            periodicity="QUARTERLY",
        )
        recent_litigation_settlement = bool((df["value"].fillna(0) != 0).any())
    except RuntimeError:
        recent_litigation_settlement = False

    patent_litigation_count = _fetch_patent_litigation_count(ticker)

    return LegalRegulatoryInputs(
        ticker=ticker,
        as_of_date=as_of_date,
        lookback_days=lookback_days,
        recent_litigation_settlement=recent_litigation_settlement,
        patent_litigation_count=patent_litigation_count,
    )


def _fetch_patent_litigation_count(ticker: str) -> int:
    """Number of active patent litigations in the last 12 months
    (T12_PROPERTY_PATENT_LITIGATION), or 0 if Bloomberg does not report
    any or the data is N.A. for this company (normal case, not an
    error).

    Returns
    -------
    Integer >= 0.
    """
    try:
        reference = get_reference_data([ticker], [_PATENT_LITIGATION_FIELD])
    except RuntimeError:
        return 0
    value = reference.loc[ticker, _PATENT_LITIGATION_FIELD]
    return int(value) if pd.notna(value) else 0


def classify_legal_risk_level(inputs: LegalRegulatoryInputs) -> LegalRiskLevel:
    """Translates the raw inputs into an alert level (NONE/WATCH/HIGH).

    UPDATED (2026-07-20): with patent_litigation_count there is now a real
    signal for the intermediate level (previously there wasn't one, see
    Methodology Memo §3.7 — "no WATCH level because it would require data
    that doesn't exist"): HIGH if there is a recent litigation settlement
    (an event that has ALREADY been resolved with financial impact);
    otherwise WATCH if there is at least one active patent litigation in
    the last 12 months (ONGOING litigation); NONE otherwise.

    Still scoped to patent litigation specifically — it does not cover
    other types of litigation or regulatory warning letters (no field
    yet), so NONE should still be read as "no data for those other
    categories", not necessarily "no legal risk of any kind".

    Returns
    -------
    The corresponding LegalRiskLevel.
    """
    if inputs.recent_litigation_settlement:
        return LegalRiskLevel.HIGH
    if inputs.patent_litigation_count > 0:
        return LegalRiskLevel.WATCH
    return LegalRiskLevel.NONE


def compute_legal_risk_flag(
    ticker: str,
    as_of_date: date,
    lookback_days: int,
) -> LegalRiskFlag:
    """Orchestrates the flag for a single company: fetch_legal_regulatory_inputs
    -> classify_legal_risk_level.

    Returns
    -------
    LegalRiskFlag for that company.
    """
    inputs = fetch_legal_regulatory_inputs(ticker, as_of_date, lookback_days)
    return LegalRiskFlag(
        ticker=ticker,
        as_of_date=as_of_date,
        has_active_litigation=inputs.patent_litigation_count > 0,
        # No field for regulatory warning letters yet (see module note):
        # stays False not because of an absence of risk but because of an
        # absence of data.
        has_recent_warning_letter=False,
        has_recent_lawsuit=inputs.recent_litigation_settlement,
        level=classify_legal_risk_level(inputs),
    )


def compute_legal_risk_flags_for_universe(
    snapshot: UniverseSnapshot,
    lookback_days: int,
) -> dict[str, LegalRiskFlag]:
    """Orchestrates the legal/regulatory flag for every company in the
    snapshot. Computed completely independently of the scoring stages
    (Stage -1, Stage 0, Stage 1, momentum, combination): it neither
    requires nor produces any data consumed by those stages.

    A ticker that fails here does not exclude the company from the
    ranking (this flag is informational, not a scoring input): a warning
    is logged and it is OMITTED from the returned dictionary;
    output.build_ranking_table already treats the absence as
    LegalRiskLevel.NONE by default.

    Returns
    -------
    Dictionary {ticker: LegalRiskFlag} for the companies in the snapshot
    that could be evaluated (may be a subset if some failed).
    """
    result: dict[str, LegalRiskFlag] = {}
    for company in snapshot.companies:
        ticker = company.identifier.bbg_ticker
        try:
            result[ticker] = compute_legal_risk_flag(ticker, snapshot.as_of_date, lookback_days)
        except Exception as exc:
            print(f"[warning] {ticker}: no data for legal_risk, skipping ({exc})")
    return result
