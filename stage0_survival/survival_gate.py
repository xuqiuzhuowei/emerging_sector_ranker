"""
================================================================================
 SECTOR RANKER · stage0_survival/survival_gate.py
================================================================================
Single entry point for Stage 0. Routes each company to the correct
survival branch based on the archetype detected in Stage -1
(archetype/archetype_detection.py):

    Archetype.PRE_REVENUE_PIPELINE
        -> cash_runway_gate.evaluate_cash_runway_gate (DOMINANT gate,
           can exclude).
    Archetype.SCALING / Archetype.HYBRID_TRANSITION
        -> distance_to_default.score_universe_merton (PERMISSIVE, never
           excludes).

pipeline.py must call only score_universe_survival in this file, not the
individual branches, so it doesn't have to replicate the
archetype-routing logic in the orchestrator.
================================================================================
"""
from __future__ import annotations

from config import CashRunwayConfig, SurvivalConfig
from schemas import Archetype, ArchetypeResult, SurvivalScore, UniverseSnapshot

from stage0_survival.cash_runway_gate import evaluate_cash_runway_gate
from stage0_survival.distance_to_default import score_universe_merton


def score_universe_survival(
    snapshot: UniverseSnapshot,
    archetypes: dict[str, ArchetypeResult],
    survival_cfg: SurvivalConfig,
    cash_runway_cfg: CashRunwayConfig,
) -> dict[str, SurvivalScore]:
    """Splits snapshot.companies into two subsets based on
    archetypes[ticker].archetype:

        - PRE_REVENUE_PIPELINE -> evaluate_cash_runway_gate per company
          (cfg=cash_runway_cfg).
        - SCALING / HYBRID_TRANSITION -> score_universe_merton over a
          UniverseSnapshot filtered to that subset (cfg=survival_cfg).

    Merges both results into a single dictionary. Companies excluded by
    the cash runway gate (SurvivalScore.excluded=True) remain in the
    returned dictionary (for traceability/audit via
    output.build_excluded_companies_table); it is pipeline.py's
    responsibility to filter the snapshot before passing it to Stage 1
    using that flag, not this function's.

    A ticker that fails here (cash runway branch, e.g. no balance
    sheet/cash flow available in Bloomberg) is logged with a warning and
    OMITTED from the returned dictionary instead of bringing down all of
    Stage 0 for a single company — pipeline.run_sector_ranking filters
    down to the tickers present before continuing to Stage 1. The
    Merton/KMV branch (score_universe_merton) applies the same isolation
    on its own.

    Returns
    -------
    Dictionary {ticker: SurvivalScore} for the companies in the snapshot
    that could be evaluated (may be a subset if some failed), each with
    the method corresponding to its archetype.
    """
    pre_revenue_companies = [
        company
        for company in snapshot.companies
        if archetypes[company.identifier.bbg_ticker].archetype == Archetype.PRE_REVENUE_PIPELINE
    ]
    merton_companies = [
        company for company in snapshot.companies if company not in pre_revenue_companies
    ]

    result: dict[str, SurvivalScore] = {}
    for company in pre_revenue_companies:
        ticker = company.identifier.bbg_ticker
        try:
            result[ticker] = evaluate_cash_runway_gate(ticker, snapshot.as_of_date, cash_runway_cfg)
        except Exception as exc:
            print(f"[warning] {ticker}: could not evaluate cash runway, excluded from ranking ({exc})")

    if merton_companies:
        merton_snapshot = UniverseSnapshot(
            sector_id=snapshot.sector_id,
            as_of_date=snapshot.as_of_date,
            companies=tuple(merton_companies),
        )
        result.update(score_universe_merton(merton_snapshot, survival_cfg))

    return result
