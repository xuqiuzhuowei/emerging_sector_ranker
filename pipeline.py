"""
================================================================================
 SECTOR RANKER · pipeline.py
================================================================================
Module orchestrator. Wires together, in order, all the stages described
in the architecture:

    universe (list of tickers pasted by hand by the analyst)
        -> Stage -1 (archetype, rule-based)
        -> Stage 0 (survival: cash runway if pre-revenue, permissive
           Merton/KMV if scaling/hybrid)
        -> Stage 1 (4 factor buckets, no archetype-driven changes to
           their internal logic)
        -> momentum (confirmation)
        -> divergence (side flag)
        -> legal/regulatory flag (cross-cutting, independent)
        -> combination (risk parity + archetype weight profile)
        -> output (top N for the analyst, Excel)

The sector is ALWAYS an external input (SectorConfig): this module never
decides which sector to analyze, it only runs the ranking for the sector
the analyst has already set beforehand. The list of companies to analyze
is also always an external input (`tickers`, pasted by hand by the
analyst) — there is no automatic universe resolution for now (see
universe/point_in_time.py).

run_sector_ranking is the only entry point intended for daily use,
and it runs on demand (no scheduler). run_universe_only exists separately
so that the automatic historical universe reconstruction (computationally
expensive, infrequently used, and not used today in the live ranking) is
not coupled to the regular execution path.
================================================================================
"""
from __future__ import annotations
from datetime import date

import pandas as pd

from config import RankingConfig, SectorConfig
from schemas import UniverseSnapshot

from universe.point_in_time import build_snapshot_from_ticker_list, build_universe_history
from archetype.archetype_detection import detect_archetypes_for_universe
from stage0_survival.survival_gate import score_universe_survival
from stage1_factors.quality_growth import compute_quality_growth_bucket
from stage1_factors.innovation import compute_innovation_bucket
from stage1_factors.pipeline_probabilistic import StageSuccessRateTable
from stage1_factors.informed_sentiment import compute_informed_sentiment_bucket
from momentum.price_momentum import compute_momentum_bucket
from divergence.divergence_flag import compute_divergence_flags
from legal_risk.legal_risk_flag import compute_legal_risk_flags_for_universe
from combination.risk_parity import (
    compute_baseline_weights,
    apply_archetype_weight_priors,
    combine_buckets,
)
from output.ranking_report import (
    build_ranking_table,
    build_excluded_companies_table,
    select_top_n,
    export_ranking_report,
)


def run_sector_ranking(
    sector_cfg: SectorConfig,
    ranking_cfg: RankingConfig,
    tickers: list[str],
    as_of_date: date,
    stage_success_rate_table: StageSuccessRateTable,
    bucket_history: dict[str, pd.DataFrame],
    legal_risk_lookback_days: int,
    company_names: dict[str, str],
) -> pd.DataFrame:
    """Runs the full sector ranking for a single date
    (normally today) and returns the top-N table ready for the analyst,
    also exported as an Excel file.

    Steps (each delegates to its corresponding module, without
    reimplementing logic here):
        1. build_snapshot_from_ticker_list(tickers, sector_cfg.sector_id,
           as_of_date) — `tickers` is ALWAYS a list already resolved by hand
           by the analyst; this function does not resolve the universe by
           index/GICS.
        2. detect_archetypes_for_universe(snapshot, ranking_cfg.archetype)
           — Stage -1, rule-based, determines each company's archetype.
        3. score_universe_survival(snapshot, archetypes, ranking_cfg.survival,
           ranking_cfg.cash_runway) — Stage 0 adapted by archetype:
           cash runway (can exclude) for PRE_REVENUE_PIPELINE, Merton/KMV
           (permissive, never excludes) for SCALING/HYBRID_TRANSITION.
           Companies with SurvivalScore.excluded=True are removed from
           the snapshot before continuing to Stage 1, but are kept in
           survival_scores so they can be audited via
           output.build_excluded_companies_table.
        4. Stage 1 buckets active today, on the already-filtered snapshot
           (without touching their internal logic): compute_quality_growth_bucket,
           compute_innovation_bucket, compute_informed_sentiment_bucket.
           compute_pipeline_bucket is temporarily DISCONNECTED (see
           STATUS NOTE): "expected pipeline value" has no cross-sector
           Bloomberg field — each sector will need its own
           implementation of fetch_pipeline_items (clinical phases in
           biotech, contract backlog in aerospace, etc.), so it makes no
           sense to attempt a single generic implementation.
           stage_success_rate_table is kept in the signature so as not to
           break the public API when it is reactivated per sector, but is
           not used in the meantime.
        5. compute_momentum_bucket (confirmation).
        6. compute_divergence_flags from the Stage 1 buckets + momentum.
        7. compute_legal_risk_flags_for_universe(snapshot, legal_risk_lookback_days)
           — cross-cutting flag, calculated independently; it does not
           feed any bucket or the combined score.
        8. compute_baseline_weights(bucket_history, ranking_cfg.combination,
           ranking_cfg.momentum) -> (base_weights, weighting_mode). If
           bucket_history does not cover ranking_cfg.combination.min_bucket_history_quarters
           quarters, weighting_mode is PROVISIONAL (equal weights); if it
           does, CALIBRATED (real risk parity). bucket_history is passed
           as an external argument because computing it (recalculating
           buckets on past dates) is not this function's responsibility.
        9. apply_archetype_weight_priors(base_weights, archetypes) ->
           combine_buckets(bucket_results, weights_by_ticker, weighting_mode).
           weighting_mode carries through unchanged to each CombinedScore.
        10. build_ranking_table(..., archetypes, divergence_flags,
            legal_risk_flags, company_names) -> select_top_n ->
            export_ranking_report (always Excel; includes a separate
            sheet with build_excluded_companies_table(survival_scores) if
            there are excluded companies). The table's weighting_mode
            column makes explicit whether this run's ranking is
            provisional or calibrated.

    Parameters
    ----------
    tickers : list of Bloomberg tickers pasted by hand by the analyst
        (see universe.point_in_time.build_snapshot_from_ticker_list).
    stage_success_rate_table : table of success rates per stage for the
        probabilistic pipeline bucket. NOT USED while
        compute_pipeline_bucket is disconnected (see STATUS NOTE);
        kept in the signature so as not to break the public API when
        the bucket is reactivated per sector.
    bucket_history : historical scores per bucket, needed to
        estimate each bucket's volatility in the risk-parity
        combination.
    legal_risk_lookback_days : window for the legal/regulatory flag.
    company_names : {ticker: display name}, for the output table.

    Returns
    -------
    DataFrame with the cfg.output.top_n companies in the sector, one
    column per bucket, detected archetype, divergence flag,
    legal/regulatory flag, and this run's weighting_mode
    (provisional/calibrated), as defined by schemas.AnalystRankingRow. The
    exported Excel file is the final artifact for the analyst; this run
    is always on demand, without a scheduler.

    STATUS NOTE (2026-07-13): compute_pipeline_bucket ("probabilistic
    pipeline") is intentionally DISCONNECTED from this function — there
    is no cross-sector Bloomberg field for "expected pipeline value"
    (clinical phases in biotech, contract backlog in aerospace, each
    sector needs its own source), so no single generic implementation is
    attempted. pipeline_score will come out empty in the output table
    (output/ranking_report.py already tolerates this normally) until it
    is reactivated with a fetch_pipeline_items implementation specific
    to the sector being analyzed.

    There are also two minor blockers remaining, not architectural but
    Bloomberg mnemonics still to be confirmed live (see
    verify_bloomberg_fields.py): ownership history via BDH
    (informed_sentiment) and litigation/regulatory fields (legal_risk).
    """
    snapshot = build_snapshot_from_ticker_list(tickers, sector_cfg.sector_id, as_of_date)

    archetypes = detect_archetypes_for_universe(snapshot, ranking_cfg.archetype)

    # Tickers without an archetype (e.g. no fundamental data in Bloomberg —
    # a money-market fund, ETF, or other non-operating entity that slipped
    # into the imported list) cannot continue: Stage 0 needs the archetype
    # to choose a gate. They are filtered here, before score_universe_survival
    # tries to index archetypes[ticker] and fails with a KeyError for those
    # tickers.
    classifiable_snapshot = UniverseSnapshot(
        sector_id=snapshot.sector_id,
        as_of_date=snapshot.as_of_date,
        companies=tuple(
            company for company in snapshot.companies
            if company.identifier.bbg_ticker in archetypes
        ),
    )

    survival_scores = score_universe_survival(
        classifiable_snapshot, archetypes, ranking_cfg.survival, ranking_cfg.cash_runway
    )

    # surviving_snapshot excludes both the excluded=True companies (cash
    # runway gate) and tickers missing from survival_scores (which failed
    # with an exception inside score_universe_survival/score_universe_merton
    # — see failure isolation in those modules).
    surviving_snapshot = UniverseSnapshot(
        sector_id=snapshot.sector_id,
        as_of_date=snapshot.as_of_date,
        companies=tuple(
            company
            for company in classifiable_snapshot.companies
            if survival_scores.get(company.identifier.bbg_ticker) is not None
            and not survival_scores[company.identifier.bbg_ticker].excluded
        ),
    )

    # "pipeline_probabilistic" is deliberately left out — see STATUS NOTE
    # above: there is no cross-sector Bloomberg source, each sector will
    # need its own fetch_pipeline_items implementation before it is
    # reactivated.
    stage1_bucket_results = {
        "quality_growth": compute_quality_growth_bucket(surviving_snapshot, sector_cfg),
        "innovation": compute_innovation_bucket(surviving_snapshot, sector_cfg),
        "informed_sentiment": compute_informed_sentiment_bucket(
            surviving_snapshot, ranking_cfg.informed_sentiment
        ),
    }

    momentum_bucket = compute_momentum_bucket(surviving_snapshot, as_of_date, ranking_cfg.momentum)

    divergence_flags = compute_divergence_flags(
        momentum_bucket, stage1_bucket_results, ranking_cfg.divergence
    )

    legal_risk_flags = compute_legal_risk_flags_for_universe(
        surviving_snapshot, legal_risk_lookback_days
    )

    surviving_tickers = {c.identifier.bbg_ticker for c in surviving_snapshot.companies}

    base_weights, weighting_mode = compute_baseline_weights(
        bucket_history, ranking_cfg.combination, ranking_cfg.momentum
    )
    surviving_archetypes = {
        ticker: result for ticker, result in archetypes.items() if ticker in surviving_tickers
    }
    weights_by_ticker = apply_archetype_weight_priors(base_weights, surviving_archetypes)

    all_bucket_results = {**stage1_bucket_results, "momentum": momentum_bucket}
    combined_scores = combine_buckets(all_bucket_results, weights_by_ticker, weighting_mode)

    ranking_table = build_ranking_table(
        combined_scores,
        stage1_bucket_results,
        momentum_bucket,
        survival_scores,
        archetypes,
        divergence_flags,
        legal_risk_flags,
        company_names,
    )
    top_n_table = select_top_n(ranking_table, ranking_cfg.output)

    has_excluded = any(score.excluded for score in survival_scores.values())
    excluded_companies_table = (
        build_excluded_companies_table(survival_scores) if has_excluded else None
    )
    export_ranking_report(
        top_n_table,
        ranking_cfg.output,
        sector_cfg.sector_id,
        as_of_date,
        excluded_companies_table=excluded_companies_table,
    )

    return top_n_table


def run_universe_only(
    sector_cfg: SectorConfig,
    ranking_cfg: RankingConfig,
    start_date: date,
    end_date: date,
) -> dict[date, UniverseSnapshot]:
    """Reconstructs only the sector's historical point-in-time universe
    between start_date and end_date by index/GICS, without running any
    scoring stage.

    Intended use: laying the groundwork for a future validation/backtest
    of the ranking (architecture point 1), not for the live ranking,
    which today always receives a manual ticker list (see
    run_sector_ranking). Keeping it separate avoids reconstructing the
    full universe history every time an analyst just wants today's
    ranking.

    Returns
    -------
    Dictionary {rebalance_date: UniverseSnapshot}, delegating to
    universe.point_in_time.build_universe_history.
    """
    raise NotImplementedError
