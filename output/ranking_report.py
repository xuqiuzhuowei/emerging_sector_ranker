"""
================================================================================
 SECTOR RANKER · output/ranking_report.py
================================================================================
Builds the final table consumed by the human analyst: the top N (default
5) of the sector, with a breakdown per bucket in separate columns (not
just the total score), the divergence flag and the legal/regulatory flag
kept separate, and the detected archetype for each company. This module
does not compute any business logic — it only assembles and exports the
results already produced by the previous stages.

The system does NOT generate a buy signal: this table is a prioritization
order for in-depth analysis, not an investment recommendation.

OUTPUT: always an Excel file (.xlsx), never CSV or a dashboard. Execution
is on-demand — the analyst runs it whenever they want to prioritize a
sector; this module does not include or assume any scheduler/cron.
================================================================================
"""
from __future__ import annotations
import dataclasses
from datetime import date
from pathlib import Path

import pandas as pd

from config import OutputConfig
from schemas import (
    CombinedScore,
    BucketResult,
    SurvivalScore,
    DivergenceFlag,
    DivergenceLevel,
    LegalRiskFlag,
    LegalRiskLevel,
    ArchetypeResult,
    AnalystRankingRow,
)


def build_ranking_table(
    combined_scores: dict[str, CombinedScore],
    stage1_bucket_results: dict[str, BucketResult],
    momentum_bucket: BucketResult,
    survival_scores: dict[str, SurvivalScore],
    archetypes: dict[str, ArchetypeResult],
    divergence_flags: dict[str, DivergenceFlag],
    legal_risk_flags: dict[str, LegalRiskFlag],
    company_names: dict[str, str],
) -> pd.DataFrame:
    """Assembles one row (AnalystRankingRow) per company, joining:
    combined_score (combination stage), the normalized score of each
    Stage 1 bucket and of momentum (each in its own column), the
    archetype detected in Stage -1, the Stage 0 result (method,
    distance-to-default/elevated_risk_flag or cash_runway_months
    depending on the branch applied), the level/value of the divergence
    flag, the level of the legal/regulatory flag, the weighting_mode of
    that run (taken as-is from combined_scores[ticker].weighting_mode —
    see schemas.WeightingMode), and buckets_used.

    weighting_mode must remain visible as its own column, not hidden: if
    the run used the PROVISIONAL fallback (equal weights, due to lack of
    history), the analyst must be able to see it directly in the table,
    not have to infer it.

    buckets_used (combined_scores[ticker].buckets_used) makes explicit
    how many buckets actually went into combined_score for that company
    — since combine_buckets renormalizes weights over the available
    buckets instead of imputing 0 for missing ones (see Methodology Memo
    §5.8), two companies with different buckets_used are not being
    compared on exactly the same factor base, and the analyst must be
    able to see that.

    Only includes companies with SurvivalScore.excluded=False: those
    excluded by the cash runway gate (see
    stage0_survival/survival_gate.py) are not included in this table,
    but must remain auditable separately via
    build_excluded_companies_table.

    Returns
    -------
    DataFrame with one row per (non-excluded) company and one column for
    each field of AnalystRankingRow, sorted by combined_score descending
    (the cut to top_n happens in select_top_n).
    """
    def _bucket_score(bucket_name: str, ticker: str) -> float | None:
        bucket = stage1_bucket_results.get(bucket_name)
        if bucket is None:
            return None
        factor_score = bucket.scores.get(ticker)
        return factor_score.size_neutralized_z if factor_score is not None else None

    rows: list[AnalystRankingRow] = []
    for ticker, combined in combined_scores.items():
        survival = survival_scores.get(ticker)
        if survival is not None and survival.excluded:
            continue

        momentum_factor = momentum_bucket.scores.get(ticker)
        divergence = divergence_flags.get(ticker)
        legal_risk = legal_risk_flags.get(ticker)
        archetype_result = archetypes[ticker]

        rows.append(
            AnalystRankingRow(
                rank=0,  # provisional, reassigned after sorting below
                ticker=ticker,
                name=company_names.get(ticker, ticker),
                detected_archetype=archetype_result.archetype,
                combined_score=combined.combined_score,
                quality_growth_score=_bucket_score("quality_growth", ticker),
                innovation_score=_bucket_score("innovation", ticker),
                pipeline_score=_bucket_score("pipeline_probabilistic", ticker),
                informed_sentiment_score=_bucket_score("informed_sentiment", ticker),
                momentum_score=(
                    momentum_factor.size_neutralized_z if momentum_factor is not None else None
                ),
                survival_method=survival.method if survival is not None else "",
                survival_distance_to_default=(
                    survival.distance_to_default if survival is not None else None
                ),
                survival_elevated_risk_flag=(
                    survival.elevated_risk_flag if survival is not None else None
                ),
                survival_cash_runway_months=(
                    survival.cash_runway_months if survival is not None else None
                ),
                divergence_level=(
                    divergence.level if divergence is not None else DivergenceLevel.NONE
                ),
                # Shows the value AFTER the cross-sectional RE-NORMALIZATION
                # (see divergence/divergence_flag.py, "SECOND
                # NORMALIZATION BEFORE CLASSIFYING"), not the raw
                # divergence_score — it is the value consistent with
                # divergence_level.
                divergence_score=(
                    divergence.divergence_score_cross_sectional if divergence is not None else None
                ),
                legal_risk_level=(
                    legal_risk.level if legal_risk is not None else LegalRiskLevel.NONE
                ),
                weighting_mode=combined.weighting_mode,
                buckets_used=combined.buckets_used,
            )
        )

    rows.sort(key=lambda row: row.combined_score, reverse=True)

    records = []
    for i, row in enumerate(rows, start=1):
        record = dataclasses.asdict(dataclasses.replace(row, rank=i))
        # Enums as their plain .value (e.g. "scaling", not
        # "Archetype.SCALING") so the resulting Excel file is readable
        # for the analyst.
        record["detected_archetype"] = row.detected_archetype.value
        record["divergence_level"] = row.divergence_level.value
        record["legal_risk_level"] = row.legal_risk_level.value
        record["weighting_mode"] = row.weighting_mode.value
        records.append(record)

    return pd.DataFrame(records)


def build_excluded_companies_table(survival_scores: dict[str, SurvivalScore]) -> pd.DataFrame:
    """Separate table, for transparency/audit purposes only, with the
    companies that the cash runway gate (Stage 0, PRE_REVENUE_PIPELINE
    archetype) has excluded from the ranking (SurvivalScore.excluded=True).

    Does not participate in build_ranking_table or select_top_n: its only
    purpose is to let the analyst see who was left out and why
    (exclusion_reason), since Stage 0 in this case does apply a
    deliberate binary cutoff, unlike the Merton/KMV branch.

    Returns
    -------
    DataFrame with ticker, cash_runway_months and exclusion_reason for
    each excluded company.
    """
    rows = [
        {
            "ticker": ticker,
            "cash_runway_months": score.cash_runway_months,
            "exclusion_reason": score.exclusion_reason,
        }
        for ticker, score in survival_scores.items()
        if score.excluded
    ]
    return pd.DataFrame(rows, columns=["ticker", "cash_runway_months", "exclusion_reason"])


def select_top_n(ranking_table: pd.DataFrame, cfg: OutputConfig) -> pd.DataFrame:
    """Trims ranking_table down to the cfg.top_n rows with the highest
    combined_score (default 5), reassigning the `rank` column
    consecutively.

    Returns
    -------
    DataFrame with exactly cfg.top_n rows (or fewer if the analyzed
    universe has fewer companies than cfg.top_n).
    """
    top_n = ranking_table.sort_values("combined_score", ascending=False).head(cfg.top_n).copy()
    top_n["rank"] = range(1, len(top_n) + 1)
    return top_n.reset_index(drop=True)


def export_ranking_report(
    top_n_table: pd.DataFrame,
    cfg: OutputConfig,
    sector_id: str,
    as_of_date: date,
    excluded_companies_table: pd.DataFrame | None = None,
) -> str:
    """Exports top_n_table to a single Excel file (.xlsx, via openpyxl)
    in cfg.output_dir — never CSV or a dashboard. The filename includes
    sector_id and as_of_date so it is traceable which run produced each
    report.

    If excluded_companies_table is provided (see
    build_excluded_companies_table), it is added as a second sheet in
    the same workbook ("Excluded"), so the analyst has exclusion
    traceability in the same file without mixing it into the main
    ranking.

    This function is invoked on demand (once per run of
    pipeline.run_sector_ranking); there is no scheduler or periodic
    execution in this module.

    Returns
    -------
    Absolute path of the exported .xlsx file.
    """
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{sector_id}_{as_of_date.isoformat()}.{cfg.export_format}"

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        top_n_table.to_excel(writer, sheet_name="Ranking", index=False)
        if excluded_companies_table is not None and not excluded_companies_table.empty:
            excluded_companies_table.to_excel(writer, sheet_name="Excluded", index=False)

    return str(output_path.resolve())
