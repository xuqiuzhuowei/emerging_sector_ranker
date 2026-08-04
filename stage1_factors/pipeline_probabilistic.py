"""
================================================================================
 SECTOR RANKER · stage1_factors/pipeline_probabilistic.py
================================================================================
Stage 1 "Probabilistic pipeline" bucket: expected value of the company's
pipeline, weighted by the historical success probability of each stage.
The granularity of the pipeline item adapts based on
sector_cfg.pipeline_granularity (see config.PipelineGranularity):

    PROJECT_LEVEL   -> one item per individual project/molecule/patent
                       (biotech, sectors with discrete, trackable assets).
    CATEGORY_LEVEL  -> one item per program category/archetype
                       (aerospace and sectors where project-level detail
                       is not publicly comparable across companies).

The historical success-rate-by-stage table (StageSuccessRateTable) is an
external/configurable input per sector, not a value derived from
Bloomberg: it is documented and maintained separately (see
get_stage_success_rate).
================================================================================
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date

import pandas as pd

from config import SectorConfig
from schemas import BucketResult, FactorScore, UniverseSnapshot
from stage1_factors.normalization import normalize_factor


@dataclass(frozen=True)
class PipelineItem:
    """A pipeline item for a company, at whatever granularity
    corresponds to sector_cfg.pipeline_granularity.

    item_id: identifier of the individual project or of the
        category/archetype.
    stage_label: phase/status label used to look up
        StageSuccessRateTable (e.g. "phase_2", "phase_3" in biotech;
        "development", "low_rate_production" in aerospace).
    expected_peak_value: expected value of the item if it reaches full
        success (e.g. estimated peak sales, or contract/program value).
    """
    ticker: str
    item_id: str
    stage_label: str
    expected_peak_value: float
    as_of_date: date


# Table of historical success rates by stage, specific to each sector.
# This is external configuration/research (e.g. public success rates by
# clinical phase for the industry, or historical program conversion
# rates by contract type), not data derived from Bloomberg.
StageSuccessRateTable = dict[str, float]


def fetch_pipeline_items(
    ticker: str,
    as_of_date: date,
    sector_cfg: SectorConfig,
) -> list[PipelineItem]:
    """Fetches the company's active pipeline items as of as_of_date, at
    the granularity indicated by sector_cfg.pipeline_granularity.

    At PROJECT_LEVEL uses bloomberg_client.get_bulk_data over the
    individual-project pipeline field (e.g. clinical trial fields). At
    CATEGORY_LEVEL groups the available information (e.g. backlog by
    program/contract type) into categories/archetypes defined for the
    sector, instead of exposing it project by project.

    NOT YET IMPLEMENTED: no mnemonic has been identified yet for either
    granularity level — unlike the rest of this module's fields, pipeline
    data (clinical phases, backlog by program) usually comes from a
    sector/security-type-specific BDS field rather than a universal
    mnemonic; look it up in FLDS <GO> for the specific sector (e.g.
    "clinical trial phase" in biotech) before implementing this function.
    No candidate is hardcoded here due to low confidence.

    Returns
    -------
    List of PipelineItem (one per project or per category, depending on
    granularity) for that company as of as_of_date.
    """
    raise NotImplementedError


def get_stage_success_rate(
    sector_cfg: SectorConfig,
    stage_label: str,
    success_rate_table: StageSuccessRateTable,
) -> float:
    """Looks up in success_rate_table the historical success probability
    associated with stage_label for the given sector.

    success_rate_table is an external input maintained by the analyst
    (not derived from Bloomberg): this function only formalizes the
    access and must fail explicitly if stage_label is not in the table,
    instead of silently assuming a default value.

    Returns
    -------
    Success probability (between 0 and 1) for that stage.
    """
    if stage_label not in success_rate_table:
        raise KeyError(
            f"stage_label={stage_label!r} is not in success_rate_table for "
            f"sector_id={sector_cfg.sector_id!r}. Add it explicitly instead "
            "of assuming a default success rate."
        )
    return success_rate_table[stage_label]


def compute_risk_adjusted_pipeline_value(
    items: list[PipelineItem],
    sector_cfg: SectorConfig,
    success_rate_table: StageSuccessRateTable,
) -> float:
    """Sums, over all of a company's pipeline items, the expected value
    weighted by its stage's success probability:

        sum(item.expected_peak_value * get_stage_success_rate(item.stage_label))

    Returns
    -------
    Raw value (raw_value) of the pipeline bucket for that company, in the
    same monetary units as expected_peak_value. 0.0 if the company has no
    pipeline items (not NaN: "no pipeline" is a valid observation, not
    missing data).
    """
    return sum(
        item.expected_peak_value * get_stage_success_rate(sector_cfg, item.stage_label, success_rate_table)
        for item in items
    )


def compute_pipeline_bucket(
    snapshot: UniverseSnapshot,
    sector_cfg: SectorConfig,
    success_rate_table: StageSuccessRateTable,
) -> BucketResult:
    """Orchestrates the full bucket: fetch_pipeline_items ->
    compute_risk_adjusted_pipeline_value per company ->
    normalization.normalize_factor (the weighted expected value is
    normalized just like any other factor, including size
    neutralization, so it isn't simply a proxy for "big company with a
    big pipeline").

    Unlike quality_growth/innovation, there is a single sub-score here
    (not two series in incompatible units to combine), so raw_value goes
    straight into normalize_factor without a percentile-rank pass first.

    Returns
    -------
    BucketResult with one FactorScore per ticker
    (bucket_name="pipeline_probabilistic").
    """
    tickers = [c.identifier.bbg_ticker for c in snapshot.companies]
    market_cap = pd.Series(
        {c.identifier.bbg_ticker: c.market_cap for c in snapshot.companies}
    )

    raw_value = pd.Series(dtype=float)
    for ticker in tickers:
        items = fetch_pipeline_items(ticker, snapshot.as_of_date, sector_cfg)
        raw_value[ticker] = compute_risk_adjusted_pipeline_value(items, sector_cfg, success_rate_table)

    cross_sectional_z, size_neutralized_z = normalize_factor(raw_value, market_cap)

    scores = {
        ticker: FactorScore(
            ticker=ticker,
            as_of_date=snapshot.as_of_date,
            bucket_name="pipeline_probabilistic",
            raw_value=raw_value.get(ticker),
            cross_sectional_z=cross_sectional_z.get(ticker),
            size_neutralized_z=size_neutralized_z.get(ticker),
        )
        for ticker in tickers
    }
    return BucketResult(bucket_name="pipeline_probabilistic", as_of_date=snapshot.as_of_date, scores=scores)
