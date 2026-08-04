"""
================================================================================
 SECTOR RANKER · divergence/divergence_flag.py
================================================================================
Price-vs-fundamentals divergence score:

    divergence_score = z(momentum) - z(composite fundamental score)

where the composite fundamental score aggregates the FOUR Stage 1
buckets (quality_growth, innovation, pipeline_probabilistic,
informed_sentiment) — it NEVER includes momentum, because momentum is
precisely the term it is being compared against.

This signal is deliberately a SIDE output: it is not added to the
combined score (combination/risk_parity.py ignores it entirely). Its
only consumer is the final table for the analyst, as a flag that "this
deserves a second look" (price running well ahead of, or well behind,
fundamentals).

THRESHOLD AND TRACKING WINDOW (config.DivergenceConfig): both
watch_zscore_threshold/high_zscore_threshold (default |divergence| >
1.5 cross-sectional standard deviations) and tracking_window_days
(default ~1 quarter, 63 sessions) are STARTING HEURISTICS, pending
calibration with real usage data — not a statistically validated result
for this universe. tracking_window_days does not affect the point-in-time
calculation of divergence_score at as_of_date (that is always
instantaneous); it is used in is_divergence_persistent to judge whether
the divergence has held over time rather than being a single-day spike.

SECOND NORMALIZATION BEFORE CLASSIFYING (2026-07-20, see Methodology
Memo §5.9 and §7#8): although momentum_z and fundamental_composite_z
individually have σ=1 (by construction), their DIFFERENCE does not:
Var(z_mom - z_fund) = 2·(1-ρ), which is only 1 if ρ=0.5 exactly, and ρ
varies by sector and by date. In addition, fundamental_composite_z is
the MEAN of several buckets, so its own σ is already <1, which unbalances
the subtraction in favor of momentum. Practical consequence: comparing
divergence_score directly against a fixed threshold of "1.5" did not
correspond to "1.5 standard deviations of the real distribution of
divergences" and meant something different on every run. Now
compute_divergence_flags computes divergence_score for the ENTIRE
universe first, and only AFTERWARD re-normalizes it cross-sectionally
(cross_sectional_percentile, see stage1_factors/normalization.py) — it
is that re-normalized value (DivergenceFlag.divergence_score_cross_sectional),
not the raw divergence_score, that is compared against
watch_zscore_threshold/high_zscore_threshold in classify_divergence.
================================================================================
"""
from __future__ import annotations
from datetime import date

import pandas as pd

from config import DivergenceConfig
from schemas import BucketResult, DivergenceFlag, DivergenceLevel
from stage1_factors.normalization import cross_sectional_percentile


def compute_fundamental_composite_z(
    bucket_results: dict[str, BucketResult],
) -> dict[str, float]:
    """Aggregates the z-scores (size_neutralized_z) of the four Stage 1
    buckets into a single composite fundamental z-score per company.

    bucket_results must contain only the Stage 1 keys ("quality_growth",
    "innovation", "pipeline_probabilistic", "informed_sentiment");
    passing the momentum bucket here would be a usage error, since it
    would defeat the purpose of the comparison.

    Returns
    -------
    Dictionary {ticker: composite_fundamental_z}.
    """
    tickers: set[str] = set()
    for bucket in bucket_results.values():
        tickers.update(bucket.scores.keys())

    composite: dict[str, float] = {}
    for ticker in tickers:
        values = [
            bucket.scores[ticker].size_neutralized_z
            for bucket in bucket_results.values()
            if ticker in bucket.scores and bucket.scores[ticker].size_neutralized_z is not None
        ]
        composite[ticker] = float(pd.Series(values, dtype=float).mean()) if values else float("nan")
    return composite


def compute_divergence_score(momentum_z: float, fundamental_composite_z: float) -> float:
    """divergence_score = momentum_z - fundamental_composite_z.

    Returns
    -------
    Divergence value (positive: price ahead of fundamentals; negative:
    price behind).
    """
    return momentum_z - fundamental_composite_z


def classify_divergence(divergence_score_cross_sectional: float, cfg: DivergenceConfig) -> DivergenceLevel:
    """Classifies into NONE / WATCH / HIGH based on
    cfg.watch_zscore_threshold and cfg.high_zscore_threshold (in absolute
    value: a strong negative divergence is also HIGH).

    The argument must be divergence_score ALREADY RE-NORMALIZED
    cross-sectionally (see module note, "SECOND NORMALIZATION BEFORE
    CLASSIFYING"), not the raw divergence_score — compute_divergence_flags
    already handles this distinction correctly. Passing the raw value
    directly here would mean "1.5" no longer corresponds to 1.5 real
    standard deviations of the sector's divergence distribution.

    Both thresholds are starting heuristics (see the note at the top of
    the module), pending calibration with real usage data.

    Returns
    -------
    The corresponding DivergenceLevel.
    """
    if pd.isna(divergence_score_cross_sectional):
        return DivergenceLevel.NONE
    abs_score = abs(divergence_score_cross_sectional)
    if abs_score >= cfg.high_zscore_threshold:
        return DivergenceLevel.HIGH
    if abs_score >= cfg.watch_zscore_threshold:
        return DivergenceLevel.WATCH
    return DivergenceLevel.NONE


def is_divergence_persistent(
    divergence_score_history: pd.Series,
    cfg: DivergenceConfig,
) -> bool:
    """Checks whether the divergence has stayed above
    cfg.watch_zscore_threshold (in absolute value) consistently over
    cfg.tracking_window_days, rather than being a single-day spike.

    This is an additional, optional check on a company's historical
    divergence_score — it does not replace classify_divergence, which
    still evaluates the instantaneous cutoff at as_of_date.

    Parameters
    ----------
    divergence_score_history : series indexed by date with the company's
        historical divergence_score_cross_sectional (already
        cross-sectionally re-normalized on each date, same criterion as
        classify_divergence — not the raw divergence_score), with at
        least cfg.tracking_window_days of history available.

    Returns
    -------
    True if the divergence holds throughout the entire tracking window,
    False otherwise.
    """
    window = divergence_score_history.iloc[-cfg.tracking_window_days :]
    if len(window) < cfg.tracking_window_days:
        return False
    return bool((window.abs() >= cfg.watch_zscore_threshold).all())


def compute_divergence_flags(
    momentum_bucket: BucketResult,
    stage1_bucket_results: dict[str, BucketResult],
    cfg: DivergenceConfig,
) -> dict[str, DivergenceFlag]:
    """Orchestrates the full divergence flag calculation for the entire
    universe: compute_fundamental_composite_z over stage1_bucket_results
    -> compute_divergence_score against momentum_bucket's z ->
    RE-NORMALIZES divergence_score cross-sectionally over the whole
    universe (see module note, "SECOND NORMALIZATION BEFORE
    CLASSIFYING") -> classify_divergence on that re-normalized value,
    not on the raw one.

    Returns
    -------
    Dictionary {ticker: DivergenceFlag}. This result is consumed only by
    output/ranking_report.py; combination/risk_parity.py must not import
    this module.
    """
    fundamental_composite = compute_fundamental_composite_z(stage1_bucket_results)

    momentum_z_by_ticker: dict[str, float] = {}
    fundamental_z_by_ticker: dict[str, float] = {}
    raw_divergence: dict[str, float] = {}
    for ticker, factor_score in momentum_bucket.scores.items():
        momentum_z = (
            factor_score.size_neutralized_z
            if factor_score.size_neutralized_z is not None
            else float("nan")
        )
        fundamental_z = fundamental_composite.get(ticker, float("nan"))
        momentum_z_by_ticker[ticker] = momentum_z
        fundamental_z_by_ticker[ticker] = fundamental_z
        raw_divergence[ticker] = compute_divergence_score(momentum_z, fundamental_z)

    divergence_cross_sectional = cross_sectional_percentile(pd.Series(raw_divergence))

    result: dict[str, DivergenceFlag] = {}
    for ticker in momentum_bucket.scores:
        normalized = divergence_cross_sectional.get(ticker, float("nan"))
        result[ticker] = DivergenceFlag(
            ticker=ticker,
            as_of_date=momentum_bucket.as_of_date,
            momentum_z=momentum_z_by_ticker[ticker],
            fundamental_composite_z=fundamental_z_by_ticker[ticker],
            divergence_score=raw_divergence[ticker],
            divergence_score_cross_sectional=normalized,
            level=classify_divergence(normalized, cfg),
        )
    return result
