"""
================================================================================
 SECTOR RANKER · stage1_factors/normalization.py
================================================================================
Shared utilities for the Stage 1 buckets (quality_growth, innovation,
informed_sentiment, momentum): robust cross-sectional normalization and
size (market cap) neutralization.

UPDATED (2026-07-20, see Methodology Memo §5.1 and §7#1): the actual
cross section this module works with is universes of ~30-40 companies,
not hundreds. At that size, the z-score has two simultaneous problems:
(a) the sample mean and standard deviation are themselves noisy
estimates (with n=30, the standard error of σ is ~13%), and (b)
winsorizing at the 1st/99th percentile protects against nothing — with
n=30, quantile(0.01) interpolates between the two lowest observations,
so the outlier it's meant to neutralize is barely clipped.

The replacement is cross_sectional_percentile: instead of (value - mean)
/ σ, it uses each company's percentile RANK (robust to tails/outliers by
construction, since it only depends on order, not magnitude) and
transforms it via the inverse standard normal (norm.ppf) to keep a
z-like scale (unbounded, mean ~0, σ~1) — so the rest of the pipeline
(neutralize_by_size, which needs a continuous variable for the
regression, and the combination stage, which expects magnitudes
comparable across buckets) keeps working unchanged. This technique is
known in statistics as "normal scores" or the Van der Waerden
transformation.

winsorize() has been REMOVED: since the result depends only on order
(rank), an order-preserving clip has no effect at all on
cross_sectional_percentile — it would be dead code that appears to
protect against outliers without protecting anything.
cross_sectional_zscore() is kept available in case some future consumer
explicitly needs a raw z-score (no bucket in this module uses it
anymore), but normalize_factor and the buckets no longer use it to
combine sub-scores or for final normalization.
================================================================================
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm


def cross_sectional_zscore(values: pd.Series) -> pd.Series:
    """Computes the z-score of each company relative to the distribution
    of values within the same cross section (same sector, same date).

    Kept as a general-purpose utility, but is NO LONGER this module's
    internal normalization mechanism (see cross_sectional_percentile and
    the header note) — sensitive to outliers and noisy with small n.

    If the standard deviation of values is 0 or undefined (e.g. a
    single-company universe, or all values identical), returns a series
    of zeros instead of dividing by 0 — there's no cross-sectional signal
    to extract in that case.

    Returns
    -------
    Series of z-scores, mean 0 and standard deviation 1 over the given
    universe.
    """
    std = values.std()
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=values.index)
    return (values - values.mean()) / std


def cross_sectional_percentile(values: pd.Series) -> pd.Series:
    """Robust alternative to cross_sectional_zscore for small universes
    (see the module header note): percentile rank transformed via the
    inverse standard normal ("normal scores"), instead of (value - mean)
    / σ.

    Depends only on the ORDER of values, not their magnitude, so by
    construction it's immune to a single outlier (a 400% margin from an
    asset sale doesn't distort the other companies, unlike the z-score).
    The (rank - 0.5) / n adjustment, instead of rank / n, keeps the
    best/worst company in the sample from landing exactly at percentile
    1.0/0.0, where norm.ppf diverges to ±∞.

    NaN in values is preserved (does not participate in the ranking or
    receive a percentile). With fewer than 2 non-null values, returns 0.0
    for all — there's no cross-sectional signal with a single data point.

    Returns
    -------
    Series of "normal scores", same index as values, unbounded, mean ~0
    and σ~1 over the given universe.
    """
    valid = values.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=values.index)

    n = len(valid)
    percentile = (valid.rank(method="average") - 0.5) / n
    scores = pd.Series(norm.ppf(percentile), index=valid.index)
    return scores.reindex(values.index)


def neutralize_by_size(
    factor_values: pd.Series,
    market_cap: pd.Series,
) -> pd.Series:
    """Removes the component of the factor linearly explained by company
    size, so the bucket doesn't end up being a proxy for "is big" or "is
    small".

    Cross-sectional regression (simple OLS, with intercept) of
    factor_values on ln(market_cap); returns the residuals, which by
    construction no longer correlate with size. Fit only over companies
    with both values non-null; if there are fewer than 3 (the minimum for
    a single-variable regression to have any degree of freedom), returns
    NaN for the whole universe instead of an unreliable fit.

    Parameters
    ----------
    factor_values : series indexed by ticker (normally already passed
        through cross_sectional_percentile).
    market_cap : series indexed by ticker with market capitalization on
        the same date (same universe/index as factor_values).

    Returns
    -------
    Series of residuals, same index as factor_values. NaN where
    factor_values or market_cap were NaN/non-positive (undefined ln).
    """
    log_cap = np.log(market_cap.where(market_cap > 0))
    paired = pd.DataFrame({"factor": factor_values, "log_cap": log_cap}).dropna()

    if len(paired) < 3:
        return pd.Series(float("nan"), index=factor_values.index)

    slope, intercept = np.polyfit(paired["log_cap"], paired["factor"], deg=1)
    fitted = intercept + slope * log_cap
    return factor_values - fitted


def normalize_factor(
    raw_values: pd.Series,
    market_cap: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Complete Stage 1 factor normalization pipeline:
    cross_sectional_percentile -> neutralize_by_size ->
    cross_sectional_percentile (second pass, so the final result has a
    z-like scale again after neutralizing).

    Returns
    -------
    Tuple (cross_sectional_z, size_neutralized_z), both series indexed by
    ticker — the two fields that populate schemas.FactorScore. The
    variable naming is kept ("z") for compatibility with
    schemas.FactorScore, even though since 2026-07-20 the internal
    mechanism is the transformed percentile rank
    (cross_sectional_percentile), not the raw z-score.
    """
    cross_sectional_z = cross_sectional_percentile(raw_values)
    neutralized = neutralize_by_size(cross_sectional_z, market_cap)
    size_neutralized_z = cross_sectional_percentile(neutralized)
    return cross_sectional_z, size_neutralized_z
