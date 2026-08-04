"""
================================================================================
 SECTOR RANKER · combination/risk_parity.py
================================================================================
Combines the buckets (the four from Stage 1 + momentum) into the final
score using risk parity: each bucket is weighted by the inverse of its
own volatility, so that no bucket dominates the combined score simply
for being structurally noisier/more volatile than the others.

Momentum's weight is additionally capped by
config.MomentumConfig.bucket_weight_cap (see compute_risk_parity_weights /
compute_equal_weights) to preserve its confirmation role rather than a
ranking role, even if its volatility alone would assign it a larger
weight.

PROVISIONAL vs. CALIBRATED FALLBACK (determine_weighting_mode /
compute_baseline_weights): true risk parity requires historical
per-bucket scores to estimate volatility. Until
config.CombinationConfig.min_bucket_history_quarters quarters of
bucket_history have accumulated, an EQUAL WEIGHTS fallback is used
across the active buckets (schemas.WeightingMode.PROVISIONAL); once that
minimum is reached, true risk parity is used (WeightingMode.CALIBRATED).
The mode used in each run travels with every CombinedScore and must
reach the output table — the analyst needs to know whether they are
looking at a calibrated ranking or a still-provisional one.

ARCHETYPE (apply_archetype_weight_priors): on top of the base weights
(equal or risk-parity, depending on the mode above), the following is
applied PER COMPANY:
    - boolean per-bucket activation based on its archetype
      (config.ARCHETYPE_BUCKET_ACTIVATION) — a bucket inactive for that
      archetype is set to weight 0 and its weight is redistributed among
      the active ones;
    - a single attenuation (config.HYBRID_PIPELINE_ATTENUATION_FACTOR,
      0.5x) on pipeline_probabilistic, and ONLY for the
      "hybrid_transition" archetype.
There is no numeric weight table per (archetype, bucket) combination
beyond these two mechanisms.

This is the only point in Stage 1+momentum that produces the total
score; the divergence score (divergence/) and the legal/regulatory flag
(legal_risk/) are deliberately independent and are not part of this.
================================================================================
"""
from __future__ import annotations

import pandas as pd

from config import (
    ARCHETYPE_BUCKET_ACTIVATION,
    HYBRID_PIPELINE_ATTENUATION_FACTOR,
    CombinationConfig,
    MomentumConfig,
)
from schemas import Archetype, ArchetypeResult, BucketResult, CombinedScore, WeightingMode

# Canonical universe of buckets combined in the combination stage. Used
# as a fallback for bucket_names when bucket_history arrives empty (no
# history yet, PROVISIONAL mode), so as not to depend on the keys of a
# dict that may be empty.
#
# "pipeline_probabilistic" is deliberately left out (2026-07-13, see
# pipeline.py::run_sector_ranking, STATUS NOTE): there is no
# cross-sector Bloomberg source for that bucket yet, each sector will
# need its own implementation before it can be reactivated.
# config.ARCHETYPE_BUCKET_ACTIVATION and HYBRID_PIPELINE_ATTENUATION_FACTOR
# keep their entries for "pipeline_probabilistic" as-is (inert in the
# meantime, with no effect since the bucket does not appear in
# base_weights) so they don't need to be redone when it is reactivated.
_ALL_BUCKET_NAMES = [
    "quality_growth",
    "innovation",
    "informed_sentiment",
    "momentum",
]


def compute_bucket_volatility(
    bucket_history: dict[str, pd.DataFrame],
    lookback_window_days: int,
) -> dict[str, float]:
    """Estimates each bucket's volatility from its history of
    cross-sectional scores.

    FIXED (2026-07-20, see Methodology Memo §5.7 and §7#5): the previous
    implementation averaged scores ACROSS companies on each date
    (`history.mean(axis=1)`) and computed the standard deviation of that
    series over time. Since the cross-sectional score (percentile/z-score)
    has mean ≈0 by construction on each date, that series measured the
    numerical residual of which companies enter/leave the universe, NOT
    the factor's volatility — it is almost certainly zero or noise, not a
    risk metric.

    It is now computed, for each company (column), as the standard
    deviation of ITS OWN score time series within the window, and the
    MEDIAN of those individual per-company volatilities is taken (median,
    not mean, so that a single company with erratic one-off data doesn't
    dominate the bucket estimate). This measures how much a company's
    score in this bucket typically moves over time, which is a reasonable
    proxy for "how much noise/signal this factor has" — though it is
    still not the more rigorous alternative noted in the Memo (volatility
    of the returns of a long-short portfolio built on the bucket, which
    would require forward return data that is not currently passed to
    this function).

    Parameters
    ----------
    bucket_history : {bucket_name: historical score DataFrame}, with at
        least lookback_window_days of history available, rows = dates,
        columns = tickers.

    Returns
    -------
    Dictionary {bucket_name: estimated volatility}.
    """
    volatilities: dict[str, float] = {}
    for bucket_name, history in bucket_history.items():
        window = history.iloc[-lookback_window_days:]
        per_ticker_volatility = window.std(axis=0)
        volatilities[bucket_name] = float(per_ticker_volatility.median())
    return volatilities


def determine_weighting_mode(
    bucket_history: dict[str, pd.DataFrame],
    cfg: CombinationConfig,
) -> WeightingMode:
    """Decides whether there is enough history to calibrate true risk
    parity. Counts, for each bucket in bucket_history, how many quarters
    of history are available (using the bucket with the LEAST history,
    not the average, to be conservative); if that minimum is less than
    cfg.min_bucket_history_quarters, or if bucket_history is empty,
    returns PROVISIONAL. Otherwise, CALIBRATED.

    Returns
    -------
    WeightingMode.PROVISIONAL or WeightingMode.CALIBRATED.
    """
    if not bucket_history:
        return WeightingMode.PROVISIONAL

    min_quarters = min(
        len(pd.PeriodIndex(history.index, freq="Q").unique()) if not history.empty else 0
        for history in bucket_history.values()
    )
    if min_quarters < cfg.min_bucket_history_quarters:
        return WeightingMode.PROVISIONAL
    return WeightingMode.CALIBRATED


def compute_equal_weights(
    bucket_names: list[str],
    momentum_cfg: MomentumConfig,
) -> dict[str, float]:
    """PROVISIONAL mode fallback: distributes equal weight across all
    buckets in bucket_names EXCEPT momentum, which stays capped at
    momentum_cfg.bucket_weight_cap just as in compute_risk_parity_weights
    — momentum's confirmation role is respected in provisional mode too,
    not only once true risk parity is available.

    Returns
    -------
    Dictionary {bucket_name: weight}, summing to 1.0.
    """
    has_momentum = "momentum" in bucket_names
    other_buckets = [b for b in bucket_names if b != "momentum"]

    if has_momentum and other_buckets:
        momentum_weight = momentum_cfg.bucket_weight_cap
        equal_share = (1.0 - momentum_weight) / len(other_buckets)
        weights = {bucket: equal_share for bucket in other_buckets}
        weights["momentum"] = momentum_weight
        return weights
    if has_momentum:
        # Only momentum in bucket_names: there is nothing else to
        # redistribute to, so it keeps its full weight despite the cap.
        return {"momentum": 1.0}

    equal_share = 1.0 / len(other_buckets)
    return {bucket: equal_share for bucket in other_buckets}


def compute_risk_parity_weights(
    bucket_volatilities: dict[str, float],
    momentum_cfg: MomentumConfig,
) -> dict[str, float]:
    """Risk parity weights: weight_i ∝ 1 / volatility_i, normalized to
    sum to 1, with the "momentum" weight capped at
    momentum_cfg.bucket_weight_cap and the excess redistributed
    proportionally among the Stage 1 buckets.

    Returns
    -------
    Dictionary {bucket_name: weight}, summing to 1.0.
    """
    inverse_vol = {
        name: (1.0 / vol if vol and not pd.isna(vol) and vol > 0 else 0.0)
        for name, vol in bucket_volatilities.items()
    }
    total_inverse_vol = sum(inverse_vol.values())
    if total_inverse_vol == 0:
        # No bucket has an estimable valid volatility: fall back to
        # equal weights across all buckets received.
        equal_share = 1.0 / len(bucket_volatilities)
        return {name: equal_share for name in bucket_volatilities}

    raw_weights = {name: iv / total_inverse_vol for name, iv in inverse_vol.items()}

    if "momentum" not in raw_weights or raw_weights["momentum"] <= momentum_cfg.bucket_weight_cap:
        return raw_weights

    cap = momentum_cfg.bucket_weight_cap
    excess = raw_weights["momentum"] - cap
    other_buckets = {k: v for k, v in raw_weights.items() if k != "momentum"}
    total_other = sum(other_buckets.values())

    weights = {"momentum": cap}
    if total_other > 0:
        for name, w in other_buckets.items():
            weights[name] = w + excess * (w / total_other)
    else:
        # There are no other buckets to redistribute the excess to:
        # momentum keeps its full weight despite the cap.
        weights["momentum"] = raw_weights["momentum"]
    return weights


def compute_baseline_weights(
    bucket_history: dict[str, pd.DataFrame],
    cfg: CombinationConfig,
    momentum_cfg: MomentumConfig,
) -> tuple[dict[str, float], WeightingMode]:
    """Orchestrates the mode decision and the calculation of the base
    weights (equal across the whole sector, before applying the
    per-company archetype): determine_weighting_mode -> compute_equal_weights
    (if PROVISIONAL) or compute_bucket_volatility + compute_risk_parity_weights
    (if CALIBRATED).

    Returns
    -------
    Tuple (base_weights, weighting_mode). weighting_mode must propagate
    unchanged through to combine_buckets and from there to the output
    table.
    """
    mode = determine_weighting_mode(bucket_history, cfg)
    bucket_names = list(bucket_history.keys()) if bucket_history else _ALL_BUCKET_NAMES

    if mode == WeightingMode.PROVISIONAL:
        return compute_equal_weights(bucket_names, momentum_cfg), mode

    volatilities = compute_bucket_volatility(bucket_history, cfg.bucket_vol_lookback_days)
    return compute_risk_parity_weights(volatilities, momentum_cfg), mode


def apply_archetype_weight_priors(
    base_weights: dict[str, float],
    archetypes: dict[str, ArchetypeResult],
    activation_table: dict[str, dict[str, bool]] = ARCHETYPE_BUCKET_ACTIVATION,
    hybrid_pipeline_attenuation: float = HYBRID_PIPELINE_ATTENUATION_FACTOR,
) -> dict[str, dict[str, float]]:
    """For each company, adjusts base_weights (base weights, equal across
    the whole sector) according to its archetype, in only two steps:

        1. Sets to 0 the weight of any bucket marked False in
           activation_table[archetypes[ticker].archetype] (see
           config.ARCHETYPE_BUCKET_ACTIVATION).
        2. If the archetype is Archetype.HYBRID_TRANSITION, multiplies
           the weight of "pipeline_probabilistic" by
           hybrid_pipeline_attenuation (0.5x by default) before
           renormalizing.

    There is no numeric weight table per (archetype, bucket) beyond
    these two mechanisms. After applying both steps, renormalizes so the
    per-company result sums to 1 again.

    Parameters
    ----------
    base_weights : output of compute_baseline_weights (base weights,
        equal across the whole sector, whether PROVISIONAL or CALIBRATED).
    archetypes : {ticker: ArchetypeResult}, output of
        archetype.archetype_detection.detect_archetypes_for_universe.
    activation_table : defaults to config.ARCHETYPE_BUCKET_ACTIVATION.
    hybrid_pipeline_attenuation : defaults to
        config.HYBRID_PIPELINE_ATTENUATION_FACTOR.

    Returns
    -------
    Dictionary {ticker: {bucket_name: weight}}, a weight vector that
    sums to 1.0 for each company.
    """
    result: dict[str, dict[str, float]] = {}
    for ticker, archetype_result in archetypes.items():
        activation = activation_table[archetype_result.archetype.value]

        weights = {
            bucket: (weight if activation.get(bucket, True) else 0.0)
            for bucket, weight in base_weights.items()
        }

        if (
            archetype_result.archetype == Archetype.HYBRID_TRANSITION
            and "pipeline_probabilistic" in weights
        ):
            weights["pipeline_probabilistic"] *= hybrid_pipeline_attenuation

        total = sum(weights.values())
        if total > 0:
            weights = {bucket: w / total for bucket, w in weights.items()}
        result[ticker] = weights
    return result


def combine_buckets(
    bucket_results: dict[str, BucketResult],
    weights_by_ticker: dict[str, dict[str, float]],
    weighting_mode: WeightingMode,
) -> dict[str, CombinedScore]:
    """Combines, for each company, the size_neutralized_z of all buckets
    in bucket_results according to weights_by_ticker[ticker] (output of
    apply_archetype_weight_priors), producing the final combined_score.

    UPDATED (2026-07-20, see Methodology Memo §5.8 and §7#2): a bucket
    with no data available for a company (z=None/NaN — e.g. its fetch
    failed, or insufficient history) NO LONGER imputes 0.0 and continues
    to contribute with its full weight. In a percentile/z-score, 0 is the
    sector MEAN, not an absence of information: imputing it systematically
    biased any company with a missing bucket toward the center of the
    ranking. Instead, that company RENORMALIZES the weights of its
    AVAILABLE buckets so they sum to 1, and combines only with those.
    buckets_used records how many buckets actually went in, so the
    analyst knows that two companies with a different number of
    available buckets are not compared on exactly the same factor basis.

    If NO bucket has data available for a company, combined_score is NaN
    (there is nothing to combine) and weights_used/bucket_contributions
    are left empty.

    weighting_mode (output of compute_baseline_weights) is stamped
    unchanged into every CombinedScore.weighting_mode — it is the same
    for all companies in a given run (it depends on available history,
    not on the company), but it must travel with the result so the final
    table can display it.

    Unlike a scheme with a single global weight vector, here each
    company can have a different weighting across buckets, reflecting
    its archetype detected in Stage -1.

    Returns
    -------
    Dictionary {ticker: CombinedScore}, with weights_used (already
    renormalized over that company's available buckets),
    bucket_contributions, weighting_mode, and buckets_used populated for
    traceability (see schemas.CombinedScore).
    """
    result: dict[str, CombinedScore] = {}
    for ticker, weights in weights_by_ticker.items():
        available: dict[str, tuple[float, float]] = {}
        as_of_date = None
        for bucket_name, weight in weights.items():
            bucket = bucket_results.get(bucket_name)
            if bucket is None:
                continue
            if as_of_date is None:
                as_of_date = bucket.as_of_date
            factor_score = bucket.scores.get(ticker)
            z = factor_score.size_neutralized_z if factor_score is not None else None
            if z is None or pd.isna(z):
                continue
            available[bucket_name] = (weight, z)

        buckets_used = len(available)
        total_weight = sum(weight for weight, _ in available.values())

        if buckets_used == 0 or total_weight <= 0:
            result[ticker] = CombinedScore(
                ticker=ticker,
                as_of_date=as_of_date,
                combined_score=float("nan"),
                weights_used={},
                bucket_contributions={},
                weighting_mode=weighting_mode,
                buckets_used=0,
            )
            continue

        renormalized_weights = {name: weight / total_weight for name, (weight, _) in available.items()}
        contributions = {name: renormalized_weights[name] * z for name, (_, z) in available.items()}

        result[ticker] = CombinedScore(
            ticker=ticker,
            as_of_date=as_of_date,
            combined_score=sum(contributions.values()),
            weights_used=renormalized_weights,
            bucket_contributions=contributions,
            weighting_mode=weighting_mode,
            buckets_used=buckets_used,
        )
    return result
