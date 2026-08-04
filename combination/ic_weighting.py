"""
================================================================================
 SECTOR RANKER · combination/ic_weighting.py
================================================================================
FUTURE EXTENSION POINT, NOT IMPLEMENTED.

Once enough panel history exists (scores for each bucket across multiple
dates x multiple companies, along with their realized forward returns),
this module could replace combination/risk_parity.py as the weighting
scheme: instead of weighting by risk parity (inverse of bucket
volatility), buckets would be weighted by each bucket's historical
Information Coefficient (IC) — how well each bucket has actually
predicted forward returns within the sector.

While config.CombinationConfig.use_ic_weighting remains False, pipeline.py
must not call the functions in this file. The signatures already exist so
that enabling this path in the future is a configuration change, not an
architectural redesign.
================================================================================
"""
from __future__ import annotations

import pandas as pd

from schemas import BucketResult, CombinedScore


def compute_information_coefficient(
    bucket_score_history: dict[str, pd.DataFrame],
    forward_return_history: pd.DataFrame,
    min_periods: int,
) -> dict[str, float]:
    """Computes the historical Information Coefficient of each bucket: the
    correlation (typically rank-correlation / Spearman) between the
    bucket's size_neutralized_z at date t and the company's forward
    return between t and t+horizon, aggregated over the entire available
    panel history.

    Requires bucket_score_history and forward_return_history to have at
    least min_periods observations — otherwise the estimated IC is not
    reliable and should not be used for weighting.

    Status: NOT IMPLEMENTED. Prepared as an extension point until
    sufficient panel history is available (see
    config.CombinationConfig.use_ic_weighting).
    """
    raise NotImplementedError(
        "IC weighting is not implemented: it requires sufficient panel "
        "history of per-bucket scores and forward returns. Use "
        "combination/risk_parity.py in the meantime."
    )


def compute_ic_weighted_combination(
    bucket_results: dict[str, BucketResult],
    ic_by_bucket: dict[str, float],
) -> dict[str, CombinedScore]:
    """Combines the buckets, weighting each one proportionally to its
    historical IC (compute_information_coefficient) instead of by risk
    parity. Same output shape as combination.risk_parity.combine_buckets,
    so pipeline.py can swap one scheme for the other without changes to
    the rest of the flow.

    Status: NOT IMPLEMENTED.
    """
    raise NotImplementedError(
        "IC weighting is not implemented. See compute_information_coefficient."
    )
