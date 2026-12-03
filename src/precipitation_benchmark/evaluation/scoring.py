"""Scores several metrics of one forecast at once, from shared per-case components."""

import numpy as np

from precipitation_benchmark.evaluation.bootstrap import resampled_sums, resampling_weights
from precipitation_benchmark.evaluation.metrics.utils import Inputs


def applicable(metrics, context):
    """The metrics that can be scored in this context (e.g. no FSS against gauges, no spread for one member)."""
    return [metric for metric in metrics if metric.applies(context)]


def case_components(metrics, inputs):
    """Per-case components of every metric, merged: metrics asking for the same shared quantity get it once.

    Raises:
        `ValueError`: when two metrics give different arrays under the same component name.
    """
    parts = {}
    for metric in metrics:
        for key, value in metric.components(inputs).items():
            if key in parts and parts[key] is not value and not np.array_equal(parts[key], value):
                raise ValueError(f"two metrics give different components named {key!r}; prefix them with the metric")
            parts[key] = value
    return parts


def scores_from_sums(metrics, sums, context):
    """Scores of every metric from components summed over cases: `dict(str, float)`."""
    scores = {}
    for metric in metrics:
        scores.update(metric.scores(sums, context))
    return {name: float(value) for name, value in scores.items()}


def scores_from_resampled(metrics, sums, context):
    """Scores for every row of `resampled_sums`: row 0 is the estimate, the others bootstrap samples.

    Returns:
        `dict(str, np.ndarray)`: one array of `len(rows)` values per score.
    """
    rows = len(next(iter(sums.values()))) if sums else 0
    estimates = [
        scores_from_sums(metrics, {key: value[row] for key, value in sums.items()}, context) for row in range(rows)
    ]
    return {name: np.array([estimate[name] for estimate in estimates]) for name in (estimates[0] if estimates else {})}


def score(metrics, forecast, reference, context, samples=0, block=1, seed=0):
    """Every applicable metric of one forecast against one reference, with bootstrap samples.

    Args:
        metrics (`list(Metric)`): metrics to score (see `metrics.select`).
        forecast (`np.ndarray` of shape `(case, member, ...)`): forecasts in mm, finite wherever `reference` is.
        reference (`np.ndarray` of shape `(case, ...)`): observations in mm, NaN where missing.
        context (`Context`): thresholds, neighbourhood sizes and grid type; the number of members is taken from
            `forecast`.
        samples (`int`, *optional*, defaults to 0): number of bootstrap samples.
        block (`int`, *optional*, defaults to 1): consecutive cases drawn together (see `resampling_weights`).
        seed (`int`, *optional*, defaults to 0): seed of the draws. The same seed gives the same draws for every
            forecast, reference and lead time, so differences between forecasts are paired and lead times can be
            pooled.

    Returns:
        `dict`: `draws` (per score, the estimate then the bootstrap samples), `sums` (the resampled components, to pool
        lead times), `context`, `details` (tables for `scores.json`) and `summary` (scores without interval).
    """
    inputs = Inputs(forecast, reference, context)
    context = inputs.context
    metrics = applicable(metrics, context)
    parts = case_components(metrics, inputs)
    sums = resampled_sums(parts, resampling_weights(len(forecast), samples, seed=seed, block=block))
    details, summary = {}, {}
    for metric in metrics:
        details.update(metric.details({key: value[0] for key, value in sums.items()}, context))
        summary.update(metric.summary(inputs))
    return {
        "draws": scores_from_resampled(metrics, sums, context),
        "sums": sums,
        "context": context,
        "metrics": [metric.name for metric in metrics],
        "details": details,
        "summary": summary,
    }
