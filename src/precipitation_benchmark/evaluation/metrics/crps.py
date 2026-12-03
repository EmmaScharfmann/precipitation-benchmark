"""Continuous ranked probability score: how close the whole ensemble is to what happened."""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide


def pointwise_crps(forecast, reference):
    """Fair and finite-ensemble CRPS at every point, from members along axis 1.

    The finite-ensemble CRPS scores the ensemble as it is; the fair CRPS estimates the score of an ensemble with
    infinitely many members drawn the same way, so ensembles of different sizes can be compared.

    Args:
        forecast (`np.ndarray` of shape `(case, member, ...)`): forecasts in mm.
        reference (`np.ndarray` of shape `(case, ...)`): observations in mm.

    Returns:
        `tuple(np.ndarray, np.ndarray)`: fair and finite-ensemble CRPS, shaped like `reference`. With one member, both
        are the absolute error.
    """
    members = forecast.shape[1]
    error = np.abs(forecast - reference[:, None]).mean(1)
    if members == 1:
        return error, error
    ordered = np.sort(forecast, axis=1)
    weights = (2 * np.arange(members) - members + 1).reshape(1, -1, *[1] * (forecast.ndim - 2))
    half_spread = (weights * ordered).sum(1) / members**2  # E|X - X'| / 2
    return error - half_spread * members / (members - 1), error - half_spread


class ContinuousRankedProbabilityScore(Metric):
    """CRPS in mm: E|X - y| - E|X - X'| / 2 over the members X. Lower is better.

    It penalizes both an ensemble far from the observation and one that is too vague. For a single forecast, it is the
    mean absolute error. `crps_mm` is the fair version, `ensemble_crps_mm` the finite-ensemble one.
    """

    name = "crps"
    description = "How close the ensemble is to what happened, spread included (mm)."

    def components(self, inputs):
        fair, finite = pointwise_crps(inputs.forecast, inputs.observed)
        return {
            "count": inputs.count,
            "crps_fair": inputs.sum_over_space(fair),
            "crps_ensemble": inputs.sum_over_space(finite),
        }

    def scores(self, sums, context):
        return {
            "crps_mm": divide(sums["crps_fair"], sums["count"]),
            "ensemble_crps_mm": divide(sums["crps_ensemble"], sums["count"]),
        }
