"""Intensity: how often it rains and how heavy the heaviest rain is, in the forecast and in the reference."""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric


class Intensity(Metric):
    """Share of wet windows and high quantiles of all values, for the forecast (all members) and the reference.

    It compares the climate of the forecast with the reference's, wherever and whenever the rain falls. Quantiles are
    not sums over cases, so these scores are computed once, without a confidence interval.

    Args:
        wet_threshold (`float`, *optional*, defaults to 0.1): rain in mm above which a window counts as wet.
        quantiles (`tuple(float)`, *optional*, defaults to `(0.9, 0.99, 0.999)`): quantiles reported.
    """

    name = "intensity"
    description = "Share of wet windows and heavy-rain quantiles, in the forecast and the reference."

    def __init__(self, wet_threshold=0.1, quantiles=(0.9, 0.99, 0.999)):
        self.wet_threshold, self.quantiles = wet_threshold, quantiles

    def summary(self, inputs):
        values = inputs.forecast[np.broadcast_to(inputs.valid[:, None], inputs.forecast.shape)]
        truth = inputs.observed[inputs.valid]
        wet = f"wet_fraction_{self.wet_threshold:g}mm"
        result = {
            wet: float(np.mean(values >= self.wet_threshold)),
            f"reference_{wet}": float(np.mean(truth >= self.wet_threshold)),
        }
        for quantile in self.quantiles:
            result[f"q{quantile * 100:g}_mm"] = float(np.quantile(values, quantile))
            result[f"reference_q{quantile * 100:g}_mm"] = float(np.quantile(truth, quantile))
        return result
