"""Fractions skill score: is the rain pattern right, forgiving small displacements?"""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import (
    Metric,
    divide,
    integral_image,
    threshold_name,
    window_sums,
)


class FractionsSkillScore(Metric):
    """FSS above each threshold and for each neighbourhood size (`fss_sizes_cells` in the config).

    Compares the share of cells above the threshold in a square neighbourhood around each cell, in each member and in
    the reference; only observed cells count. 1 is perfect, 0 no skill, and it grows with the neighbourhood (Roberts
    and Lean, 2008). Needs maps, so it is not scored against rain gauges, and is skipped when no size is set.
    """

    name = "fss"
    description = "Rain pattern right within a neighbourhood, for several neighbourhood sizes."
    requires_grid = True

    def applies(self, context):
        return super().applies(context) and bool(context.fss_sizes)

    def components(self, inputs):
        forecast, observed, valid = inputs.forecast, inputs.observed, inputs.valid
        thresholds, sizes = inputs.context.thresholds, inputs.context.fss_sizes
        exact = "float32" if valid[0].size < 2**24 else "float64"  # window counts stay exact in float32
        counts = {size: window_sums(integral_image(valid.astype(exact), exact), size) for size in sizes}
        keep = np.broadcast_to(valid[:, None], forecast.shape)
        numerator = np.zeros((forecast.shape[0], len(thresholds), len(sizes)))
        denominator = np.zeros_like(numerator)
        for i, threshold in enumerate(thresholds):
            predicted = integral_image(((forecast >= threshold) & keep).astype(exact), exact)
            happened = integral_image(((observed >= threshold) & valid).astype(exact), exact)
            for j, size in enumerate(sizes):
                with np.errstate(invalid="ignore", divide="ignore"):
                    b = np.where(counts[size] > 0, window_sums(happened, size) / counts[size], 0.0)[:, None]
                    a = np.where(counts[size][:, None] > 0, window_sums(predicted, size) / counts[size][:, None], 0.0)
                numerator[:, i, j] = np.where(keep, (a - b) ** 2, 0.0).sum((1, 2, 3))
                denominator[:, i, j] = np.where(keep, a**2 + b**2, 0.0).sum((1, 2, 3))
        return {"fss_numerator": numerator, "fss_denominator": denominator}

    def scores(self, sums, context):
        scores = {}
        for i, threshold in enumerate(context.thresholds):
            for j, size in enumerate(context.fss_sizes):
                ratio = divide(sums["fss_numerator"][i, j], sums["fss_denominator"][i, j])
                scores[f"fss_{threshold_name(threshold)}_{size}cells"] = 1 - ratio
        return scores
