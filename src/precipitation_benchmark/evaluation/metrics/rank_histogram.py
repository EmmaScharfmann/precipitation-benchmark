"""Rank histogram: is the ensemble's spread right?"""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric


class RankHistogram(Metric):
    """How often the observation falls below 0, 1, ..., M of the M members, in `scores.json`.

    Flat when the spread is right, U-shaped when it is too small. Ties, frequent with zeros, are broken at random with
    a fixed seed.

    Args:
        seed (`int`, *optional*, defaults to 0): seed of the random tie-breaking.
    """

    name = "rank_histogram"
    description = "Rank of the observation among the members (flat if the spread is right, in scores.json)."
    requires_ensemble = True

    def __init__(self, seed=0):
        self.seed = seed

    def components(self, inputs):
        rng = np.random.default_rng(self.seed)
        forecast = inputs.forecast + rng.random(inputs.forecast.shape) * 1e-6
        observed = inputs.observed + rng.random(inputs.observed.shape) * 1e-6
        below = (forecast < observed[:, None]).sum(1)
        ranks = [inputs.sum_over_space(below == rank) for rank in range(inputs.context.members + 1)]
        return {"rank_histogram_counts": np.stack(ranks, 1).astype(float)}

    def details(self, sums, context):
        return {"rank_histogram": sums["rank_histogram_counts"].astype(int).tolist()}
