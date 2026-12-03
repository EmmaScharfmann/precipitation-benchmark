"""Spread-skill ratio: is the ensemble's spread as large as its error?"""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide


class SpreadSkillRatio(Metric):
    """Ensemble spread divided by the RMSE of the ensemble mean. 1 is ideal; below 1, the ensemble is overconfident.

    The spread is corrected for the finite number of members, sqrt((M + 1) / M) times the mean member variance.
    """

    name = "spread_skill"
    description = "Ensemble spread / error of the ensemble mean: 1 is ideal, below 1 overconfident."
    requires_ensemble = True

    def components(self, inputs):
        return {
            "count": inputs.count,
            "squared_error": inputs.squared_error,
            "spread_skill_variance": inputs.sum_over_space(inputs.forecast.var(1, ddof=1)),
        }

    def scores(self, sums, context):
        members = context.members
        spread = np.sqrt(divide(sums["spread_skill_variance"], sums["count"]) * (members + 1) / members)
        rmse = np.sqrt(divide(sums["squared_error"], sums["count"]))
        return {"spread_skill_ratio": divide(spread, rmse)}
