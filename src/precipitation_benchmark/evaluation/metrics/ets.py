"""Equitable threat score: the critical success index without the hits expected by chance."""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide, threshold_name


class EquitableThreatScore(Metric):
    """(hits - random hits) / (hits + misses + false alarms - random hits) above each threshold.

    Random hits are those a forecast with the same frequency of rain would get by chance. 1 is perfect, 0 no better
    than chance.
    """

    name = "ets"
    description = "Rain at the right place, corrected for hits expected by chance."

    def components(self, inputs):
        return {"contingency": inputs.contingency}

    def scores(self, sums, context):
        scores = {}
        for i, threshold in enumerate(context.thresholds):
            hits, misses, false_alarms, correct = sums["contingency"][i]
            total = hits + misses + false_alarms + correct
            random_hits = divide((hits + misses) * (hits + false_alarms), total)
            union = hits + misses + false_alarms
            value = divide(hits - random_hits, union - random_hits) if union else np.nan
            scores[f"ets_{threshold_name(threshold)}"] = value
        return scores
