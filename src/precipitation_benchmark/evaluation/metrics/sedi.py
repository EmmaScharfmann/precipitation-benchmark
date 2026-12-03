"""Symmetric extremal dependence index: how much rain is caught, against false alarms, even for rare events?"""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide, threshold_name


def sedi(hits, misses, false_alarms, correct_negatives):
    """Symmetric extremal dependence index from contingency counts; NaN when a rate is 0 or 1.

    SEDI = (log F - log H - log(1 - F) + log(1 - H)) / (log F + log H + log(1 - F) + log(1 - H)), with H the hit rate
    and F the false alarm rate (Ferro and Stephenson, 2011).
    """
    hit_rate = divide(hits, hits + misses)
    false_rate = divide(false_alarms, false_alarms + correct_negatives)
    if not (0 < hit_rate < 1 and 0 < false_rate < 1):
        return np.nan
    logs = np.log(false_rate), np.log(hit_rate), np.log(1 - false_rate), np.log(1 - hit_rate)
    return float((logs[0] - logs[1] - logs[2] + logs[3]) / sum(logs))


class SymmetricExtremalDependenceIndex(Metric):
    """SEDI above each threshold, over every member. 1 is perfect, 0 no skill.

    Unlike the CSI or ETS, it keeps its meaning as the event gets rarer, which suits heavy rain.
    """

    name = "sedi"
    description = "Rain (or heavy rain) caught, against false alarms; suited to rare events."

    def components(self, inputs):
        return {"contingency": inputs.contingency}

    def scores(self, sums, context):
        return {
            f"sedi_{threshold_name(threshold)}": sedi(*sums["contingency"][i])
            for i, threshold in enumerate(context.thresholds)
        }
