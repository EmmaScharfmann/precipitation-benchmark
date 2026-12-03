"""Critical success index: of all rain predicted or observed, how much was predicted where it fell?"""

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide, threshold_name


class CriticalSuccessIndex(Metric):
    """Hits / (hits + misses + false alarms) above each threshold, over every member. 1 is perfect, 0 no hit.

    It rewards predicting rain more often than observed, so read it with the frequency bias.
    """

    name = "csi"
    description = "Share of rain events, predicted or observed, that were predicted at the right place."

    def components(self, inputs):
        return {"contingency": inputs.contingency}

    def scores(self, sums, context):
        scores = {}
        for i, threshold in enumerate(context.thresholds):
            hits, misses, false_alarms, _ = sums["contingency"][i]
            scores[f"csi_{threshold_name(threshold)}"] = divide(hits, hits + misses + false_alarms)
        return scores
