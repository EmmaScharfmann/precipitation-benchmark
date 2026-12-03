"""Probability of detection and success ratio: the two axes of the performance diagram."""

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide, threshold_name


class Detection(Metric):
    """Probability of detection, hits / (hits + misses), and success ratio, hits / (hits + false alarms).

    The first is the share of observed rain that was predicted, the second the share of predicted rain that happened.
    Both are best at 1.
    """

    name = "detection"
    description = "Share of observed rain predicted, and share of predicted rain observed (performance diagram)."

    def components(self, inputs):
        return {"contingency": inputs.contingency}

    def scores(self, sums, context):
        scores = {}
        for i, threshold in enumerate(context.thresholds):
            hits, misses, false_alarms, _ = sums["contingency"][i]
            name = threshold_name(threshold)
            scores[f"probability_of_detection_{name}"] = divide(hits, hits + misses)
            scores[f"success_ratio_{name}"] = divide(hits, hits + false_alarms)
        return scores
