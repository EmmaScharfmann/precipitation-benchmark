"""Frequency bias: is rain above a threshold predicted as often as it happens?"""

from precipitation_benchmark.evaluation.metrics.utils import Metric, divide, threshold_name


class FrequencyBias(Metric):
    """(hits + false alarms) / (hits + misses) above each threshold, over every member.

    1 is perfect; below 1, the event is predicted too rarely, above 1 too often. It ignores where and when.
    """

    name = "frequency_bias"
    description = "How often rain above each threshold is predicted, divided by how often it happens (1 is ideal)."

    def components(self, inputs):
        return {"contingency": inputs.contingency}

    def scores(self, sums, context):
        scores = {}
        for i, threshold in enumerate(context.thresholds):
            hits, misses, false_alarms, _ = sums["contingency"][i]
            scores[f"frequency_bias_{threshold_name(threshold)}"] = divide(hits + false_alarms, hits + misses)
        return scores
