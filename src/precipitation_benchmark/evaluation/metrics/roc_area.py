"""Area under the ROC curve: do the ensemble's probabilities separate rain from no rain?"""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, threshold_name


def roc_area(events, non_events):
    """Area under the ROC curve from counts of events and non-events per forecast probability level."""
    hits = np.concatenate([np.cumsum(events[::-1])[::-1], [0.0]]) / max(events.sum(), 1e-12)
    false = np.concatenate([np.cumsum(non_events[::-1])[::-1], [0.0]]) / max(non_events.sum(), 1e-12)
    return float(np.trapezoid(hits[::-1], false[::-1]))


class RocArea(Metric):
    """Area under the curve of hit rate against false alarm rate, over every probability level used as a warning.

    1 is perfect, 0.5 no better than chance. It only looks at how probabilities rank cases, not at their values.
    """

    name = "roc_area"
    description = "Whether the probabilities are higher where it rains than where it doesn't (0.5 is chance)."
    requires_ensemble = True

    def components(self, inputs):
        return {"probability_levels": inputs.probability_levels}

    def scores(self, sums, context):
        levels = sums["probability_levels"]
        return {
            f"roc_area_{threshold_name(threshold)}": roc_area(levels[i, :, 0], levels[i, :, 1])
            for i, threshold in enumerate(context.thresholds)
        }
