"""Reliability: when the ensemble says X%, does it rain X% of the time?"""

import numpy as np

from precipitation_benchmark.evaluation.metrics.utils import Metric, threshold_name


class Reliability(Metric):
    """Observed frequency of rain above each threshold, for each forecast probability level (0, 1/M, ..., 1).

    A table for reliability diagrams, in `scores.json`: a reliable forecast lies on the diagonal. It is the frequency
    bias broken down by probability level.
    """

    name = "reliability"
    description = "Observed frequency for each forecast probability (reliability diagrams, in scores.json)."
    requires_ensemble = True

    def components(self, inputs):
        return {"probability_levels": inputs.probability_levels}

    def details(self, sums, context):
        levels = sums["probability_levels"]
        probabilities = np.arange(context.members + 1) / context.members
        tables = {}
        for i, threshold in enumerate(context.thresholds):
            events, non_events = levels[i, :, 0], levels[i, :, 1]
            cases = events + non_events
            used = cases > 0
            tables[f"reliability_{threshold_name(threshold)}"] = {
                "count": cases.astype(int).tolist(),
                "forecast_probability": [float(p) if u else None for p, u in zip(probabilities, used)],
                "observed_frequency": [float(e / c) if c else None for e, c in zip(events, cases)],
            }
            tables[f"observed_frequency_{threshold_name(threshold)}"] = float(events.sum() / max(cases.sum(), 1))
        return {"reliability": tables}
