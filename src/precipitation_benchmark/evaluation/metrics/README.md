# Metrics

Each metric is one file in this folder, with one class. The list of available metrics, with what each answers and the
scores it writes, is in [`__init__.py`](__init__.py), or from the command line:

```bash
uv run python scripts/list_metrics.py
```

A config scores every metric by default; `metrics: [rmse, crps, sedi]` picks some of them. Metrics that don't apply
are skipped: FSS against rain gauges, ensemble metrics for single forecasts.

## How a metric is computed

To get confidence intervals cheaply, every metric is computed in two steps:

1. **`components(inputs)`** reduces each case (one forecast start date) to a few numbers: a sum of squared errors,
   counts of hits and misses... Each is an array whose first axis is the case.
2. **`scores(sums, context)`** turns those numbers, summed over a set of cases, into named scores.

The benchmark then sums the components over the cases once for the estimate and once per bootstrap sample, and adds
them over the lead times of a day for daily scores. So a metric never deals with resampling or pooling itself.

`inputs` (`Inputs` in [`utils.py`](utils.py)) holds the forecast `(case, member, ...)` and the reference
`(case, ...)`, with unobserved points set to 0 and marked in `inputs.valid`, and quantities several metrics share:
`count`, `mean_error`, `squared_error`, `contingency` (hits, misses, false alarms and correct negatives per threshold),
`probability(threshold)`, `outcome(threshold)` and `probability_levels`. `inputs.sum_over_space(values)` sums any
field over the observed points of each case. `context` gives the thresholds, FSS sizes, number of members and whether
the reference is a grid.

Two more hooks exist for outputs that aren't sums over cases: `details` returns tables for `scores.json` (reliability,
rank histogram), and `summary` returns scores computed once without interval, such as quantiles (intensity).

## Adding a metric

1. **Write the class** in a new file, e.g. `wet_miss.py`:

   ```python
   """Missed rain: how much of the observed rain does the ensemble mean miss?"""

   import numpy as np

   from precipitation_benchmark.evaluation.metrics.utils import Metric, divide, threshold_name


   class WetMiss(Metric):
       """Share of observed rain above each threshold where the ensemble mean is below it. Lower is better."""

       name = "wet_miss"
       description = "Share of observed rain above each threshold that the ensemble mean misses."

       def components(self, inputs):
           mean = inputs.forecast.mean(1)
           missed, wet = [], []
           for threshold in inputs.context.thresholds:
               missed.append(inputs.sum_over_space(inputs.outcome(threshold) & (mean < threshold)))
               wet.append(inputs.sum_over_space(inputs.outcome(threshold)))
           return {"wet_miss_missed": np.stack(missed, 1), "wet_miss_wet": np.stack(wet, 1)}

       def scores(self, sums, context):
           return {
               f"wet_miss_{threshold_name(threshold)}": divide(sums["wet_miss_missed"][i], sums["wet_miss_wet"][i])
               for i, threshold in enumerate(context.thresholds)
           }
   ```

   Keep the components to sums or counts: anything else, such as a ratio or a quantile, gives wrong results once
   cases are summed. Use the shared quantities of `Inputs` when they exist; prefix new component names with the
   metric's name, so two metrics never use the same name for different things (the benchmark raises an error if they
   do). Set `requires_ensemble = True` or `requires_grid = True` if the metric needs several members or maps.

2. **Register it** in `METRICS` in [`__init__.py`](__init__.py), and add a line to the table there.

3. **Test it** in `tests/test_metrics.py`, against a direct computation on synthetic data, and on a case whose value
   you know (a perfect forecast, a random one). The registry test checks that its name is documented and its scores
   don't collide with another metric's.

Its scores then appear in `scores.csv` and `scores_daily.csv`, with confidence intervals and differences to the
baseline, like every other metric.
