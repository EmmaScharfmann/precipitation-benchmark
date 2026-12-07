# Metrics

The list of available metrics, with what each answers and the
scores it writes, is in [`__init__.py`](__init__.py), or from the command line:

```bash
uv run python scripts/list_metrics.py
```

A config scores every metric by default; `metrics: [rmse, crps, sedi]` picks some of them. Metrics that don't apply
are skipped (for example, FSS against rain gauges, ensemble metrics for single forecasts).

## How a metric is computed

A metric doesn't compute its score directly. It first stores, for each case (one forecast start date), a few
numbers that can be **added up**, and only then computes the score from their totals.

Take the RMSE. For each case, the metric stores two numbers: the sum of its squared errors, and how many points were
compared. The RMSE over any set of cases is then:

```
RMSE = sqrt( total of squared errors / total of points )
```

Why not store the RMSE of each case directly? Because RMSEs can't be combined: the RMSE of two cases is not the
average of their RMSEs. Sums can, simply by adding them. And the benchmark needs to combine cases in many ways:

- **the estimate:** all cases together;
- **confidence intervals:** hundreds of random resamples of the cases (the bootstrap);
- **daily scores:** the four 6-hour lead times of a day together.

With sums, each of these is just a different total of the same stored numbers, so it's cheap, and the metric never
has to know about resampling or pooling.

So a metric has two methods:

| Method | Receives | Returns | RMSE example |
|---|---|---|---|
| `components(inputs)` | the forecast and reference | numbers per case, as arrays whose first axis is the case | `{"count": ..., "squared_error": ...}` |
| `scores(sums, context)` | the same numbers, added up over a set of cases | named scores | `{"rmse_mm": sqrt(squared_error / count)}` |

The rule to remember: **components must be sums or counts**. A ratio, a mean or a quantile stored per case would
give wrong results once added up; compute those in `scores`, from the totals.

### What a metric receives

`inputs` (`Inputs` in [`utils.py`](utils.py)) holds:

- `inputs.forecast`, shaped `(case, member, ...)`, and `inputs.observed`, shaped `(case, ...)`, in mm. Points where
  the reference is missing are set to 0 in both, and marked `False` in `inputs.valid`.
- `inputs.sum_over_space(values)`, which sums any field shaped like `observed` over the valid points of each case.
  Most components are built with it.
- Quantities several metrics share, computed once:

  | Quantity | What it is |
  |---|---|
  | `count` | number of valid points per case |
  | `mean_error` | ensemble mean minus observation, at every point |
  | `squared_error` | sum of squared errors of the ensemble mean, per case |
  | `contingency` | hits, misses, false alarms and correct "no" per case and threshold, over all members |
  | `probability(threshold)` | share of members at or above the threshold, at every point |
  | `outcome(threshold)` | whether the observation is at or above the threshold, at every point |
  | `probability_levels` | events and non-events per case, threshold and forecast probability (0, 1/M, ..., 1) |

`context` gives the thresholds, the FSS sizes, the number of members, and whether the reference is a grid or gauges.

### Outputs that aren't scores with intervals

Two optional methods cover them:

- `details(sums, context)` returns tables for `scores.json`, computed from the totals over all cases: the reliability
  table, the rank histogram.
- `summary(inputs)` returns scores computed once on all cases, without interval, for things that can't be written as
  sums, such as quantiles (`intensity`).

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
           # Per case, two counts per threshold: rainy points missed, and rainy points in total.
           mean = inputs.forecast.mean(1)
           missed, wet = [], []
           for threshold in inputs.context.thresholds:
               missed.append(inputs.sum_over_space(inputs.outcome(threshold) & (mean < threshold)))
               wet.append(inputs.sum_over_space(inputs.outcome(threshold)))
           return {"wet_miss_missed": np.stack(missed, 1), "wet_miss_wet": np.stack(wet, 1)}

       def scores(self, sums, context):
           # The ratio is computed here, from the totals, not per case.
           return {
               f"wet_miss_{threshold_name(threshold)}": divide(sums["wet_miss_missed"][i], sums["wet_miss_wet"][i])
               for i, threshold in enumerate(context.thresholds)
           }
   ```

   - Use the shared quantities of `Inputs` when they exist.
   - Prefix new component names with the metric's name (`wet_miss_...`), so two metrics never use the same name for
     different things; the benchmark raises an error if they do.
   - Set `requires_ensemble = True` or `requires_grid = True` if the metric needs several members or maps.

2. **Register it** in `METRICS` in [`__init__.py`](__init__.py), and add a line to the table there.

3. **Test it** in `tests/test_metrics.py`, against a direct computation on synthetic data, and on a case whose value
   you know (a perfect forecast, a random one). The registry test checks that its name is documented and its scores
   don't collide with another metric's.

Its scores then appear in `scores.csv` and `scores_daily.csv`, with confidence intervals and differences to the
baseline, like every other metric.