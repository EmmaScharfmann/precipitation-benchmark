"""Every metric the benchmark can score, one per file, registered in `METRICS`.

| Name | Question | Scores |
|---|---|---|
| `bias` | Too wet or too dry on average? | `bias_mm` |
| `mae` | Average error of the ensemble mean? | `mae_mm` |
| `rmse` | Typical error of the ensemble mean, large errors weighing more? | `rmse_mm` |
| `crps` | How close is the whole ensemble to what happened? | `crps_mm`, `ensemble_crps_mm` |
| `spread_skill` | Is the spread as large as the error? (ensembles) | `spread_skill_ratio` |
| `brier` | Is the chance of rain above a threshold right? | `brier_<t>mm` |
| `csi` | Rain predicted where it fell? | `csi_<t>mm` |
| `ets` | Same, without the hits expected by chance? | `ets_<t>mm` |
| `sedi` | Rain caught against false alarms, also for rare events? | `sedi_<t>mm` |
| `frequency_bias` | Rain above a threshold predicted as often as it happens? | `frequency_bias_<t>mm` |
| `detection` | Share of rain detected, and of predicted rain observed? | `probability_of_detection_<t>mm`, |
|  |  | `success_ratio_<t>mm` |
| `roc_area` | Probabilities higher where it rains? (ensembles) | `roc_area_<t>mm` |
| `fss` | Rain pattern right within a neighbourhood? (maps) | `fss_<t>mm_<n>cells` |
| `intensity` | How often it rains, how heavy the heaviest rain is? | `wet_fraction_0.1mm`, `q99.9_mm`, ... |
| `reliability` | When it says X%, does it rain X% of the time? (ensembles) | table in `scores.json` |
| `rank_histogram` | Is the ensemble's spread right? (ensembles) | table in `scores.json` |

`<t>` is each threshold of `thresholds_mm` and `<n>` each size of `fss_sizes_cells`. A config can pick metrics with
`metrics: [rmse, crps, sedi]`; by default, all of them are scored. See `README.md` in this folder to add one.
"""

from precipitation_benchmark.evaluation.metrics.bias import Bias
from precipitation_benchmark.evaluation.metrics.brier import BrierScore
from precipitation_benchmark.evaluation.metrics.crps import ContinuousRankedProbabilityScore
from precipitation_benchmark.evaluation.metrics.csi import CriticalSuccessIndex
from precipitation_benchmark.evaluation.metrics.detection import Detection
from precipitation_benchmark.evaluation.metrics.ets import EquitableThreatScore
from precipitation_benchmark.evaluation.metrics.frequency_bias import FrequencyBias
from precipitation_benchmark.evaluation.metrics.fss import FractionsSkillScore
from precipitation_benchmark.evaluation.metrics.intensity import Intensity
from precipitation_benchmark.evaluation.metrics.mae import MeanAbsoluteError
from precipitation_benchmark.evaluation.metrics.rank_histogram import RankHistogram
from precipitation_benchmark.evaluation.metrics.reliability import Reliability
from precipitation_benchmark.evaluation.metrics.rmse import RootMeanSquareError
from precipitation_benchmark.evaluation.metrics.roc_area import RocArea
from precipitation_benchmark.evaluation.metrics.sedi import SymmetricExtremalDependenceIndex
from precipitation_benchmark.evaluation.metrics.spread_skill import SpreadSkillRatio
from precipitation_benchmark.evaluation.metrics.utils import DEFAULT_FSS_SIZES, DEFAULT_THRESHOLDS, Context, Metric


METRICS = {
    metric.name: metric
    for metric in (
        Bias(),
        MeanAbsoluteError(),
        RootMeanSquareError(),
        ContinuousRankedProbabilityScore(),
        SpreadSkillRatio(),
        BrierScore(),
        CriticalSuccessIndex(),
        EquitableThreatScore(),
        SymmetricExtremalDependenceIndex(),
        FrequencyBias(),
        Detection(),
        RocArea(),
        FractionsSkillScore(),
        Intensity(),
        Reliability(),
        RankHistogram(),
    )
}


def select(names=None):
    """The registered metrics with the given names, in registry order, or all of them when `names` is None.

    Raises:
        `ValueError`: for a name that is not registered.
    """
    if names is None:
        return list(METRICS.values())
    unknown = sorted(set(names) - set(METRICS))
    if unknown:
        raise ValueError(f"unknown metrics {unknown}; available: {list(METRICS)}")
    return [metric for name, metric in METRICS.items() if name in names]


__all__ = ["METRICS", "DEFAULT_FSS_SIZES", "DEFAULT_THRESHOLDS", "Context", "Metric", "select"]
