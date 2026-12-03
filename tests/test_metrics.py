"""Metrics: values against direct computations and known cases, the registry, and confidence intervals."""

import numpy as np
import pytest
from scipy.ndimage import uniform_filter

from precipitation_benchmark.evaluation import metrics, scoring
from precipitation_benchmark.evaluation.bootstrap import add_sums, interval, resampled_sums, resampling_weights
from precipitation_benchmark.evaluation.metrics.sedi import sedi
from precipitation_benchmark.evaluation.metrics.utils import Context, Inputs, Metric, box_sums


THRESHOLDS = (1.0, 5.0)
SIZES = (1, 3, 7)


def rain(seed, shape):
    rng = np.random.default_rng(seed)
    return rng.gamma(0.4, 3, shape) * (rng.random(shape) > 0.4)


def estimate(forecast, reference, sizes=SIZES, gridded=True, names=None):
    context = Context(THRESHOLDS, sizes, gridded=gridded)
    return {
        name: values[0]
        for name, values in scoring.score(metrics.select(names), forecast, reference, context)["draws"].items()
    }


def test_box_sums_match_a_direct_window_sum():
    values = np.random.default_rng(0).random((2, 9, 11))
    sums = box_sums(values, 5)
    assert sums[1, 4, 5] == pytest.approx(values[1, 2:7, 3:8].sum())
    assert sums[0, 0, 0] == pytest.approx(values[0, :3, :3].sum())  # clipped at the corner
    assert np.allclose(sums / 25, uniform_filter(values, (1, 5, 5), mode="constant"))


def test_scores_equal_direct_computations():
    forecast, reference = rain(1, (6, 5, 20, 24)), rain(2, (6, 20, 24))
    reference[:, :3] = np.nan
    scores = estimate(forecast, reference)
    ok = np.isfinite(reference)
    error = forecast.mean(1)[ok] - reference[ok]
    assert scores["rmse_mm"] == pytest.approx(np.sqrt((error**2).mean()))
    assert scores["bias_mm"] == pytest.approx(error.mean())
    members = forecast.shape[1]
    skill = np.abs(forecast - reference[:, None]).mean(1)[ok].mean()
    pairs = np.abs(forecast[:, :, None] - forecast[:, None, :]).sum((1, 2))[ok].mean()
    assert scores["crps_mm"] == pytest.approx(skill - pairs / (2 * members * (members - 1)))
    predicted, observed = forecast >= 5, np.broadcast_to((reference >= 5)[:, None], forecast.shape)
    valid = np.broadcast_to(ok[:, None], forecast.shape)
    hits, misses, false = [
        np.sum(a & b & valid) for a, b in ((predicted, observed), (~predicted, observed), (predicted, ~observed))
    ]
    assert scores["csi_5mm"] == pytest.approx(hits / (hits + misses + false))
    assert scores["frequency_bias_5mm"] == pytest.approx((hits + false) / (hits + misses))
    chance = (forecast >= 1).mean(1)[ok]
    assert scores["brier_1mm"] == pytest.approx(np.mean((chance - (reference[ok] >= 1)) ** 2))
    for size in SIZES:  # fractions of rainy observed cells in each neighbourhood, with scipy
        window = (1, 1, size, size)
        count = uniform_filter(valid.astype(float), window, mode="constant")
        a = uniform_filter((predicted & valid).astype(float), window, mode="constant") / np.where(count > 0, count, 1)
        b = uniform_filter((observed & valid).astype(float), window, mode="constant") / np.where(count > 0, count, 1)
        expected = 1 - ((a - b) ** 2)[valid].mean() / (a**2 + b**2)[valid].mean()
        assert scores[f"fss_5mm_{size}cells"] == pytest.approx(expected)


def test_known_values_for_perfect_and_random_forecasts():
    reference = rain(3, (40, 15, 15))
    perfect = estimate(np.repeat(reference[:, None], 4, 1), reference)
    assert perfect["roc_area_1mm"] == pytest.approx(1.0) and perfect["ets_1mm"] == pytest.approx(1.0)
    assert perfect["fss_5mm_1cells"] == pytest.approx(1.0) and perfect["crps_mm"] == pytest.approx(0.0)
    independent = estimate(rain(4, (40, 8, 15, 15)), reference)
    assert independent["roc_area_1mm"] == pytest.approx(0.5, abs=0.03)
    assert independent["ets_1mm"] == pytest.approx(0.0, abs=0.03)


def test_calibrated_ensemble_has_flat_ranks_spread_equal_to_skill_and_reliable_probabilities():
    rng = np.random.default_rng(5)
    centre = rng.normal(5, 2, (200, 1, 30))
    members = centre + rng.normal(0, 1, (200, 10, 30))
    truth = centre[:, 0] + rng.normal(0, 1, (200, 30))  # drawn like one more member
    result = scoring.score(metrics.select(), members, truth, Context(THRESHOLDS, gridded=False))
    ranks = np.array(result["details"]["rank_histogram"])
    assert ranks.min() > 0.8 * ranks.mean() and ranks.max() < 1.2 * ranks.mean()
    assert result["draws"]["spread_skill_ratio"][0] == pytest.approx(1.0, abs=0.05)
    table = result["details"]["reliability"]["reliability_5mm"]
    for probability, frequency, count in zip(
        table["forecast_probability"], table["observed_frequency"], table["count"]
    ):
        if count > 300:
            assert frequency == pytest.approx(probability, abs=0.1)


def test_sedi_against_a_hand_computed_value():
    expected = (np.log(0.1) - np.log(0.6) - np.log(0.9) + np.log(0.4)) / (
        np.log(0.1) + np.log(0.6) + np.log(0.9) + np.log(0.4)
    )
    assert sedi(60, 40, 10, 90) == pytest.approx(expected)
    assert np.isnan(sedi(0, 10, 5, 5))


def test_registry_lists_every_metric_with_distinct_names_and_scores():
    assert len(metrics.METRICS) == len({metric.name for metric in metrics.METRICS.values()})
    for name, metric in metrics.METRICS.items():
        assert name and metric.description and f"`{name}`" in metrics.__doc__  # documented in the table
    scores = scoring.score(metrics.select(), rain(6, (5, 3, 8, 8)), rain(7, (5, 8, 8)), Context(THRESHOLDS, SIZES))[
        "draws"
    ]
    per_metric = [
        set(scoring.score([metric], rain(6, (5, 3, 8, 8)), rain(7, (5, 8, 8)), Context(THRESHOLDS, SIZES))["draws"])
        for metric in metrics.select()
    ]
    assert sum(map(len, per_metric)) == len(scores)  # no two metrics give a score of the same name
    with pytest.raises(ValueError, match="unknown metrics"):
        metrics.select(["rmse", "nope"])


def test_requirements_skip_metrics_that_do_not_apply():
    single = estimate(rain(8, (5, 1, 8, 8)), rain(9, (5, 8, 8)))
    assert "rmse_mm" in single and "spread_skill_ratio" not in single and "roc_area_1mm" not in single
    gauges = estimate(rain(8, (5, 4, 20)), rain(9, (5, 20)), gridded=False)
    assert "sedi_1mm" in gauges and not any(name.startswith("fss") for name in gauges)
    assert set(estimate(rain(8, (5, 4, 8, 8)), rain(9, (5, 8, 8)), names=["rmse", "sedi"])) == {
        "rmse_mm",
        "sedi_1mm",
        "sedi_5mm",
    }


def test_a_new_metric_only_needs_components_and_scores():
    class WetMiss(Metric):  # share of observed rain above 1 mm missed by the ensemble mean
        name = "wet_miss"
        description = "Share of observed rain above 1 mm that the ensemble mean misses."

        def components(self, inputs):
            missed = inputs.outcome(1.0) & (inputs.forecast.mean(1) < 1.0)
            return {
                "wet_miss_missed": inputs.sum_over_space(missed),
                "wet_miss_wet": inputs.sum_over_space(inputs.outcome(1.0)),
            }

        def scores(self, sums, context):
            return {"wet_miss": sums["wet_miss_missed"] / sums["wet_miss_wet"]}

    forecast, reference = rain(10, (40, 3, 6, 6)), rain(11, (40, 6, 6))
    result = scoring.score([WetMiss()], forecast, reference, Context(THRESHOLDS), samples=20)
    expected = ((reference >= 1) & (forecast.mean(1) < 1)).sum() / (reference >= 1).sum()
    assert result["draws"]["wet_miss"][0] == pytest.approx(expected) and len(result["draws"]["wet_miss"]) == 21


def test_two_metrics_cannot_give_different_components_of_the_same_name():
    class First(Metric):
        def components(self, inputs):
            return {"shared": np.zeros(len(inputs.observed))}

    class Second(Metric):
        def components(self, inputs):
            return {"shared": np.ones(len(inputs.observed))}

    inputs = Inputs(rain(1, (3, 2, 4, 4)), rain(2, (3, 4, 4)), Context())
    with pytest.raises(ValueError, match="prefix them"):
        scoring.case_components([First(), Second()], inputs)


def test_bootstrap_first_row_is_the_estimate_and_paired_differences_are_tighter():
    reference = rain(6, (60, 12, 12))
    noise = np.random.default_rng(7).normal(0, 0.5, (60, 1, 12, 12))
    first = np.clip(reference[:, None] + noise, 0, None)
    second = np.clip(first + 0.05, 0, None)  # almost the same forecast
    weights = resampling_weights(60, 300, seed=0)
    assert weights[0].tolist() == [1.0] * 60 and (weights[1:].sum(1) == 60).all()
    draws = [
        scoring.score(metrics.select(["crps"]), f, reference, Context(THRESHOLDS), samples=300)["draws"]
        for f in (first, second)
    ]
    assert draws[0]["crps_mm"][0] == pytest.approx(estimate(first, reference)["crps_mm"])
    low, high = interval(draws[0]["crps_mm"][1:])
    paired_low, paired_high = interval(draws[1]["crps_mm"][1:] - draws[0]["crps_mm"][1:])
    assert low < draws[0]["crps_mm"][0] < high and paired_high - paired_low < (high - low) / 3


def test_blocks_keep_the_sample_size_and_one_case_blocks_are_the_plain_bootstrap():
    plain = resampling_weights(40, 50, seed=3)
    assert np.array_equal(plain, resampling_weights(40, 50, seed=3, block=1))
    blocked = resampling_weights(40, 50, seed=3, block=7)  # 40 is not a multiple of 7: the last block is cut
    assert blocked[0].tolist() == [1.0] * 40 and (blocked[1:].sum(1) == 40).all()
    assert resampling_weights(5, 10, block=50)[1:].sum(1).tolist() == [5.0] * 10  # block capped at the cases


def test_blocks_widen_the_interval_of_correlated_cases():
    rng = np.random.default_rng(8)
    errors = np.zeros(300)
    for i in range(1, 300):  # errors of nearby days persist
        errors[i] = 0.9 * errors[i - 1] + rng.normal()
    reference = np.zeros((300, 1, 1))
    forecast = errors[:, None, None, None]
    widths = []
    for block in (1, 20):
        context = Context(THRESHOLDS, gridded=False)
        rmse = scoring.score(metrics.select(["rmse"]), forecast, reference, context, samples=400, block=block, seed=1)
        low, high = interval(rmse["draws"]["rmse_mm"][1:])
        widths.append(high - low)
    assert widths[1] > 2 * widths[0]


def test_pooled_windows_score_the_pooled_cases_and_share_the_samples():
    reference = rain(9, (30, 2, 6, 6))  # two windows of the same day
    forecast = np.clip(reference[:, :, None] + np.random.default_rng(10).normal(0, 1, (30, 2, 4, 6, 6)), 0, None)
    chosen, context = metrics.select(["rmse", "sedi"]), Context(THRESHOLDS)
    weights = resampling_weights(30, 100, seed=0, block=5)
    pooled = None
    for window in range(2):
        parts = scoring.case_components(chosen, Inputs(forecast[:, window], reference[:, window], context))
        pooled = add_sums(pooled, resampled_sums(parts, weights))
    draws = scoring.scores_from_resampled(chosen, pooled, Context(THRESHOLDS, members=4))
    mse = [((forecast[:, w].mean(1) - reference[:, w]) ** 2).mean() for w in range(2)]
    assert draws["rmse_mm"][0] == pytest.approx(np.sqrt(np.mean(mse)))  # pooled squared errors, not a mean of RMSEs
    both = estimate(
        np.concatenate([forecast[:, 0], forecast[:, 1]]), np.concatenate([reference[:, 0], reference[:, 1]])
    )
    assert draws["sedi_1mm"][0] == pytest.approx(both["sedi_1mm"])
    assert (draws["rmse_mm"][1:] != draws["rmse_mm"][0]).any()
