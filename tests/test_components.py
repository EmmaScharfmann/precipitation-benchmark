"""Scores from per-case components: same values as direct computation, known cases, and intervals."""

import numpy as np
import pytest
from scipy.ndimage import uniform_filter

from precipitation_benchmark.evaluation import components, metrics


THRESHOLDS = (1.0, 5.0)
SIZES = (1, 3, 7)


def rain(seed, shape):
    rng = np.random.default_rng(seed)
    return rng.gamma(0.4, 3, shape) * (rng.random(shape) > 0.4)


def estimate(forecast, reference, sizes=SIZES, gridded=True):
    parts = components.case_components(forecast, reference, THRESHOLDS, sizes, gridded)
    sums = {key: value.sum(0) for key, value in parts.items()}
    return components.scores_from_sums(sums, THRESHOLDS, sizes, forecast.shape[1])


def test_box_sums_match_a_direct_window_sum():
    values = np.random.default_rng(0).random((2, 9, 11))
    sums = components.box_sums(values, 5)
    assert sums[1, 4, 5] == pytest.approx(values[1, 2:7, 3:8].sum())
    assert sums[0, 0, 0] == pytest.approx(values[0, :3, :3].sum())  # clipped at the corner
    assert np.allclose(sums / 25, uniform_filter(values, (1, 5, 5), mode="constant"))


def test_component_scores_equal_the_direct_metrics():
    forecast, reference = rain(1, (6, 5, 20, 24)), rain(2, (6, 20, 24))
    reference[:, :3] = np.nan
    scores = estimate(forecast, reference)
    assert scores["crps_mm"] == pytest.approx(metrics.crps(forecast, reference)["crps_mm"])
    assert scores["rmse_mm"] == pytest.approx(metrics.amount(forecast, reference)["rmse_mm"])
    occurrence = metrics.occurrence(forecast, reference, THRESHOLDS)
    assert scores["csi_5mm"] == pytest.approx(occurrence["csi_5mm"])
    assert scores["frequency_bias_1mm"] == pytest.approx(occurrence["frequency_bias_1mm"])
    structure = metrics.structure(forecast, reference, THRESHOLDS, SIZES)
    assert [scores[f"fss_1mm_{size}cells"] for size in SIZES] == pytest.approx(structure["fss_1mm"])
    brier = metrics.probability(forecast, reference, THRESHOLDS)["brier_1mm"]
    assert scores["brier_1mm"] == pytest.approx(brier)


def test_known_values_for_perfect_and_random_forecasts():
    reference = rain(3, (40, 15, 15))
    perfect = estimate(np.repeat(reference[:, None], 4, 1), reference)
    assert perfect["roc_area_1mm"] == pytest.approx(1.0) and perfect["ets_1mm"] == pytest.approx(1.0)
    assert perfect["fss_5mm_1cells"] == pytest.approx(1.0) and perfect["crps_mm"] == pytest.approx(0.0)
    independent = estimate(rain(4, (40, 8, 15, 15)), reference)
    assert independent["roc_area_1mm"] == pytest.approx(0.5, abs=0.03)
    assert independent["ets_1mm"] == pytest.approx(0.0, abs=0.03)


def test_calibrated_ensemble_has_flat_ranks_and_spread_equal_to_skill():
    rng = np.random.default_rng(5)
    centre = rng.normal(5, 2, (200, 1, 30))
    members = centre + rng.normal(0, 1, (200, 10, 30))
    truth = centre[:, 0] + rng.normal(0, 1, (200, 30))  # drawn like one more member
    parts = components.case_components(members, truth, THRESHOLDS, gridded=False)
    ranks = parts["rank"].sum(0)
    assert ranks.min() > 0.8 * ranks.mean() and ranks.max() < 1.2 * ranks.mean()
    scores = components.scores_from_sums({k: v.sum(0) for k, v in parts.items()}, THRESHOLDS, members=10)
    assert scores["spread_skill_ratio"] == pytest.approx(1.0, abs=0.05)


def test_sedi_against_a_hand_computed_value():
    expected = (np.log(0.1) - np.log(0.6) - np.log(0.9) + np.log(0.4)) / (
        np.log(0.1) + np.log(0.6) + np.log(0.9) + np.log(0.4)
    )
    assert components.sedi(60, 40, 10, 90) == pytest.approx(expected)
    assert np.isnan(components.sedi(0, 10, 5, 5))


def test_bootstrap_first_row_is_the_estimate_and_paired_differences_are_tighter():
    reference = rain(6, (60, 12, 12))
    noise = np.random.default_rng(7).normal(0, 0.5, (60, 1, 12, 12))
    first = np.clip(reference[:, None] + noise, 0, None)
    second = np.clip(first + 0.05, 0, None)  # almost the same forecast
    weights = components.resampling_weights(60, 300, seed=0)
    assert weights[0].tolist() == [1.0] * 60 and (weights[1:].sum(1) == 60).all()
    draws = [
        components.bootstrap(components.case_components(f, reference, THRESHOLDS, SIZES), weights, THRESHOLDS, SIZES)
        for f in (first, second)
    ]
    assert draws[0]["crps_mm"][0] == pytest.approx(estimate(first, reference)["crps_mm"])
    low, high = components.interval(draws[0]["crps_mm"][1:])
    paired_low, paired_high = components.interval(draws[1]["crps_mm"][1:] - draws[0]["crps_mm"][1:])
    assert low < draws[0]["crps_mm"][0] < high and paired_high - paired_low < (high - low) / 3


def test_blocks_keep_the_sample_size_and_one_case_blocks_are_the_plain_bootstrap():
    plain = components.resampling_weights(40, 50, seed=3)
    assert np.array_equal(plain, components.resampling_weights(40, 50, seed=3, block=1))
    blocked = components.resampling_weights(
        40, 50, seed=3, block=7
    )  # 40 is not a multiple of 7: the last block is cut
    assert blocked[0].tolist() == [1.0] * 40 and (blocked[1:].sum(1) == 40).all()
    assert (
        components.resampling_weights(5, 10, block=50)[1:].sum(1).tolist() == [5.0] * 10
    )  # block capped at the cases


def test_blocks_widen_the_interval_of_correlated_cases():
    rng = np.random.default_rng(8)
    errors = np.zeros(300)
    for i in range(1, 300):  # errors of nearby days persist
        errors[i] = 0.9 * errors[i - 1] + rng.normal()
    reference = np.zeros((300, 1, 1))
    forecast = errors[:, None, None, None]
    parts = components.case_components(forecast, reference, THRESHOLDS, (), gridded=False)
    widths = []
    for block in (1, 20):
        weights = components.resampling_weights(300, 400, seed=1, block=block)
        rmse = components.bootstrap(parts, weights, THRESHOLDS, (), 1)["rmse_mm"]
        low, high = components.interval(rmse[1:])
        widths.append(high - low)
    assert widths[1] > 2 * widths[0]


def test_pooled_windows_score_the_pooled_cases_and_share_the_samples():
    reference = rain(9, (30, 2, 6, 6))  # two windows of the same day
    forecast = np.clip(reference[:, :, None] + np.random.default_rng(10).normal(0, 1, (30, 2, 4, 6, 6)), 0, None)
    weights = components.resampling_weights(30, 100, seed=0, block=5)
    pooled = None
    for window in range(2):
        parts = components.case_components(forecast[:, window], reference[:, window], THRESHOLDS, (), True)
        pooled = components.add_sums(pooled, components.resampled_sums(parts, weights))
    draws = components.scores_from_resampled(pooled, THRESHOLDS, (), 4)
    mse = [((forecast[:, w].mean(1) - reference[:, w]) ** 2).mean() for w in range(2)]
    assert draws["rmse_mm"][0] == pytest.approx(np.sqrt(np.mean(mse)))  # pooled squared errors, not a mean of RMSEs
    both = components.case_components(
        np.concatenate([forecast[:, 0], forecast[:, 1]]),
        np.concatenate([reference[:, 0], reference[:, 1]]),
        THRESHOLDS,
        (),
        True,
    )
    assert draws["sedi_1mm"][0] == pytest.approx(
        components.scores_from_sums({k: v.sum(0) for k, v in both.items()}, THRESHOLDS, (), 4)["sedi_1mm"]
    )
    assert (draws["rmse_mm"][1:] != draws["rmse_mm"][0]).any()
