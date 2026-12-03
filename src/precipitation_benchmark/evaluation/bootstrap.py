"""Confidence intervals by resampling cases: draws, resampled component sums and interval bounds."""

import numpy as np


def resampling_weights(cases, samples, seed=0, block=1):
    """How many times each case is drawn in each bootstrap sample: `(samples + 1, cases)`; row 0 is every case once.

    Args:
        cases (`int`): number of cases (initialisations, in time order).
        samples (`int`): number of bootstrap samples.
        seed (`int`, *optional*, defaults to 0): seed of the draws.
        block (`int`, *optional*, defaults to 1): number of consecutive cases drawn together, wrapping around the end.
            Forecasts started on nearby days are correlated, and drawing them one by one makes intervals too narrow;
            a block of about a week keeps that correlation. With 1, cases are drawn one by one.
    """
    rng = np.random.default_rng(seed)
    block = max(1, min(int(block), cases))
    weights = np.zeros((samples + 1, cases))
    weights[0] = 1
    if samples == 0:
        return weights
    starts = rng.integers(0, cases, size=(samples, -(-cases // block)))
    draws = ((starts[:, :, None] + np.arange(block)) % cases).reshape(samples, -1)[:, :cases]
    np.add.at(weights, (np.arange(1, samples + 1)[:, None], draws), 1)
    return weights


def resampled_sums(components, weights):
    """Components summed over the cases drawn by every row of `weights`.

    Returns:
        `dict(str, np.ndarray)`: for each component, an array `(len(weights), ...)`; row 0 sums every case once.
    """
    return {
        key: (weights @ value.reshape(len(value), -1)).reshape(len(weights), *value.shape[1:])
        for key, value in components.items()
    }


def add_sums(first, second):
    """Component sums of two sets of cases resampled with the same weights, e.g. two lead times of one day, so that a
    score of the pooled cases uses the same draws; `first` may be None."""
    return second if first is None else {key: first[key] + second[key] for key in second}


def interval(samples, confidence=0.9):
    """Lower and upper bounds of the central `confidence` interval of bootstrap samples, ignoring NaN."""
    tail = (1 - confidence) / 2 * 100
    finite = samples[np.isfinite(samples)]
    if not len(finite):
        return np.nan, np.nan
    return float(np.percentile(finite, tail)), float(np.percentile(finite, 100 - tail))
