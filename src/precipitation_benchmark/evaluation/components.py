"""Scores built from per-case components, so they can be resampled over cases for confidence intervals.

Every score that depends on sums over cases (errors, contingency counts, FSS terms, rank counts) is first reduced to
one row of components per case. A score is then a function of the components summed over any set of cases, and the
bootstrap only has to resample those sums. Forecasts scored on the same cases are resampled with the same cases, so
the difference between two forecasts gets an interval too.
"""

import numpy as np


def integral_image(values, dtype="float64"):
    """Cumulative sums over the last two axes, padded with a leading zero row and column.

    Counts of a few hundred thousand cells or fewer are exact in float32, which halves the cost for large grids.
    """
    height, width = values.shape[-2:]
    integral = np.zeros((*values.shape[:-2], height + 1, width + 1), dtype=dtype)
    integral[..., 1:, 1:] = values.cumsum(-2).cumsum(-1)
    return integral


def window_sums(integral, size):
    """Sums over `size` x `size` windows centred on each cell, clipped at the edges, from an `integral_image`."""
    height, width = integral.shape[-2] - 1, integral.shape[-1] - 1
    radius = size // 2
    top = np.clip(np.arange(height) - radius, 0, height)[:, None]
    bottom = np.clip(np.arange(height) + radius + 1, 0, height)[:, None]
    left = np.clip(np.arange(width) - radius, 0, width)[None, :]
    right = np.clip(np.arange(width) + radius + 1, 0, width)[None, :]
    return (
        integral[..., bottom, right]
        - integral[..., top, right]
        - integral[..., bottom, left]
        + integral[..., top, left]
    )


def box_sums(values, size):
    """Sums of `values` over `size` x `size` windows centred on each cell of the last two axes, clipped at the edges.

    Args:
        values (`np.ndarray` of shape `(..., height, width)`): values to sum.
        size (`int`): odd window size in cells.
    """
    return window_sums(integral_image(values), size)


def pointwise_crps(forecast, reference):
    """Fair and finite-ensemble CRPS at every point, from members along axis 1.

    Args:
        forecast (`np.ndarray` of shape `(case, member, ...)`): forecasts in mm.
        reference (`np.ndarray` of shape `(case, ...)`): observations in mm.

    Returns:
        `tuple(np.ndarray, np.ndarray)`: fair and finite-ensemble CRPS, shaped like `reference`. With one member, both
        are the absolute error.
    """
    members = forecast.shape[1]
    error = np.abs(forecast - reference[:, None]).mean(1)
    if members == 1:
        return error, error
    ordered = np.sort(forecast, axis=1)
    weights = (2 * np.arange(members) - members + 1).reshape(1, -1, *[1] * (forecast.ndim - 2))
    half_spread = (weights * ordered).sum(1) / members**2  # E|X - X'| / 2
    return error - half_spread * members / (members - 1), error - half_spread


def case_components(forecast, reference, thresholds, sizes=(), gridded=True, seed=0):
    """Reduces one lead time of one forecast to per-case components.

    Args:
        forecast (`np.ndarray` of shape `(case, member, ...)`): forecasts in mm, finite wherever `reference` is.
        reference (`np.ndarray` of shape `(case, ...)`): observations in mm, NaN where missing.
        thresholds (`tuple(float)`): thresholds in mm for contingency, Brier, ROC and FSS.
        sizes (`tuple(int)`, *optional*): FSS window sizes in cells; ignored unless `gridded`.
        gridded (`bool`, *optional*, defaults to `True`): whether the last two axes are a grid.
        seed (`int`, *optional*, defaults to 0): seed breaking ties in the rank histogram (many zeros tie).

    Returns:
        `dict(str, np.ndarray)`: arrays whose first axis is the case.
    """
    cases, members = forecast.shape[:2]
    valid = np.isfinite(reference)
    axes = tuple(range(1, reference.ndim))
    observed = np.where(valid, reference, 0.0)
    forecast = np.where(valid[:, None], forecast, 0.0)
    mean = forecast.mean(1)
    fair, finite = pointwise_crps(forecast, observed)
    error = np.where(valid, mean - observed, 0.0)
    parts = {
        "count": valid.sum(axes).astype(float),
        "error": error.sum(axes),
        "absolute_error": np.abs(error).sum(axes),
        "squared_error": (error**2).sum(axes),
        "crps": np.where(valid, fair, 0.0).sum(axes),
        "ensemble_crps": np.where(valid, finite, 0.0).sum(axes),
        "observed": observed.sum(axes),
    }
    if members > 1:
        variance = forecast.var(1, ddof=1)
        parts["variance"] = np.where(valid, variance, 0.0).sum(axes)
        rng = np.random.default_rng(seed)  # tiny noise on both sides breaks ties, mostly zeros, at random
        below = (
            (forecast + rng.random(forecast.shape) * 1e-6) < (observed + rng.random(observed.shape) * 1e-6)[:, None]
        ).sum(1)
        parts["rank"] = np.stack([((below == rank) & valid).sum(axes) for rank in range(members + 1)], 1)
    contingency, brier, events, non_events = [], [], [], []
    for threshold in thresholds:
        predicted = forecast >= threshold
        happened = (observed >= threshold)[:, None] & valid[:, None]
        valid_members = np.broadcast_to(valid[:, None], predicted.shape)
        member_axes = (1, *[axis + 1 for axis in axes])
        contingency.append(
            np.stack(
                [
                    (predicted & happened).sum(member_axes),
                    (~predicted & happened).sum(member_axes),
                    (predicted & ~happened & valid_members).sum(member_axes),
                    (~predicted & ~happened & valid_members).sum(member_axes),
                ],
                -1,
            )
        )
        chance = predicted.mean(1)
        outcome = (observed >= threshold) & valid
        brier.append(np.where(valid, (chance - outcome) ** 2, 0.0).sum(axes))
        level = np.rint(chance * members).astype(int)
        events.append(np.stack([((level == k) & outcome).sum(axes) for k in range(members + 1)], 1))
        non_events.append(np.stack([((level == k) & valid & ~outcome).sum(axes) for k in range(members + 1)], 1))
    parts["contingency"] = np.stack(contingency, 1).astype(float)  # (case, threshold, [hit, miss, false, correct])
    parts["brier"] = np.stack(brier, 1)
    parts["roc_events"] = np.stack(events, 1).astype(float)  # (case, threshold, level)
    parts["roc_non_events"] = np.stack(non_events, 1).astype(float)
    if gridded and sizes:
        parts.update(fss_components(forecast, observed, valid, thresholds, sizes))
    return parts


def fss_components(forecast, observed, valid, thresholds, sizes):
    """Numerator and denominator of the FSS per case, threshold and window size, over observed cells only.

    Cumulative sums are computed once per threshold, so each window size costs only a lookup. Observed fractions and
    cell counts do not depend on the member, so they are computed once per case.
    """
    exact = "float32" if valid[0].size < 2**24 else "float64"  # window counts stay exact in float32 below 16 million
    count_integral = integral_image(valid.astype(exact), exact)
    counts = {size: window_sums(count_integral, size) for size in sizes}
    keep = np.broadcast_to(valid[:, None], forecast.shape)
    numerator = np.zeros((forecast.shape[0], len(thresholds), len(sizes)))
    denominator = np.zeros_like(numerator)
    for i, threshold in enumerate(thresholds):
        predicted = integral_image(((forecast >= threshold) & keep).astype(exact), exact)
        happened = integral_image(((observed >= threshold) & valid).astype(exact), exact)
        for j, size in enumerate(sizes):
            with np.errstate(invalid="ignore", divide="ignore"):
                b = np.where(counts[size] > 0, window_sums(happened, size) / counts[size], 0.0)[:, None]
                a = np.where(counts[size][:, None] > 0, window_sums(predicted, size) / counts[size][:, None], 0.0)
            numerator[:, i, j] = np.where(keep, (a - b) ** 2, 0.0).sum((1, 2, 3))
            denominator[:, i, j] = np.where(keep, a**2 + b**2, 0.0).sum((1, 2, 3))
    return {"fss_numerator": numerator, "fss_denominator": denominator}


def roc_area(events, non_events):
    """Area under the ROC curve from counts of events and non-events per forecast probability level."""
    hits = np.concatenate([np.cumsum(events[::-1])[::-1], [0.0]]) / max(events.sum(), 1e-12)
    false = np.concatenate([np.cumsum(non_events[::-1])[::-1], [0.0]]) / max(non_events.sum(), 1e-12)
    return float(np.trapezoid(hits[::-1], false[::-1]))


def sedi(hits, misses, false, correct):
    """Symmetric extremal dependence index, from contingency counts; NaN when a rate is 0 or 1."""
    hit_rate = hits / (hits + misses) if hits + misses else np.nan
    false_rate = false / (false + correct) if false + correct else np.nan
    if not (0 < hit_rate < 1 and 0 < false_rate < 1):
        return np.nan
    logs = np.log(false_rate), np.log(hit_rate), np.log(1 - false_rate), np.log(1 - hit_rate)
    return float((logs[0] - logs[1] - logs[2] + logs[3]) / (logs[0] + logs[1] + logs[2] + logs[3]))


def scores_from_sums(sums, thresholds, sizes=(), members=1):
    """Scores from components summed over cases.

    Args:
        sums (`dict(str, np.ndarray)`): components of `case_components`, summed over the first axis.
        thresholds (`tuple(float)`): thresholds the components were computed with.
        sizes (`tuple(int)`, *optional*): FSS window sizes the components were computed with.
        members (`int`, *optional*, defaults to 1): ensemble size.

    Returns:
        `dict(str, float)`: one value per score name.
    """
    count = sums["count"]
    scores = {
        "bias_mm": sums["error"] / count,
        "mae_mm": sums["absolute_error"] / count,
        "rmse_mm": np.sqrt(sums["squared_error"] / count),
        "crps_mm": sums["crps"] / count,
        "ensemble_crps_mm": sums["ensemble_crps"] / count,
    }
    if "variance" in sums:
        spread = np.sqrt(sums["variance"] / count * (members + 1) / members)
        scores["spread_skill_ratio"] = spread / scores["rmse_mm"] if scores["rmse_mm"] > 0 else np.nan
    for i, threshold in enumerate(thresholds):
        name = f"{threshold:g}mm"
        hits, misses, false, correct = sums["contingency"][i]
        total = hits + misses + false + correct
        random_hits = (hits + misses) * (hits + false) / total if total else np.nan
        scores[f"csi_{name}"] = hits / (hits + misses + false) if hits + misses + false else np.nan
        scores[f"ets_{name}"] = (
            (hits - random_hits) / (hits + misses + false - random_hits) if hits + misses + false else np.nan
        )
        scores[f"sedi_{name}"] = sedi(hits, misses, false, correct)
        scores[f"frequency_bias_{name}"] = (hits + false) / (hits + misses) if hits + misses else np.nan
        scores[f"probability_of_detection_{name}"] = hits / (hits + misses) if hits + misses else np.nan
        scores[f"success_ratio_{name}"] = hits / (hits + false) if hits + false else np.nan
        scores[f"brier_{name}"] = sums["brier"][i] / count
        if members > 1:
            scores[f"roc_area_{name}"] = roc_area(sums["roc_events"][i], sums["roc_non_events"][i])
        if "fss_numerator" in sums:
            for j, size in enumerate(sizes):
                denominator = sums["fss_denominator"][i, j]
                scores[f"fss_{name}_{size}cells"] = (
                    1 - sums["fss_numerator"][i, j] / denominator if denominator else np.nan
                )
    return {key: float(value) for key, value in scores.items()}


def resampling_weights(cases, samples, seed=0, block=1):
    """How many times each case is drawn in each bootstrap sample: `(samples, cases)`; row 0 is every case once.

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
    """Component sums of two sets of cases scored with the same `weights`, e.g. two lead times of one day, so that
    a score of the pooled cases is resampled with the same draws; `first` may be None."""
    return second if first is None else {key: first[key] + second[key] for key in second}


def scores_from_resampled(sums, thresholds, sizes=(), members=1):
    """Scores for every row of `resampled_sums`: row 0 is the estimate, the others bootstrap samples.

    Returns:
        `dict(str, np.ndarray)`: one array of `len(rows)` values per score.
    """
    rows = [
        scores_from_sums({key: value[row] for key, value in sums.items()}, thresholds, sizes, members)
        for row in range(len(next(iter(sums.values()))))
    ]
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}


def bootstrap(components, weights, thresholds, sizes=(), members=1):
    """Scores for every row of `weights`: row 0 is the estimate, the others bootstrap samples.

    Returns:
        `dict(str, np.ndarray)`: one array of `len(weights)` values per score.
    """
    return scores_from_resampled(resampled_sums(components, weights), thresholds, sizes, members)


def interval(samples, confidence=0.9):
    """Lower and upper bounds of the central `confidence` interval of bootstrap samples, ignoring NaN."""
    tail = (1 - confidence) / 2 * 100
    finite = samples[np.isfinite(samples)]
    if not len(finite):
        return np.nan, np.nan
    return float(np.percentile(finite, tail)), float(np.percentile(finite, 100 - tail))
