"""Code shared by the metrics: the base class, the prepared inputs, and quantities several metrics use.

A metric reduces each case (one initialisation) to a few numbers, its *components*, such as a sum of squared errors
or counts of hits and misses. Its scores are then computed from components summed over any set of cases. This is what
makes confidence intervals cheap: the bootstrap only resamples the sums, and lead times of a day are pooled by adding
them.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


DEFAULT_THRESHOLDS = (0.1, 1.0, 5.0, 10.0)  # mm per accumulation window
DEFAULT_FSS_SIZES = tuple(range(1, 22, 2))  # odd window sizes, in cells of the evaluation grid


@dataclass(frozen=True)
class Context:
    """What a metric needs to know besides the data.

    Args:
        thresholds (`tuple(float)`): rain thresholds in mm per window.
        fss_sizes (`tuple(int)`): neighbourhood sizes in cells for the fractions skill score.
        members (`int`): number of ensemble members (1 for a single forecast).
        gridded (`bool`): whether the last two axes are a latitude-longitude grid (False for rain gauges).
    """

    thresholds: tuple = DEFAULT_THRESHOLDS
    fss_sizes: tuple = ()
    members: int = 1
    gridded: bool = True


class Inputs:
    """One lead time of one forecast and its reference, prepared once for every metric.

    Unobserved points are set to 0 in both the forecast and the reference, and left out through `valid`. Quantities
    used by several metrics are cached properties, so each is computed once, and two metrics asking for the same
    component get the same array.

    Args:
        forecast (`np.ndarray` of shape `(case, member, ...)`): forecasts in mm.
        reference (`np.ndarray` of shape `(case, ...)`): observations in mm, NaN where missing.
        context (`Context`): thresholds, neighbourhood sizes and grid type.
    """

    def __init__(self, forecast, reference, context):
        self.valid = np.isfinite(reference)
        self.observed = np.where(self.valid, reference, 0.0)
        self.forecast = np.where(self.valid[:, None], forecast, 0.0)
        self.context = Context(context.thresholds, context.fss_sizes, forecast.shape[1], context.gridded)

    @property
    def space_axes(self):
        """Axes of `observed` other than the case."""
        return tuple(range(1, self.observed.ndim))

    def sum_over_space(self, values):
        """Sums `values` (shaped like `observed`) over the observed points of each case: `(case,)`."""
        return np.where(self.valid, values, 0.0).sum(self.space_axes)

    @cached_property
    def count(self):
        """Number of observed points per case."""
        return self.valid.sum(self.space_axes).astype(float)

    @cached_property
    def mean_error(self):
        """Ensemble mean minus observation at every point."""
        return np.where(self.valid, self.forecast.mean(1) - self.observed, 0.0)

    @cached_property
    def squared_error(self):
        """Sum of squared errors of the ensemble mean per case."""
        return self.sum_over_space(self.mean_error**2)

    @cached_property
    def contingency(self):
        """Hits, misses, false alarms and correct negatives per case and threshold, counted over every member.

        Returns:
            `np.ndarray` of shape `(case, threshold, 4)`.
        """
        member_axes = (1, *[axis + 1 for axis in self.space_axes])
        valid = np.broadcast_to(self.valid[:, None], self.forecast.shape)
        counts = []
        for threshold in self.context.thresholds:
            predicted = self.forecast >= threshold
            happened = (self.observed >= threshold)[:, None] & valid
            counts.append(
                np.stack(
                    [
                        (predicted & happened).sum(member_axes),
                        (~predicted & happened).sum(member_axes),
                        (predicted & ~happened & valid).sum(member_axes),
                        (~predicted & ~happened & valid).sum(member_axes),
                    ],
                    -1,
                )
            )
        return np.stack(counts, 1).astype(float)

    def probability(self, threshold):
        """Share of members at or above `threshold` at every point."""
        return (self.forecast >= threshold).mean(1)

    def outcome(self, threshold):
        """Whether the observation is at or above `threshold`, at observed points."""
        return (self.observed >= threshold) & self.valid

    @cached_property
    def probability_levels(self):
        """Events and non-events per case, threshold and forecast probability level (0, 1/M, ..., 1).

        Returns:
            `np.ndarray` of shape `(case, threshold, members + 1, 2)`: events, then non-events.
        """
        members = self.context.members
        levels = []
        for threshold in self.context.thresholds:
            level = np.rint(self.probability(threshold) * members).astype(int)
            outcome = self.outcome(threshold)
            events = [self.sum_over_space((level == k) & outcome) for k in range(members + 1)]
            non_events = [self.sum_over_space((level == k) & ~outcome) for k in range(members + 1)]
            levels.append(np.stack([np.stack(events, 1), np.stack(non_events, 1)], -1))
        return np.stack(levels, 1).astype(float)


class Metric:
    """Base class of the metrics: subclasses set the class attributes and override `components` and `scores`.

    A metric is scored in two steps, so that it can be resampled for confidence intervals:

    1. `components(inputs)` reduces each case to a few numbers (sums over space, counts), as arrays whose first axis
       is the case. Use the shared quantities of `Inputs` when they exist, and prefix new component names with the
       metric's name, so that two metrics never use the same name for different things.
    2. `scores(sums, context)` turns those components, summed over any set of cases, into named scores.

    Attributes:
        name (`str`): name used in configs (`metrics:`) and in the registry.
        description (`str`): one sentence on what the metric answers.
        requires_ensemble (`bool`): only scored for forecasts with several members.
        requires_grid (`bool`): only scored against gridded references (not rain gauges).
    """

    name = ""
    description = ""
    requires_ensemble = False
    requires_grid = False

    def applies(self, context):
        """Whether the metric can be scored for this forecast and reference."""
        if self.requires_ensemble and context.members < 2:
            return False
        return not (self.requires_grid and not context.gridded)

    def components(self, inputs):
        """Per-case components, as `dict(str, np.ndarray)` with the case on the first axis."""
        return {}

    def scores(self, sums, context):
        """Named scores (`dict(str, float)`) from components summed over cases."""
        return {}

    def details(self, sums, context):
        """Tables or curves (`dict`) for `scores.json`, from components summed over all cases. Not resampled."""
        return {}

    def summary(self, inputs):
        """Scores that cannot be written as sums over cases, such as quantiles, computed once on all cases.

        They get no confidence interval. Metrics that use it usually have no components.
        """
        return {}


def threshold_name(threshold):
    """Suffix of a score at a threshold, e.g. `1mm`, `0.1mm`."""
    return f"{threshold:g}mm"


def divide(numerator, denominator):
    """`numerator / denominator`, or NaN when the denominator is 0."""
    return numerator / denominator if denominator else np.nan


def integral_image(values, dtype="float64"):
    """Cumulative sums over the last two axes, padded with a leading row and column of zeros."""
    height, width = values.shape[-2:]
    integral = np.zeros((*values.shape[:-2], height + 1, width + 1), dtype=dtype)
    integral[..., 1:, 1:] = values.cumsum(-2).cumsum(-1)
    return integral


def window_sums(integral, size):
    """Sums over `size` x `size` windows centred on each cell, clipped at the edges, from an `integral_image`.

    The cost does not depend on `size`.
    """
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
