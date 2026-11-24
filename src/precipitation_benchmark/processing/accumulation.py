"""Rain depths per forecast step and accumulations over any number of hours.

Every depth is in millimetres and labelled by the end of the interval it covers: a value at lead time `L` is the rain
between the previous lead time and `L`.
"""

import numpy as np
import pandas as pd
import xarray as xr


SECONDS_PER_HOUR = 3600.0
KINDS = ("rate", "depth_mm", "depth_m", "cumulative_mm", "cumulative_m")


def step_depths(field, kind, lead_dim="lead_time"):
    """Converts a forecast precipitation field to the depth fallen during each step, in millimetres.

    Args:
        field (`xr.DataArray`):
            Precipitation with a `lead_dim` dimension of timedeltas.
        kind (`str`):
            How the field is stored: `rate` (average rate since the previous step, in kg m-2 s-1, i.e. mm/s),
            `depth_mm` or `depth_m` (depth over each step), `cumulative_mm` or `cumulative_m` (depth since the start
            of the forecast).
        lead_dim (`str`, *optional*, defaults to `"lead_time"`):
            Name of the lead time dimension.

    Returns:
        `xr.DataArray`: depths in mm, negative values (model artefacts) set to zero. Rates and cumulative fields lose
        their first lead time, which closes no step.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    hours = field[lead_dim].values / np.timedelta64(1, "h")
    if np.any(np.diff(hours) <= 0):
        raise ValueError("lead times must increase")
    scale = 1000.0 if kind.endswith("_m") else 1.0
    if kind == "rate":
        steps = xr.DataArray(np.diff(hours) * SECONDS_PER_HOUR, dims=lead_dim)
        depths = field.isel({lead_dim: slice(1, None)}) * steps.assign_coords({lead_dim: field[lead_dim].values[1:]})
    elif kind.startswith("depth"):
        depths = field * scale
    else:
        depths = field.diff(lead_dim) * scale
    depths = depths.where(~(depths < 0), 0.0)
    depths.attrs = {"units": "mm", "interval": "(previous lead time, lead time]"}
    return depths


def accumulate(depths, hours=None, lead_dim="lead_time", start=None):
    """Sums depths per step into windows of `hours`, ending at lead times that are multiples of `hours`.

    A window is kept only when its start and end both fall on step boundaries, so a model with 6-hour steps gives
    6-, 12- or 24-hour windows but no 3-hour ones. Missing values propagate: a window with any missing step is
    missing.

    Args:
        depths (`xr.DataArray`):
            Depths per step, from `step_depths`.
        hours (`int`, *optional*):
            Window length. `None` returns the native steps unchanged.
        lead_dim (`str`, *optional*, defaults to `"lead_time"`):
            Name of the lead time dimension.
        start (`np.timedelta64`, *optional*):
            Lead time at which the first step starts. Defaults to zero.

    Returns:
        `xr.DataArray`: depths in mm over windows ending at each kept lead time, with the window length in hours as a
        `window_hours` coordinate along `lead_dim`.
    """
    ends = depths[lead_dim].values
    first = np.timedelta64(0, "h") if start is None else start
    boundaries = np.concatenate([[first], ends])
    if hours is None:
        steps = (np.diff(boundaries) / np.timedelta64(1, "h")).astype(int)
        return depths.assign_coords(window_hours=(lead_dim, steps))
    window = np.timedelta64(int(hours), "h")
    axis = depths.get_axis_num(lead_dim)
    position = {boundary: i for i, boundary in enumerate(boundaries)}
    kept = [end for end in ends if end % window == np.timedelta64(0, "h") and (end - window) in position]
    if not kept:
        raise ValueError(f"no {hours}-hour window falls on the forecast's step boundaries")
    # Steps from boundary position[end - window] to position[end]; a missing step only spoils its own window.
    sums = [
        np.take(depths.values, range(position[end - window], position[end]), axis=axis).sum(axis=axis, keepdims=True)
        for end in kept
    ]
    values = np.concatenate(sums, axis=axis)
    coords = {name: coord for name, coord in depths.coords.items() if lead_dim not in coord.dims and name != lead_dim}
    result = xr.DataArray(values, dims=depths.dims, coords={**coords, lead_dim: kept})
    result = result.assign_coords(window_hours=(lead_dim, np.full(len(kept), int(hours))))
    result.attrs = {"units": "mm", "interval": f"({hours} hours before lead time, lead time]"}
    return result


def window_sums(hourly, valid_times, hours, time_dim="time"):
    """Sums hourly depths over the `hours` hours ending at each valid time.

    Args:
        hourly (`xr.DataArray`):
            Hourly depths labelled by the end of each hour, along `time_dim`.
        valid_times (`pd.DatetimeIndex`):
            Ends of the windows.
        hours (`int`):
            Window length; any missing hour makes the window missing.
        time_dim (`str`, *optional*, defaults to `"time"`):
            Name of the time dimension.

    Returns:
        `xr.DataArray`: depths with `time_dim` replaced by `valid_time`.
    """
    valid_times = pd.DatetimeIndex(valid_times)
    available = pd.DatetimeIndex(hourly[time_dim].values)
    index = available.get_indexer(valid_times)
    frames = []
    for valid, end in zip(valid_times, index):
        needed = pd.date_range(valid - pd.Timedelta(hours=hours - 1), valid, freq="h")
        positions = available.get_indexer(needed)
        if end < 0 or np.any(positions < 0):
            frames.append(xr.full_like(hourly.isel({time_dim: 0}), np.nan))
        else:
            frames.append(hourly.isel({time_dim: positions}).sum(time_dim, skipna=False))
    result = xr.concat(frames, dim=pd.Index(valid_times, name="valid_time"))
    if time_dim in result.coords:
        result = result.drop_vars(time_dim)
    result.attrs = {"units": "mm", "interval": f"({hours} hours before valid time, valid time]"}
    return result
