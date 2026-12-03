"""Climatology forecasts: for each window, the same window in past years of a rain dataset.

A climatology is the forecast you make without any weather model: the rain of the same date and time of day in past
years. Each past year, and each day around the date, gives one member, so it is an ensemble whose mean is the usual
rain and whose spread is its usual variability. It is scored like any forecast, as the reference skill to beat.
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from precipitation_benchmark.data.references import load_reference
from precipitation_benchmark.processing.accumulation import window_sums
from precipitation_benchmark.processing.regridding import grid_name


logger = logging.getLogger(__name__)


def past_windows(name, reference, years, hours, box, target_lat, target_lon, cache, workers=8):
    """Rain in every `hours`-hour window of the past `years` of a reference, built once and cached.

    The reference is read and summed one month at a time, so memory stays small whatever the number of years.

    Args:
        name (`str`): reference name, for the cache.
        reference (`dict`): the reference's entry in `configs/sources.yaml`.
        years (`tuple(int, int)`): first and last year, both included.
        hours (`int`): window length; windows end at multiples of `hours` (UTC).
        box (`dict`): region limits.
        target_lat (`np.ndarray`): target latitudes.
        target_lon (`np.ndarray`): target longitudes.
        cache (`str` or `Path`): cache folder.
        workers (`int`, *optional*, defaults to 8): parallel reads of the reference.

    Returns:
        `xr.DataArray` of shape `(valid_time, latitude, longitude)`: rain in mm per window, NaN where unobserved.
    """
    first, last = years
    path = Path(cache) / "climatology" / grid_name(target_lat, target_lon) / name / f"{hours}h_{first}-{last}.nc"
    if path.exists():
        return xr.open_dataarray(path).load()
    months = []
    for month in pd.date_range(f"{first}-01-01", f"{last}-12-01", freq="MS"):
        ends = pd.date_range(month + pd.Timedelta(hours=hours), month + pd.offsets.MonthBegin(1), freq=f"{hours}h")
        hourly_ends = pd.date_range(month + pd.Timedelta(hours=1), ends[-1], freq="h")
        try:
            hourly = load_reference(name, reference, hourly_ends, box, target_lat, target_lon, cache, workers)
        except ValueError as error:  # a month with no data at all
            logger.warning("%s: %s unavailable (%s)", name, f"{month:%Y-%m}", error)
            continue
        months.append(window_sums(hourly, ends, hours).astype("float32"))
        logger.info("%s climatology: read %s", name, f"{month:%Y-%m}")
    windows = xr.concat(months, dim="valid_time")
    path.parent.mkdir(parents=True, exist_ok=True)
    windows.to_netcdf(path)
    return windows


def same_dates_in_past_years(valid_times, years, days_around):
    """Times of the same calendar date and hour in each past year, and `days_around` days on each side.

    29 February falls back on 28 February in other years.

    Returns:
        `np.ndarray` of `datetime64` of shape `(len(valid_times), members)`, with members = years x (2 x days + 1).
    """
    offsets = pd.to_timedelta(np.arange(-days_around, days_around + 1), unit="D")
    times = []
    for valid in pd.DatetimeIndex(valid_times):
        day = min(valid.day, 28) if valid.month == 2 and valid.day == 29 else valid.day
        same = [pd.Timestamp(year, valid.month, day, valid.hour) for year in range(years[0], years[1] + 1)]
        times.append([date + offset for date in same for offset in offsets])
    return np.array(times, dtype="datetime64[ns]")


def climatology_members(windows, valid_times, years, days_around):
    """Climatology ensemble for each valid time: `(valid_time, member, latitude, longitude)`, in mm.

    A member missing at a point (a date outside the past years, an unobserved point) takes the mean of the other
    members there, so the forecast is complete wherever the reference was observed at least once; points never
    observed are 0.
    """
    times = same_dates_in_past_years(valid_times, years, days_around)
    index = pd.DatetimeIndex(windows.valid_time.values).get_indexer(times.ravel()).reshape(times.shape)
    values = windows.values[np.clip(index, 0, None)]
    values[index < 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # points with no member at all
        mean = np.nanmean(values, axis=1, keepdims=True)
    return np.nan_to_num(np.where(np.isfinite(values), values, mean)).astype("float32")


def load_climatology(
    name, source, reference, init_times, lead_times, box, target_lat, target_lon, hours, cache, workers=8
):
    """A climatology forecast for every initialisation and lead time, computed lead time by lead time when read.

    It has the layout of `load_forecasts`, so the benchmark scores it like any forecast. It is the same at every lead
    time for a given valid time.

    Args:
        name (`str`): forecast name.
        source (`dict`): its entry in `configs/sources.yaml`: `reference`, `years` and `days_around`.
        reference (`dict`): the entry of the reference it is built from.
        init_times (`pd.DatetimeIndex`): initialisation times.
        lead_times (`np.ndarray` of `timedelta64`): lead times.
        box (`dict`): region limits.
        target_lat (`np.ndarray`): target latitudes.
        target_lon (`np.ndarray`): target longitudes.
        hours (`int`): window length in hours.
        cache (`str` or `Path`): cache folder.
        workers (`int`, *optional*, defaults to 8): parallel reads of the reference.

    Returns:
        `xr.DataArray` of shape `(init_time, lead_time, member, latitude, longitude)` backed by dask, in mm per window,
        with a `window_hours` coordinate.
    """
    import dask
    import dask.array

    if not hours:
        raise ValueError(f"{name}: a climatology needs a fixed accumulation_hours, not 'native'")
    years, days_around = tuple(source["years"]), int(source.get("days_around", 3))
    if pd.Timestamp(years[1] + 1, 1, 1) > pd.DatetimeIndex(init_times).min():
        raise ValueError(f"{name}: its years ({years[0]}-{years[1]}) must end before the evaluated period")
    windows = past_windows(source["reference"], reference, years, hours, box, target_lat, target_lon, cache, workers)
    members = (years[1] - years[0] + 1) * (2 * days_around + 1)
    shape = (len(init_times), members, len(target_lat), len(target_lon))
    blocks = [
        dask.array.from_delayed(
            dask.delayed(climatology_members)(
                windows, pd.DatetimeIndex(init_times) + pd.Timedelta(lead), years, days_around
            ),
            shape=shape,
            dtype="float32",
        )
        for lead in lead_times
    ]
    lead_hours = np.asarray(lead_times) / np.timedelta64(1, "h")
    return xr.DataArray(
        dask.array.stack(blocks, axis=1),
        dims=("init_time", "lead_time", "member", "latitude", "longitude"),
        coords={
            "init_time": pd.DatetimeIndex(init_times),
            "lead_time": lead_times,
            "member": np.arange(members),
            "latitude": target_lat,
            "longitude": target_lon,
            "window_hours": ("lead_time", np.where(lead_hours % hours == 0, float(hours), np.nan)),
        },
        name=name,
    )
