"""Climatology forecasts: for each window, the same window in past years of a rain dataset or of each rain gauge.

A climatology is the forecast you make without any weather model: the rain of the same date and time of day in past
years. Each past year, and each day around the date, gives one member, so it is an ensemble whose mean is the usual
rain and whose spread is its usual variability. It is scored like any forecast, as the reference skill to beat.
"""

import logging
import threading
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from precipitation_benchmark.data import observations
from precipitation_benchmark.data.forecasts import parallel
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


def hourly_ends(years):
    """Ends of every hour from the first to the last of `years` (both included)."""
    return pd.date_range(f"{years[0]}-01-01 01:00", f"{years[1] + 1}-01-01 00:00", freq="h")


def station_windows(gauges, years, hours):
    """Rain per station in every `hours`-hour window of `years`, from a long table of hourly gauge rain.

    A window with a missing hour is missing.

    Returns:
        `xr.DataArray` of shape `(valid_time, station)` with `station_id`, `lat` and `lon` coordinates.
    """
    ends = hourly_ends(years)
    table = gauges.pivot_table(index="time", columns="station_id", values="rain_mm", aggfunc="first").reindex(ends)
    values = table.values.astype("float32")
    sums = values.reshape(-1, hours, values.shape[1]).sum(1)  # NaN when any hour is missing
    meta = gauges.drop_duplicates("station_id").set_index("station_id").loc[table.columns]
    return xr.DataArray(
        sums,
        dims=("valid_time", "station"),
        coords={
            "valid_time": ends[hours - 1 :: hours],
            "station_id": ("station", table.columns.astype(str).values),
            "lat": ("station", meta.lat.values),
            "lon": ("station", meta.lon.values),
        },
    )


def past_gauge_windows(name, years, hours, box, cache, workers=4):
    """Rain per Météo-France station in every `hours`-hour window of the past `years`, built once and cached.

    Each department's files are downloaded, read for those years, summed into windows and cached on their own, so an
    interrupted run resumes with the departments left; the large files are deleted once read.

    Args:
        name (`str`): reference name, for the cache.
        years (`tuple(int, int)`): first and last year, both included.
        hours (`int`): window length, a divisor of 24.
        box (`dict`): region limits; stations outside are dropped.
        cache (`str` or `Path`): cache folder.
        workers (`int`, *optional*, defaults to 4): departments read at the same time.

    Returns:
        `xr.DataArray` of shape `(valid_time, station)`: rain in mm per window, NaN where missing.
    """
    if 24 % hours:
        raise ValueError(f"{name}: a gauge climatology needs windows that divide a day, not {hours} hours")
    first, last = years
    folder = Path(cache) / "climatology" / "stations" / name / f"{hours}h_{first}-{last}"
    catalogue = observations.gauge_catalogue(cache)
    catalogue = catalogue[catalogue.department.map(observations.mainland)]
    catalogue = catalogue[(catalogue["first"] <= last) & (catalogue["last"] >= first)]
    ends = hourly_ends(years)

    def read_department(item):
        department, rows = item
        path = folder / f"{department}.nc"
        if path.exists():
            return
        parts = []
        for url in rows.url:
            raw = observations._download(url, Path(cache) / "gauges" / "raw" / f"climatology_{Path(url).name}")
            parts.append(observations.read_gauge_file(raw, ends))
            raw.unlink()
        gauges = pd.concat(parts, ignore_index=True).drop_duplicates(["station_id", "time"])
        windows = station_windows(gauges, years, hours) if len(gauges) else None
        path.parent.mkdir(parents=True, exist_ok=True)
        with lock:  # the netCDF library is not thread-safe
            if windows is None:
                xr.DataArray(np.zeros((0, 0), "float32"), dims=("valid_time", "station")).to_netcdf(path)
            else:
                windows.to_netcdf(path)
        logger.info("%s climatology: read department %s", name, department)

    if catalogue.empty:
        raise ValueError(f"{name}: no Météo-France hourly file covers {first}-{last}")
    lock = threading.Lock()
    parallel(read_department, list(catalogue.groupby("department")), workers)
    parts = [xr.open_dataarray(path).load() for path in sorted(folder.glob("*.nc"))]
    parts = [part for part in parts if part.sizes["station"]]
    if not parts:
        raise ValueError(f"{name}: no gauge has data in {first}-{last}")
    windows = xr.concat(parts, dim="station")
    inside = (windows.lat >= box["south"]) & (windows.lat <= box["north"])
    inside &= (windows.lon >= box["west"]) & (windows.lon <= box["east"])
    return windows.isel(station=np.flatnonzero(inside.values))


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


def climatology_members(windows, valid_times, years, days_around, never_observed=0.0):
    """Climatology ensemble for each valid time: `(valid_time, member, ...)`, in mm, with the trailing dimensions of
    `windows` (latitude and longitude, or station).

    A member missing at a point (a date outside the past years, an unobserved point) takes the mean of the other
    members there, so the forecast is complete wherever the reference was observed at least once. Points never
    observed get `never_observed`: 0 on a grid, where they are not scored anyway, NaN at stations, which are then
    left out of the climatology's scores.
    """
    times = same_dates_in_past_years(valid_times, years, days_around)
    index = pd.DatetimeIndex(windows.valid_time.values).get_indexer(times.ravel()).reshape(times.shape)
    values = windows.values[np.clip(index, 0, None)]
    values[index < 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # points with no member at all
        mean = np.nanmean(values, axis=1, keepdims=True)
    filled = np.where(np.isfinite(values), values, mean)
    return np.where(np.isfinite(filled), filled, never_observed).astype("float32")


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
        with a `window_hours` coordinate. Built from rain gauges, it is `(init_time, lead_time, member, station)`, one
        climatology per station, with `station_id`, `lat` and `lon` coordinates, and NaN at stations without history.
    """
    import dask
    import dask.array

    if not hours:
        raise ValueError(f"{name}: a climatology needs a fixed accumulation_hours, not 'native'")
    years, days_around = tuple(source["years"]), int(source.get("days_around", 3))
    if pd.Timestamp(years[1] + 1, 1, 1) > pd.DatetimeIndex(init_times).min():
        raise ValueError(f"{name}: its years ({years[0]}-{years[1]}) must end before the evaluated period")
    at_stations = reference["type"] == "meteo_france_gauges"
    if at_stations:
        windows = past_gauge_windows(source["reference"], years, hours, box, cache, min(workers, 4))
        space = {"station": windows.station.values}
        space_coords = {key: ("station", windows[key].values) for key in ("station_id", "lat", "lon")}
    else:
        windows = past_windows(
            source["reference"], reference, years, hours, box, target_lat, target_lon, cache, workers
        )
        space = {"latitude": target_lat, "longitude": target_lon}
        space_coords = {}
    members = (years[1] - years[0] + 1) * (2 * days_around + 1)
    shape = (len(init_times), members, *[len(values) for values in space.values()])
    never_observed = np.nan if at_stations else 0.0
    blocks = [
        dask.array.from_delayed(
            dask.delayed(climatology_members)(
                windows, pd.DatetimeIndex(init_times) + pd.Timedelta(lead), years, days_around, never_observed
            ),
            shape=shape,
            dtype="float32",
        )
        for lead in lead_times
    ]
    lead_hours = np.asarray(lead_times) / np.timedelta64(1, "h")
    return xr.DataArray(
        dask.array.stack(blocks, axis=1),
        dims=("init_time", "lead_time", "member", *space),
        coords={
            "init_time": pd.DatetimeIndex(init_times),
            "lead_time": lead_times,
            "member": np.arange(members),
            **space,
            **space_coords,
            "window_hours": ("lead_time", np.where(lead_hours % hours == 0, float(hours), np.nan)),
        },
        name=name,
    )
