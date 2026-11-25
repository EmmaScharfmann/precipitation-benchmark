"""Hourly gridded references on the evaluation grid: PARDIG and analyses from the dynamical.org catalog (MRMS).

Every reference is turned into hourly depths in mm, labelled by the end of the hour, then conservatively averaged
onto the evaluation grid. Days are cached, so a reference is read once for all forecasts.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from precipitation_benchmark.data.forecasts import open_catalog_dataset, portable
from precipitation_benchmark.processing.regridding import grid_name, regrid, select_box


logger = logging.getLogger(__name__)


def open_store(url):
    """Opens a consolidated Zarr store lazily, from a public `gs://` bucket or any path xarray can read."""
    if url.startswith("gs://"):
        import obstore
        import zarr

        bucket, prefix = url[5:].split("/", 1)
        store = obstore.store.GCSStore(bucket=bucket, prefix=prefix, skip_signature=True)
        return xr.open_zarr(zarr.storage.ObjectStore(store), chunks=None)
    return xr.open_zarr(url, chunks=None)


def sub_hourly_depths(rate, hours, samples_per_hour, units_per_hour_in_mm):
    """Hourly depths from instantaneous rates sampled `samples_per_hour` times, the last one at the end of the hour.

    Args:
        rate (`xr.DataArray`): rates with a `time` dimension.
        hours (`pd.DatetimeIndex`): ends of the hours.
        samples_per_hour (`int`): number of samples in each hour.
        units_per_hour_in_mm (`float`): factor from the rate's unit, per hour, to mm per hour (1000 for m/h).

    Returns:
        `xr.DataArray`: hourly depths in mm; an hour with a missing sample is missing.

    Raises:
        `ValueError`: when `rate` holds no sample at all, for instance after the end of an archive.
    """
    if rate.sizes["time"] == 0:
        raise ValueError("no sample in these hours")
    step = pd.Timedelta(hours=1) / samples_per_hour
    frames = []
    for end in pd.DatetimeIndex(hours):
        stamps = pd.date_range(end - step * (samples_per_hour - 1), end, freq=step)
        if not np.all(np.isin(stamps.values, rate.time.values)):
            frames.append(xr.full_like(rate.isel(time=0, drop=True), np.nan))
            continue
        frames.append(rate.sel(time=stamps).mean("time", skipna=False) * units_per_hour_in_mm)
    return xr.concat(frames, dim=pd.Index(pd.DatetimeIndex(hours), name="time"))


def read_reference_day(reference, day, box, target_lat, target_lon):
    """Reads the 24 hours ending on `day` + 1 h ... `day` + 24 h of a gridded reference, on the target grid.

    Args:
        reference (`dict`): the reference's entry in `configs/sources.yaml`.
        day (`pd.Timestamp`): the day, at midnight.
        box (`dict`): region limits.
        target_lat (`np.ndarray`): target latitudes.
        target_lon (`np.ndarray`): target longitudes.

    Returns:
        `xr.DataArray` of shape `(time, latitude, longitude)`: hourly depths in mm.
    """
    hours = pd.date_range(day + pd.Timedelta(hours=1), periods=24, freq="h")
    if reference["type"] == "pardig":
        dataset = open_store(reference["url"])
        rate = select_box(dataset[reference["variable"]], box, margin=0.5)
        samples = reference["samples_per_hour"]
        first = hours[0] - pd.Timedelta(hours=1) + pd.Timedelta(hours=1) / samples
        rate = rate.sel(time=slice(first, hours[-1])).load()
        hourly = sub_hourly_depths(rate, hours, samples, reference["to_mm_per_hour"])
    elif reference["type"] == "catalog":
        dataset = open_catalog_dataset(reference["catalog"])
        rate = select_box(dataset[reference["variable"]], box, margin=0.5)
        available = pd.DatetimeIndex(rate.time.values)
        frames = []
        for hour in hours:  # one hour at a time: a CONUS hour of MRMS is already 15 million cells
            samples = reference.get("samples_per_hour", 1)
            stamps = pd.date_range(hour - pd.Timedelta(hours=1) / samples * (samples - 1), hour, periods=samples)
            stamps = stamps - pd.Timedelta(reference.get("label_offset_minutes", 0), "min")
            if np.all(stamps.isin(available)):
                field = rate.sel(time=stamps).load().mean("time", skipna=False) * reference["to_mm_per_hour"]
                frames.append(regrid(field, target_lat, target_lon))
            else:
                frames.append(
                    xr.DataArray(
                        np.full((len(target_lat), len(target_lon)), np.nan, "float32"),
                        dims=("latitude", "longitude"),
                        coords={"latitude": target_lat, "longitude": target_lon},
                    )
                )
        return xr.concat([f.drop_vars("time", errors="ignore") for f in frames], dim=pd.Index(hours, name="time"))
    else:
        raise ValueError(f"unknown gridded reference type {reference['type']!r}")
    return regrid(hourly.transpose("time", "latitude", "longitude"), target_lat, target_lon)


def load_reference(name, reference, hours, box, target_lat, target_lon, cache):
    """Hourly depths of a gridded reference for the given hours, read and cached one day at a time.

    Args:
        name (`str`): reference name, used for the cache folder.
        reference (`dict`): the reference's entry in `configs/sources.yaml`.
        hours (`pd.DatetimeIndex`): ends of the hours needed.
        box (`dict`): region limits.
        target_lat (`np.ndarray`): target latitudes.
        target_lon (`np.ndarray`): target longitudes.
        cache (`str` or `Path`): cache folder.

    Returns:
        `xr.DataArray` of shape `(time, latitude, longitude)`: hourly depths in mm, NaN where unavailable.
    """
    hours = pd.DatetimeIndex(hours)
    folder = Path(cache) / "references" / grid_name(target_lat, target_lon) / name
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for day in sorted({(hour - pd.Timedelta(hours=1)).normalize() for hour in hours}):
        path = folder / f"{day:%Y%m%d}.nc"
        if not path.exists():
            try:
                portable(read_reference_day(reference, day, box, target_lat, target_lon)).to_netcdf(path)
                logger.info("%s: cached %s", name, f"{day:%Y-%m-%d}")
            except (KeyError, ValueError, OSError) as error:
                logger.warning("%s: %s unavailable (%s)", name, f"{day:%Y-%m-%d}", error)
                continue
        frames.append(xr.open_dataarray(path).load())
    if not frames:
        raise ValueError(f"{name}: no data for the requested hours")
    return xr.concat(frames, dim="time").reindex(time=hours)
