"""Hourly gridded references on the evaluation grid: PARDIG and analyses from the dynamical.org catalog (MRMS).

Every reference is turned into hourly depths in mm, labelled by the end of the hour, then conservatively averaged
onto the evaluation grid. Days are cached, so a reference is read once for all forecasts.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from precipitation_benchmark.data.forecasts import open_catalog_dataset, parallel, portable, save
from precipitation_benchmark.processing.regridding import ConservativeRegridder, grid_name, regrid, select_box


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


def read_time_steps(reference, stamps, box):
    """Reads a reference stored as one Zarr store per time step (PARDIG after its archive), at the given times.

    `steps_url` is a template with a `{time}` field, e.g. `gs://bucket/{time:%Y%m%dT%H%M%S}/predictions.zarr`.
    Missing time steps are left out, so the hours they belong to come out missing.

    Returns:
        `xr.DataArray` with a `time` dimension, cropped to the box.

    Raises:
        `ValueError`: when none of the time steps exists.
    """

    def read_step(stamp):
        try:
            dataset = open_store(reference["steps_url"].format(time=stamp))
        except Exception:  # a time step that was never published
            return None
        field = select_box(dataset[reference["variable"]].drop_vars("time", errors="ignore"), box, margin=0.5)
        return field.load().expand_dims(time=[stamp])

    with ThreadPoolExecutor(reference.get("step_workers", 8)) as pool:  # small files: mostly waiting on the network
        frames = [frame for frame in pool.map(read_step, stamps) if frame is not None]
    if not frames:
        raise ValueError("no sample in these hours")
    return xr.concat(frames, dim="time")


def read_reference_day(reference, day, box, target_lat, target_lon):
    """Reads the 24 hours ending on `day` + 1 h ... `day` + 24 h of PARDIG, on the target grid, from its archive or,
    after it, from its per-step stores.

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
        if rate.sizes["time"] == 0 and "steps_url" in reference:
            stamps = pd.date_range(first, hours[-1], freq=pd.Timedelta(hours=1) / samples)
            rate = read_time_steps(reference, stamps, box)
        hourly = sub_hourly_depths(rate, hours, samples, reference["to_mm_per_hour"])
    else:
        raise ValueError(f"unknown gridded reference type {reference['type']!r}")
    return regrid(hourly.transpose("time", "latitude", "longitude"), target_lat, target_lon)


def sample_times(hours, reference):
    """Times of the samples that make up each hour: `samples_per_hour` samples ending with the hour, shifted back by
    `label_offset_minutes` for sources labelled by the start of each interval."""
    samples = reference.get("samples_per_hour", 1)
    offset = pd.Timedelta(reference.get("label_offset_minutes", 0), "min")
    step = pd.Timedelta(hours=1) / samples
    return [pd.date_range(hour - step * (samples - 1), hour, periods=samples) - offset for hour in hours]


def read_catalog_hours(reference, hours, box, target_lat, target_lon, tile=256, min_coverage=0.9, workers=8):
    """Hourly depths of a catalog analysis on the target grid, read the way the data is stored.

    Analyses such as MRMS and IMERG are stored for long time series: each chunk holds weeks of one small tile.
    Reading one hour at a time would decompress those weeks for every hour, so the data is read one storage block of
    time at a time, tile by tile, and each tile is conservatively regridded as it is read.

    Args:
        reference (`dict`): the reference's entry in `configs/sources.yaml`.
        hours (`pd.DatetimeIndex`): ends of the hours wanted.
        box (`dict`): region limits.
        target_lat (`np.ndarray`): target latitudes.
        target_lon (`np.ndarray`): target longitudes.
        tile (`int`, *optional*, defaults to 256): source cells read at once along each spatial axis.
        min_coverage (`float`, *optional*, defaults to 0.9): share of a target cell that must be observed.
        workers (`int`, *optional*, defaults to 8): tiles read at the same time.

    Returns:
        `xr.DataArray` of shape `(time, latitude, longitude)`: hourly depths in mm; an hour with a missing sample is
        missing.
    """
    field = open_catalog_dataset(reference["catalog"])[reference["variable"]]
    block_length = (field.encoding.get("chunks") or (1,))[0]
    available = pd.DatetimeIndex(field.time.values)
    rate = select_box(field, box, margin=0.5)
    regridder = ConservativeRegridder(
        rate.latitude.values, rate.longitude.values, target_lat, target_lon, min_coverage
    )
    stamps = sample_times(hours, reference)
    wanted = pd.DatetimeIndex(sorted({stamp for group in stamps for stamp in group if stamp in available}))
    positions = available.get_indexer(wanted)
    total = np.zeros((len(wanted), len(target_lat), len(target_lon)))
    area = np.zeros_like(total)
    rows, columns = rate.sizes["latitude"], rate.sizes["longitude"]
    lock = threading.Lock()
    tiles = [(top, left) for top in range(0, rows, tile) for left in range(0, columns, tile)]
    for block in np.unique(positions // block_length):
        inside = np.flatnonzero(positions // block_length == block)

        def read_tile(corner, inside=inside):
            top, left = corner
            lat_weights = regridder.lat_weights[:, top : top + tile]
            lon_weights = regridder.lon_weights[:, left : left + tile]
            part = rate.isel(
                time=positions[inside], latitude=slice(top, top + tile), longitude=slice(left, left + tile)
            ).values
            observed = np.isfinite(part)
            contribution = lat_weights @ np.where(observed, part, 0.0) @ lon_weights.T
            coverage = lat_weights @ observed.astype("float64") @ lon_weights.T
            with lock:
                total[inside] += contribution
                area[inside] += coverage

        parallel(read_tile, tiles, workers)
        logger.info("read %s up to %s", reference["catalog"], wanted[inside[-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / area
    mean[area < min_coverage * regridder.full_area] = np.nan
    index = {stamp: i for i, stamp in enumerate(wanted)}
    hourly = np.full((len(hours), len(target_lat), len(target_lon)), np.nan)
    for i, group in enumerate(stamps):
        if all(stamp in index for stamp in group):
            hourly[i] = mean[[index[stamp] for stamp in group]].mean(0) * reference["to_mm_per_hour"]
    return xr.DataArray(
        hourly.astype("float32"),
        dims=("time", "latitude", "longitude"),
        coords={"time": pd.DatetimeIndex(hours), "latitude": target_lat, "longitude": target_lon},
    )


def load_reference(name, reference, hours, box, target_lat, target_lon, cache, workers=8):
    """Hourly depths of a gridded reference for the given hours, cached one day at a time.

    PARDIG is read day by day. Catalog analyses are read for every missing day at once, in their storage blocks,
    then cached per day.

    Args:
        name (`str`): reference name, used for the cache folder.
        reference (`dict`): the reference's entry in `configs/sources.yaml`.
        hours (`pd.DatetimeIndex`): ends of the hours needed.
        box (`dict`): region limits.
        target_lat (`np.ndarray`): target latitudes.
        target_lon (`np.ndarray`): target longitudes.
        cache (`str` or `Path`): cache folder.
        workers (`int`, *optional*, defaults to 8): days (PARDIG) or tiles (catalog) read at the same time.

    Returns:
        `xr.DataArray` of shape `(time, latitude, longitude)`: hourly depths in mm, NaN where unavailable.
    """
    hours = pd.DatetimeIndex(hours)
    folder = Path(cache) / "references" / grid_name(target_lat, target_lon) / name
    folder.mkdir(parents=True, exist_ok=True)
    days = sorted({(hour - pd.Timedelta(hours=1)).normalize() for hour in hours})
    missing = [day for day in days if not (folder / f"{day:%Y%m%d}.nc").exists()]
    if missing and reference["type"] == "catalog":
        day_hours = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in missing for h in range(1, 25)])
        hourly = read_catalog_hours(reference, day_hours, box, target_lat, target_lon, workers=workers)
        for day in missing:
            day_slice = hourly.sel(time=slice(day + pd.Timedelta(hours=1), day + pd.Timedelta(hours=24)))
            save(portable(day_slice), folder / f"{day:%Y%m%d}.nc")
        logger.info("%s: cached %d days", name, len(missing))
    if missing and reference["type"] == "pardig":

        def read_day(day):
            try:
                save(
                    portable(read_reference_day(reference, day, box, target_lat, target_lon)),
                    folder / f"{day:%Y%m%d}.nc",
                )
                logger.info("%s: cached %s", name, f"{day:%Y-%m-%d}")
            except (KeyError, ValueError, OSError) as error:
                logger.warning("%s: %s unavailable (%s)", name, f"{day:%Y-%m-%d}", error)

        parallel(read_day, missing, workers)
    frames = [
        xr.open_dataarray(folder / f"{day:%Y%m%d}.nc").load() for day in days if (folder / f"{day:%Y%m%d}.nc").exists()
    ]
    if not frames:
        raise ValueError(f"{name}: no data for the requested hours")
    return xr.concat(frames, dim="time").reindex(time=hours)
