"""Precipitation forecasts on a common layout: `(lead_time, member, latitude, longitude)`, in mm per step.

Sources are described in `configs/sources.yaml`; most come from the dynamical.org catalog, which stores forecasts
from many centres as cloud-optimised Zarr with the same coordinates.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from precipitation_benchmark.processing.accumulation import accumulate, step_depths
from precipitation_benchmark.processing.regridding import grid_name, regrid, select_box


logger = logging.getLogger(__name__)


NETCDF_LOCK = threading.Lock()


def save(field, path):
    """Writes a field to netCDF through a temporary file, one writer at a time (the netCDF library is not
    thread-safe), so an interrupted run never leaves a truncated file in the cache."""
    temporary = path.with_suffix(".part")
    with NETCDF_LOCK:
        field.to_netcdf(temporary)
    temporary.replace(path)


def parallel(function, items, workers):
    """Calls `function` on every item with `workers` threads; downloads spend most of their time waiting.

    Dask is imported before the threads start: xarray imports it on first use, and several threads importing it at
    once can deadlock.
    """
    if workers <= 1 or len(items) <= 1:
        for item in items:
            function(item)
        return
    import dask  # noqa: F401

    with ThreadPoolExecutor(workers) as pool:
        for future in [pool.submit(function, item) for item in items]:
            future.result()  # re-raises the first error


def open_catalog_dataset(dataset_id, identifier="precipitation-benchmark"):
    """Opens a dataset of the dynamical.org catalog lazily."""
    import dynamical_catalog

    dynamical_catalog.set_identifier(identifier)
    return dynamical_catalog.open(dataset_id)


def read_forecast(dataset, source, init_time, lead_times, box, target_lat, target_lon, members=None):
    """Reads one initialisation of a forecast and returns its depth per step on the target grid.

    Args:
        dataset (`xr.Dataset`): the opened source dataset.
        source (`dict`): the source's entry in `configs/sources.yaml` (`variable`, `kind`, optional `member_dim`,
            `select` and `regrid`).
        init_time (`pd.Timestamp`): initialisation time.
        lead_times (`np.ndarray` of `np.timedelta64`): lead times to read, including the step before the first one
            needed, so that rates can be turned into depths.
        box (`dict`): region limits.
        target_lat (`np.ndarray`): target latitudes.
        target_lon (`np.ndarray`): target longitudes.
        members (`int`, *optional*): keep only the first `members` members.

    Returns:
        `xr.DataArray` of shape `(lead_time, member, latitude, longitude)`: depths in mm per step, labelled by the
        end of each step.
    """
    field = dataset[source["variable"]].sel(init_time=init_time)
    for dim, value in source.get("select", {}).items():
        field = field.sel({dim: value})
    available = field.lead_time.values
    wanted = available[(available >= lead_times.min()) & (available <= lead_times.max())]
    field = field.sel(lead_time=wanted)
    member_dim = source.get("member_dim")
    if member_dim:
        if members is not None:
            field = field.isel({member_dim: slice(0, members)})
        field = field.rename({member_dim: "member"})
    else:
        field = field.expand_dims(member=[0])
    regridded = source.get("regrid", False)
    field = select_box(field, box, margin=0.5 if regridded else 0.01).load()
    depths = step_depths(field, source["kind"]).transpose("lead_time", "member", "latitude", "longitude")
    if regridded:
        return regrid(depths, target_lat, target_lon)
    return depths.sel(latitude=target_lat, longitude=target_lon, method="nearest", tolerance=0.01).assign_coords(
        latitude=target_lat, longitude=target_lon
    )


def load_forecasts(
    name, source, init_times, lead_times, box, target_lat, target_lon, hours, cache, members=None, workers=8
):
    """Forecasts of one source for several initialisations, accumulated over `hours`, cached per initialisation.

    Args:
        name (`str`): source name, used for the cache folder.
        source (`dict`): the source's entry in `configs/sources.yaml`.
        init_times (`pd.DatetimeIndex`): initialisation times.
        lead_times (`np.ndarray` of `np.timedelta64`): ends of the windows to evaluate.
        box (`dict`): region limits.
        target_lat (`np.ndarray`): target latitudes.
        target_lon (`np.ndarray`): target longitudes.
        hours (`int`, *optional*): accumulation window; `None` keeps the source's native steps.
        cache (`str` or `Path`): folder for cached initialisations.
        members (`int`, *optional*): keep only the first `members` members.
        workers (`int`, *optional*, defaults to 8): initialisations downloaded at the same time, at most the source's
            own `download_workers` when it sets one.

    Returns:
        `xr.DataArray` of shape `(init_time, lead_time, member, latitude, longitude)`, in mm per window, backed by
        the cached files and read on demand. Missing initialisations are filled with NaN, so every source has the
        same initialisations.
    """
    # The folder names everything the cached files depend on, so regions, windows and member counts never mix.
    window = f"{hours}h" if hours else "native"
    folder = (
        Path(cache) / "forecasts" / grid_name(target_lat, target_lon) / name / f"{window}_{members or 'all'}members"
    )
    folder.mkdir(parents=True, exist_ok=True)
    first_start = lead_times.min() - np.timedelta64(hours or 0, "h")
    read_from = max(first_start - np.timedelta64(6, "h"), np.timedelta64(0, "h"))
    init_times = pd.DatetimeIndex(init_times)
    missing = [init for init in init_times if not (folder / f"{init:%Y%m%dT%H}.nc").exists()]
    if missing:
        dataset = open_catalog_dataset(source["catalog"])
        available = dataset.indexes["init_time"]
        start = pd.Timestamp(source.get("valid_from", 0))
        to_read = [init for init in missing if init in available and init >= start]
        for init in sorted(set(missing) - set(to_read)):
            logger.info("%s: no forecast initialised at %s", name, init)

        def download(init_time):
            depths = read_forecast(
                dataset,
                source,
                init_time,
                np.array([read_from, lead_times.max()]),
                box,
                target_lat,
                target_lon,
                members,
            )
            windows = accumulate(depths, hours, start=step_start(dataset.lead_time.values, depths))
            windows = windows.sel(lead_time=[lead for lead in lead_times if lead in windows.lead_time.values])
            save(portable(windows), folder / f"{init_time:%Y%m%dT%H}.nc")
            logger.info("%s: cached %s", name, init_time)

        # Some sources need several GB per initialisation while reading: their own limit keeps memory bounded.
        parallel(download, to_read, min(workers, source.get("download_workers", workers)))
    frames = []
    for init_time in init_times:
        path = folder / f"{init_time:%Y%m%dT%H}.nc"
        if path.exists():
            # Opened lazily, one block per lead time: the benchmark reads one lead time at a time, so only that part
            # of each file is read, and a large region or many members never has to fit in memory at once.
            frames.append(xr.open_dataarray(path, chunks={"lead_time": 1}).expand_dims(init_time=[init_time]))
    if not frames:
        raise ValueError(f"{name}: no forecast found for the requested initialisations")
    # Window lengths depend on the lead time only. Initialisations can hold different lead times (a forecast cut
    # short, a step missing), so they are gathered per lead time rather than concatenated with the fields.
    windows = {}
    for frame in frames:
        for lead, hours in zip(frame.lead_time.values, frame.window_hours.values):
            windows.setdefault(lead, float(hours))
    frames = [frame.drop_vars("window_hours") for frame in frames]
    stacked = xr.concat(frames, dim="init_time", join="outer")
    stacked = stacked.reindex(init_time=pd.DatetimeIndex(init_times), lead_time=lead_times)
    return stacked.assign_coords(window_hours=("lead_time", [float(windows.get(lead, np.nan)) for lead in lead_times]))


def step_start(available, depths):
    """Start of the first step held in `depths`: the source lead time just before its first label.

    For a source whose first lead time already closes a step (stored depths starting at 6 h, say), the step is
    assumed to be as long as the next one, and to start no earlier than the initialisation.
    """
    position = int(np.flatnonzero(available == depths.lead_time.values[0])[0])
    if position > 0:
        return available[position - 1]
    step = available[1] - available[0]
    return max(available[0] - step, np.timedelta64(0, "ns"))


def portable(field):
    """Keeps dimension coordinates and `window_hours`, without attributes, in float32, ready to save to netCDF."""
    keep = set(field.dims) | {"window_hours"}
    field = field.drop_vars([name for name in field.coords if name not in keep])
    for name in field.coords:
        field[name].attrs = {}
    field.attrs = {key: value for key, value in field.attrs.items() if isinstance(value, (str, int, float))}
    return field.astype("float32")
