"""Regular latitude-longitude grids and conservative averaging between them."""

import numpy as np
import xarray as xr


def target_grid(box, resolution):
    """Cell centres of a regular grid aligned on multiples of `resolution`, inside a box.

    Args:
        box (`dict`): `south`, `north`, `west` and `east` limits in degrees, longitudes in [-180, 180].
        resolution (`float`): cell size in degrees.

    Returns:
        `tuple(np.ndarray, np.ndarray)`: ascending latitudes and longitudes.
    """

    def centres(low, high):
        first, last = np.ceil(low / resolution - 1e-9), np.floor(high / resolution + 1e-9)
        return np.round(np.arange(first, last + 1) * resolution, 6)

    return centres(box["south"], box["north"]), centres(box["west"], box["east"])


def grid_name(latitudes, longitudes):
    """Short name of a regular grid from its extent and spacing, for cache folders: `41.5N-51.5N_5.5W-10E_0.25`."""

    def degrees(value, positive, negative):
        return f"{abs(value):g}{positive if value >= 0 else negative}"

    step = float(np.round(np.diff(latitudes).mean(), 6))
    return (
        f"{degrees(latitudes[0], 'N', 'S')}-{degrees(latitudes[-1], 'N', 'S')}_"
        f"{degrees(longitudes[0], 'E', 'W')}-{degrees(longitudes[-1], 'E', 'W')}_{step:g}"
    )


def cell_edges(centres):
    """Edges of cells around regularly spaced, ascending centres."""
    step = np.diff(centres).mean()
    return np.concatenate([[centres[0] - step / 2], centres[:-1] + step / 2, [centres[-1] + step / 2]])


def overlap_weights(source, target):
    """Fraction of each source cell lying in each target cell, along one axis.

    Args:
        source (`np.ndarray` of shape `(n_source,)`): ascending source cell centres.
        target (`np.ndarray` of shape `(n_target,)`): ascending target cell centres.

    Returns:
        `np.ndarray` of shape `(n_target, n_source)`: overlap lengths divided by the source cell length.
    """
    source_edges, target_edges = cell_edges(source), cell_edges(target)
    low = np.maximum(target_edges[:-1, None], source_edges[None, :-1])
    high = np.minimum(target_edges[1:, None], source_edges[None, 1:])
    return np.clip(high - low, 0, None) / np.diff(source_edges)[None, :]


class ConservativeRegridder:
    """Averages a regular latitude-longitude field onto a coarser regular grid, weighting by overlap.

    Missing source values are left out of the average; a target cell is missing when less than `min_coverage` of its
    area has data, for example over the sea for radar or outside a regional product. Cells are weighted by their
    extent in degrees, which is accurate within the few tenths of a degree of a target cell.

    Args:
        source_lat (`np.ndarray`): source latitudes, ascending or descending.
        source_lon (`np.ndarray`): source longitudes, ascending or descending.
        target_lat (`np.ndarray`): ascending target latitudes.
        target_lon (`np.ndarray`): ascending target longitudes.
        min_coverage (`float`, *optional*, defaults to 0.9): share of a target cell that must be observed.
    """

    def __init__(self, source_lat, source_lon, target_lat, target_lon, min_coverage=0.9):
        self.lat_order = np.argsort(source_lat)
        self.lon_order = np.argsort(source_lon)
        self.lat_weights = overlap_weights(np.asarray(source_lat)[self.lat_order], target_lat)
        self.lon_weights = overlap_weights(np.asarray(source_lon)[self.lon_order], target_lon)
        target_step = (np.diff(target_lat).mean(), np.diff(target_lon).mean())
        source_step = (abs(np.diff(source_lat).mean()), abs(np.diff(source_lon).mean()))
        self.full_area = (target_step[0] / source_step[0]) * (target_step[1] / source_step[1])
        self.min_coverage = min_coverage

    def __call__(self, values):
        """Regrids `values` of shape `(..., n_source_lat, n_source_lon)` to `(..., n_target_lat, n_target_lon)`."""
        values = np.asarray(values, dtype="float64")[..., self.lat_order, :][..., self.lon_order]
        observed = np.isfinite(values)
        total = self.lat_weights @ np.where(observed, values, 0.0) @ self.lon_weights.T
        area = self.lat_weights @ observed.astype("float64") @ self.lon_weights.T
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = total / area
        mean[area < self.min_coverage * self.full_area] = np.nan
        return mean.astype("float32")


def regrid(field, target_lat, target_lon, lat_dim="latitude", lon_dim="longitude", min_coverage=0.9):
    """Conservatively regrids a field's last two dimensions onto a target grid.

    Args:
        field (`xr.DataArray`): field whose two last dimensions are `lat_dim` and `lon_dim`.
        target_lat (`np.ndarray`): ascending target latitudes.
        target_lon (`np.ndarray`): ascending target longitudes.
        lat_dim (`str`, *optional*, defaults to `"latitude"`): latitude dimension name.
        lon_dim (`str`, *optional*, defaults to `"longitude"`): longitude dimension name.
        min_coverage (`float`, *optional*, defaults to 0.9): share of a target cell that must be observed.

    Returns:
        `xr.DataArray`: the field on the target grid, with dimensions renamed `latitude` and `longitude`.
    """
    field = field.transpose(..., lat_dim, lon_dim)
    regridder = ConservativeRegridder(
        field[lat_dim].values, field[lon_dim].values, target_lat, target_lon, min_coverage
    )
    other = [dim for dim in field.dims if dim not in (lat_dim, lon_dim)]
    coords = {name: coord for name, coord in field.coords.items() if set(coord.dims) <= set(other)}
    return xr.DataArray(
        regridder(field.values),
        dims=[*other, "latitude", "longitude"],
        coords={**coords, "latitude": target_lat, "longitude": target_lon},
        attrs=field.attrs,
    )


def select_box(dataset, box, margin=0.0):
    """Selects a latitude-longitude box from a dataset, handling 0-360 longitudes and descending latitudes.

    Args:
        dataset (`xr.Dataset` or `xr.DataArray`): data with `latitude`/`longitude` or `lat`/`lon` coordinates.
        box (`dict`): `south`, `north`, `west`, `east` in degrees, longitudes in [-180, 180].
        margin (`float`, *optional*, defaults to 0): degrees added on every side.

    Returns:
        Same type as `dataset`, with ascending `latitude` and `longitude` in [-180, 180].
    """
    names = {"lat": "latitude", "lon": "longitude", "y": "latitude", "x": "longitude"}
    dataset = dataset.rename({k: v for k, v in names.items() if k in dataset.dims and v not in dataset.dims})
    longitude = dataset.longitude.values
    if longitude.max() > 180:
        dataset = dataset.assign_coords(longitude=((longitude + 180) % 360) - 180)
    dataset = dataset.sortby("longitude").sortby("latitude")
    return dataset.sel(
        latitude=slice(box["south"] - margin, box["north"] + margin),
        longitude=slice(box["west"] - margin, box["east"] + margin),
    )
