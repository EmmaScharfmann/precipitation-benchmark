"""Scores of several forecasts against several references, for every lead time."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from precipitation_benchmark.config import optional_int
from precipitation_benchmark.data import observations
from precipitation_benchmark.data.forecasts import load_forecasts
from precipitation_benchmark.data.references import load_reference
from precipitation_benchmark.evaluation import metrics
from precipitation_benchmark.processing.accumulation import window_sums
from precipitation_benchmark.processing.regridding import target_grid


logger = logging.getLogger(__name__)
KILOMETRES_PER_DEGREE = 111.2


def initialisation_times(start, end, hours=(0,), every_days=1):
    """Initialisation times from `start` to `end` (days, inclusive), at the given hours, every `every_days` days."""
    days = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=f"{every_days}D")
    return pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in days for hour in hours])


def lead_times(first, last, step):
    """Lead times from `first` to `last` hours, every `step` hours, as `np.timedelta64`."""
    return np.arange(first, last + 1, step).astype("timedelta64[h]").astype("timedelta64[ns]")


def hours_needed(init_times, leads, windows):
    """Every hour (labelled by its end) inside the windows ending at `init + lead`."""
    hours = set()
    for lead, window in zip(leads, windows):
        if np.isnan(window):
            continue
        for valid in pd.DatetimeIndex(init_times) + pd.Timedelta(lead):
            hours.update(pd.date_range(valid - pd.Timedelta(hours=int(window) - 1), valid, freq="h"))
    return pd.DatetimeIndex(sorted(hours))


class References:
    """Loads each reference once, as hourly depths, and returns window sums for any valid times."""

    def __init__(self, settings, sources, latitudes, longitudes, box):
        self.settings, self.sources, self.box = settings, sources, box
        self.latitudes, self.longitudes = latitudes, longitudes
        self.hourly, self.stations = {}, {}

    def prepare(self, name, hours):
        reference = self.sources["references"][name]
        cache = self.settings["cache_dir"]
        if reference["type"] in ("pardig", "catalog"):
            self.hourly[name] = load_reference(
                name, reference, hours, self.box, self.latitudes, self.longitudes, cache
            )
        elif reference["type"] == "euradclim":
            values = observations.load_euradclim(hours, self.latitudes, self.longitudes, cache)
            self.hourly[name] = xr.DataArray(
                values,
                dims=("time", "latitude", "longitude"),
                coords={"time": hours, "latitude": self.latitudes, "longitude": self.longitudes},
            )
        elif reference["type"] == "meteo_france_gauges":
            box = (self.box["south"], self.box["north"], self.box["west"], self.box["east"])
            gauges = observations.load_gauges(hours, cache, bbox=box)
            values, stations = observations.gauge_matrix(
                gauges, hours, self.latitudes, self.longitudes, reference.get("min_fraction", 0.9)
            )
            self.hourly[name] = xr.DataArray(values, dims=("time", "station"), coords={"time": hours})
            self.stations[name] = stations
        else:
            raise ValueError(f"unknown reference type {reference['type']!r}")

    def windows(self, name, valid_times, hours):
        """Reference depths over `hours` ending at each valid time: `(valid_time, ...)` in mm."""
        return window_sums(self.hourly[name], valid_times, hours)

    def gridded(self, name):
        return name not in self.stations


def run(settings, sources):
    """Runs the benchmark described by `settings` and writes scores to `settings["output_dir"]`.

    Args:
        settings (`dict`): merged settings from the YAML file and command line (see `configs/france.yaml`).
        sources (`dict`): forecast and reference descriptions (see `configs/sources.yaml`).

    Returns:
        `pd.DataFrame`: one row per forecast, reference, lead time and score.
    """
    box = settings["regions"][settings["region"]]
    latitudes, longitudes = target_grid(box, settings["grid_degrees"])
    cell_km = KILOMETRES_PER_DEGREE * settings["grid_degrees"]
    period = settings["period"]
    init_times = initialisation_times(
        settings.get("start", period["start"]),
        settings.get("end", period["end"]),
        period.get("init_hours", [0]),
        period.get("every_days", 1),
    )
    leads = lead_times(**settings["lead_times_hours"])
    hours = optional_int(settings.get("accumulation_hours"))
    members = optional_int(settings.get("members"))
    thresholds = tuple(settings.get("thresholds_mm", metrics.THRESHOLDS))
    sizes = tuple(settings.get("fss_sizes_cells", metrics.FSS_SIZES))
    logger.info(
        "%d initialisations, %d lead times, grid %d x %d",
        len(init_times),
        len(leads),
        *map(len, (latitudes, longitudes)),
    )

    forecasts = {}
    for name in settings["forecasts"]:
        source = sources["forecasts"][name]
        forecasts[name] = load_forecasts(
            name, source, init_times, leads, box, latitudes, longitudes, hours, settings["cache_dir"], members
        )

    references = References(settings, sources, latitudes, longitudes, box)
    needed = pd.DatetimeIndex([])
    for field in forecasts.values():
        needed = needed.union(hours_needed(init_times, field.lead_time.values, field.window_hours.values))
    for name in settings["references"]:
        references.prepare(name, needed)

    rows, details = [], {}
    for lead in leads:
        lead_hours = int(lead / np.timedelta64(1, "h"))
        valid = pd.DatetimeIndex(init_times) + pd.Timedelta(lead)
        for reference_name in settings["references"]:
            available = {name: available_cases(field, lead) for name, field in forecasts.items()}
            shared = np.logical_and.reduce(list(available.values()))
            for name, field in forecasts.items():
                cases = shared if settings.get("common_cases", True) else available[name]
                window = field.window_hours.sel(lead_time=lead).item()
                if np.isnan(window):
                    continue
                observed = references.windows(reference_name, valid, int(window)).values
                predicted = field.sel(lead_time=lead).transpose("init_time", "member", "latitude", "longitude").values
                if not references.gridded(reference_name):
                    stations = references.stations[reference_name]
                    predicted = predicted[..., stations.row.values, stations.col.values]
                observed = np.where(cases.reshape(-1, *[1] * (observed.ndim - 1)), observed, np.nan)
                predicted = np.nan_to_num(predicted)  # only for cases already masked out of the reference
                scores = metrics.all_scores(
                    predicted, observed, references.gridded(reference_name), cell_km, thresholds, sizes
                )
                if scores is None:
                    continue
                details[f"{name}|{reference_name}|{lead_hours}"] = scores
                rows += flatten(scores, name, reference_name, lead_hours, int(window))
    table = pd.DataFrame(rows)
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "scores.csv", index=False)
    (output / "scores.json").write_text(json.dumps(details))
    (output / "settings.json").write_text(json.dumps(settings, default=str, indent=1))
    logger.info("wrote %d scores to %s", len(table), output)
    return table


def available_cases(field, lead):
    """Initialisations for which a forecast has a complete field at one lead time."""
    return np.isfinite(field.sel(lead_time=lead)).all(("member", "latitude", "longitude")).values


def flatten(scores, forecast, reference, lead_hours, window_hours):
    """One row per numeric score, for the CSV table."""
    rows = []
    for group, values in scores.items():
        for key, value in values.items():
            if isinstance(value, (int, float)) or value is None:
                rows.append(
                    {
                        "forecast": forecast,
                        "reference": reference,
                        "lead_time_hours": lead_hours,
                        "window_hours": window_hours,
                        "group": group,
                        "score": key,
                        "value": value,
                    }
                )
    return rows
