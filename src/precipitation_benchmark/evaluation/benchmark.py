"""Scores of several forecasts against several references, for every lead time."""

import json
import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from precipitation_benchmark.config import optional_int
from precipitation_benchmark.data import observations
from precipitation_benchmark.data.climatology import load_climatology
from precipitation_benchmark.data.forecasts import load_forecasts
from precipitation_benchmark.data.references import load_reference
from precipitation_benchmark.evaluation import metrics, scoring
from precipitation_benchmark.evaluation.bootstrap import add_sums, interval
from precipitation_benchmark.processing.accumulation import window_sums
from precipitation_benchmark.processing.regridding import target_grid


logger = logging.getLogger(__name__)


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
                name,
                reference,
                hours,
                self.box,
                self.latitudes,
                self.longitudes,
                cache,
                int(self.settings.get("workers", 8)),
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
    options = ScoringOptions(
        thresholds=tuple(settings.get("thresholds_mm", metrics.DEFAULT_THRESHOLDS)),
        sizes=tuple(settings.get("fss_sizes_cells", metrics.DEFAULT_FSS_SIZES)),
        metrics=settings.get("metrics"),
        samples=int(settings.get("bootstrap_samples", 500)),
        block=int(settings.get("bootstrap_block", 1)),
        confidence=float(settings.get("confidence", 0.9)),
        baseline=settings.get("baseline_forecast") or settings["forecasts"][0],
        common_cases=settings.get("common_cases", True),
    )
    logger.info(
        "%d initialisations, %d lead times, grid %d x %d",
        len(init_times),
        len(leads),
        *map(len, (latitudes, longitudes)),
    )

    forecasts = {}
    for name in settings["forecasts"]:
        source = sources["forecasts"][name]
        if source.get("type") == "climatology":
            forecasts[name] = load_climatology(
                name,
                source,
                sources["references"][source["reference"]],
                init_times,
                leads,
                box,
                latitudes,
                longitudes,
                hours,
                settings["cache_dir"],
                int(settings.get("workers", 8)),
            )
            continue
        forecasts[name] = load_forecasts(
            name,
            source,
            init_times,
            leads,
            box,
            latitudes,
            longitudes,
            hours,
            settings["cache_dir"],
            members,
            int(settings.get("workers", 8)),
        )

    references = References(settings, sources, latitudes, longitudes, box)
    needed = pd.DatetimeIndex([])
    for field in forecasts.values():
        needed = needed.union(hours_needed(init_times, field.lead_time.values, field.window_hours.values))
    for name in settings["references"]:
        references.prepare(name, needed)

    rows, details = [], {}
    daily = DailyScores(options)
    workers = int(settings.get("workers", 8))
    # Fresh processes ("spawn"): forking a process that already runs download threads can deadlock.
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    # Forecasts given at rain gauges (a climatology per station), by station identifier.
    station_ids = {name: field.station_id.values for name, field in forecasts.items() if "station" in field.dims}
    started = time.monotonic()
    for number, lead in enumerate(leads, 1):
        lead_hours = int(lead / np.timedelta64(1, "h"))
        # One lead time of every forecast in memory: (init_time, member, latitude, longitude), or (init_time, member,
        # station) for a forecast given at rain gauges.
        slices = {
            name: field.sel(lead_time=lead).transpose("init_time", "member", ...).values
            for name, field in forecasts.items()
        }
        windows = {name: field.window_hours.sel(lead_time=lead).item() for name, field in forecasts.items()}
        valid = pd.DatetimeIndex(init_times) + pd.Timedelta(lead)
        for reference_name in settings["references"]:
            results = score_lead(slices, windows, valid, references, reference_name, options, station_ids)
            evaluated = score_all(results, lead_hours, options, pool)
            new_rows, new_details = summarise(results, evaluated, reference_name, lead_hours, options)
            rows += new_rows
            details.update(new_details)
            daily.add(reference_name, lead_hours, evaluated)
        elapsed = time.monotonic() - started
        logger.info(
            "scored lead time %d h (%d/%d), %.0f s so far, about %.0f s left",
            lead_hours,
            number,
            len(leads),
            elapsed,
            elapsed / number * (len(leads) - number),
        )
    if pool is not None:
        pool.shutdown()
    table = pd.DataFrame(rows)
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "scores.csv", index=False)
    pd.DataFrame(daily.rows()).to_csv(output / "scores_daily.csv", index=False)
    (output / "scores.json").write_text(json.dumps(details))
    (output / "settings.json").write_text(json.dumps(settings, default=str, indent=1))
    logger.info("wrote %d scores to %s (baseline for differences: %s)", len(table), output, options.baseline)
    return table


@dataclass
class ScoringOptions:
    """Thresholds (mm), FSS window sizes (cells), bootstrap samples, block length (initialisations drawn together) and
    confidence, the forecast that differences are taken against, and the metrics scored (all when None)."""

    thresholds: tuple
    sizes: tuple
    samples: int
    confidence: float
    baseline: str
    common_cases: bool = True
    block: int = 1
    metrics: list | None = None


def score_lead(slices, windows, valid, references, reference_name, options, station_ids=None):
    """What every forecast is scored on at one lead time against one reference.

    Args:
        slices (`dict(str, np.ndarray)`): each forecast at this lead time, `(init_time, member, latitude, longitude)`,
            or `(init_time, member, station)` for a forecast given at rain gauges.
        windows (`dict(str, float)`): each forecast's window length at this lead time, NaN if it has none.
        valid (`pd.DatetimeIndex`): valid times, one per initialisation.
        references (`References`): the loaded references.
        reference_name (`str`): the reference to score against.
        options (`ScoringOptions`): scoring settings.
        station_ids (`dict(str, np.ndarray)`, *optional*): station identifiers of the forecasts given at gauges. They
            are scored against gauges only, station by station; a station they have no value for is left out of
            their scores, not of the other forecasts'.

    Returns:
        `dict`: per forecast, the forecast and observed arrays to score, the window length and whether it is gridded.
    """
    station_ids = station_ids or {}
    gridded = references.gridded(reference_name)
    available = {
        # A forecast at gauges may lack some stations: a case is missing only when it has no value at all.
        name: np.isfinite(values).any(tuple(range(1, values.ndim)))
        if name in station_ids
        else np.isfinite(values).all(tuple(range(1, values.ndim)))
        for name, values in slices.items()
    }
    shared = np.logical_and.reduce(list(available.values()))
    results = {}
    for name, predicted in slices.items():
        if np.isnan(windows[name]) or (name in station_ids and gridded):
            continue
        cases = shared if options.common_cases else available[name]
        observed = references.windows(reference_name, valid, int(windows[name])).values
        if not gridded:
            stations = references.stations[reference_name]
            if name in station_ids:
                index = pd.Index(station_ids[name]).get_indexer(stations.station_id.astype(str))
                predicted = predicted[..., np.clip(index, 0, None)]
                known = (index >= 0) & np.isfinite(predicted).all(1)  # (case, station)
                observed = np.where(known, observed, np.nan)
            else:
                predicted = predicted[..., stations.row.values, stations.col.values]
        observed = np.where(cases.reshape(-1, *[1] * (observed.ndim - 1)), observed, np.nan)
        if not np.isfinite(observed).any():
            continue
        predicted = np.nan_to_num(predicted)  # only where the reference is already masked out
        results[name] = {
            "predicted": predicted,
            "observed": observed,
            "window": int(windows[name]),
            "gridded": gridded,
        }
    return results


def score_all(results, lead_hours, options, pool=None):
    """Evaluates every forecast of `score_lead`'s results, in parallel processes when a pool is given."""
    arguments = {
        name: (r["predicted"], r["observed"], r["gridded"], lead_hours, options) for name, r in results.items()
    }
    if pool is None:
        return {name: evaluate(*args) for name, args in arguments.items()}
    futures = {name: pool.submit(evaluate, *args) for name, args in arguments.items()}
    return {name: future.result() for name, future in futures.items()}


def evaluate(predicted, observed, gridded, lead_hours, options):
    """Scores of one forecast at one lead time against one reference, with bootstrap samples.

    Runs in a worker process. The resampled cases are the same at every lead time, for every forecast and reference, so
    differences between forecasts stay paired and the lead times of one day can be pooled (see `DailyScores`).

    Returns:
        `dict`: from `scoring.score`: `draws`, `sums`, `context`, `metrics`, `details` and `summary`.
    """
    context = metrics.Context(options.thresholds, options.sizes if gridded else (), gridded=gridded)
    return scoring.score(metrics.select(options.metrics), predicted, observed, context, options.samples, options.block)


def summarise(results, evaluated, reference_name, lead_hours, options):
    """Rows for `scores.csv` and details for `scores.json`, with differences to the baseline forecast.

    Args:
        results (`dict`): from `score_lead`, per forecast.
        evaluated (`dict`): from `evaluate`, per forecast.
        reference_name (`str`): the reference scored against.
        lead_hours (`int`): the lead time in hours.
        options (`ScoringOptions`): scoring settings.

    Returns:
        `tuple(list(dict), dict)`: rows, and details (estimates, intensity, reliability, rank histograms).
    """
    rows, details = [], {}
    for name, result in results.items():
        draws = evaluated[name]["draws"]
        key = {
            "forecast": name,
            "reference": reference_name,
            "lead_time_hours": lead_hours,
            "window_hours": result["window"],
        }
        details[f"{name}|{reference_name}|{lead_hours}"] = {
            "scores": {score: values[0] for score, values in draws.items()},
            "intensity": evaluated[name]["summary"],
            **evaluated[name]["details"],
        }
        rows += score_rows(key, draws, evaluated.get(options.baseline, {}).get("draws", {}), options.confidence)
        rows += [{**key, "score": score, "value": value} for score, value in evaluated[name]["summary"].items()]
    return rows, details


def score_rows(key, draws, baseline_draws, confidence):
    """Rows of `scores.csv` for one forecast: estimate and interval of every score, and of its difference to the
    baseline when the baseline has the score (the difference is taken sample by sample, so it is paired)."""
    rows = []
    for score, values in draws.items():
        low, high = interval(values[1:], confidence)
        row = {**key, "score": score, "value": values[0], "low": low, "high": high}
        if score in baseline_draws:
            difference = values - baseline_draws[score]
            row["difference_to_baseline"] = difference[0]
            row["difference_low"], row["difference_high"] = interval(difference[1:], confidence)
        rows.append(row)
    return rows


class DailyScores:
    """Scores per lead day, from the cases of all the lead times of the day pooled.

    A score of a day is computed from the components summed over its lead times (four 6-hour windows), and its
    interval from the same bootstrap samples of the initialisations, not by averaging the scores or intervals of the
    windows. For an RMSE, the squared errors are pooled before the square root; contingency scores such as SEDI use
    the pooled counts.
    """

    def __init__(self, options):
        self.options = options
        self.pooled = {}  # (reference, day) -> forecast -> {"sums", "context", "metrics"}

    def add(self, reference_name, lead_hours, evaluated):
        """Adds one lead time of every forecast, from `evaluate`, to its day: 1 to 24 h is day 1, and so on."""
        day = -(-lead_hours // 24)
        pooled = self.pooled.setdefault((reference_name, day), {})
        for name, result in evaluated.items():
            sums = add_sums(pooled.get(name, {}).get("sums"), result["sums"])
            pooled[name] = {"sums": sums, "context": result["context"], "metrics": result["metrics"]}

    def rows(self):
        """Rows like those of `scores.csv`, with a `lead_day` in place of the lead time and window."""
        rows = []
        for (reference_name, day), forecasts in sorted(self.pooled.items()):
            draws = {
                name: scoring.scores_from_resampled(
                    metrics.select(pooled["metrics"]), pooled["sums"], pooled["context"]
                )
                for name, pooled in forecasts.items()
            }
            for name, values in draws.items():
                key = {"forecast": name, "reference": reference_name, "lead_day": day}
                rows += score_rows(key, values, draws.get(self.options.baseline, {}), self.options.confidence)
        return rows
