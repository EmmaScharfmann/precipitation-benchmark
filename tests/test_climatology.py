"""Climatology at rain gauges: one per station, built from past records, scored against the gauges only."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from precipitation_benchmark.data import climatology, observations
from precipitation_benchmark.evaluation import benchmark


BOX = {"south": 45.0, "north": 47.0, "west": 1.0, "east": 3.0}
STATIONS = {"A": (45.5, 1.5), "B": (46.0, 2.0), "C": (46.5, 2.5)}  # C only exists in the evaluated period


def hourly_rain(station, times):
    """Rain at a station: the year's last digit in mm per hour, plus 1 for station B, so values say where they come
    from."""
    return (times.year % 10).values + (1.0 if station == "B" else 0.0)


def gauge_table(times, stations):
    times = pd.DatetimeIndex(times)
    frames = []
    for station in stations:
        lat, lon = STATIONS[station]
        frames.append(
            pd.DataFrame(
                {
                    "station_id": station,
                    "name": station,
                    "lat": lat,
                    "lon": lon,
                    "elevation_m": 100.0,
                    "time": times,
                    "rain_mm": hourly_rain(station, times).astype("float32"),
                }
            )
        )
    table = pd.concat(frames, ignore_index=True)
    gap = (table.station_id == "B") & (table.time.dt.year == 2021) & (table.time.dt.month == 3)
    return table[~gap]  # station B misses March 2021


def fake_ensemble(init_times, lead_times, latitudes, longitudes, members=4):
    """A forecast already in mm per 12-hour window, with random rain."""
    shape = (len(init_times), len(lead_times), members, len(latitudes), len(longitudes))
    hours = np.asarray(lead_times) / np.timedelta64(1, "h")
    return xr.DataArray(
        np.random.default_rng(0).gamma(0.5, 4, shape),
        dims=("init_time", "lead_time", "member", "latitude", "longitude"),
        coords={
            "init_time": init_times,
            "lead_time": lead_times,
            "member": np.arange(members),
            "latitude": latitudes,
            "longitude": longitudes,
            "window_hours": ("lead_time", np.where(hours % 12 == 0, 12.0, np.nan)),
        },
    )


@pytest.fixture
def past_gauges(tmp_path, monkeypatch):
    catalogue = pd.DataFrame(
        {"department": ["15", "63"], "first": [2010, 2010], "last": [2023, 2023], "url": ["a/15", "b/63"]}
    )
    monkeypatch.setattr(observations, "gauge_catalogue", lambda cache: catalogue)
    read = []

    def download(url, path, headers=None, attempts=6):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(url)
        return path

    def read_file(source, times):
        department = source.read_text().split("/")[-1]
        read.append(department)
        return gauge_table(times, ["A"] if department == "15" else ["B"])

    monkeypatch.setattr(observations, "_download", download)
    monkeypatch.setattr(observations, "read_gauge_file", read_file)
    return read


def test_station_windows_sum_hours_and_miss_incomplete_windows():
    times = pd.date_range("2020-01-01 01:00", "2021-01-01 00:00", freq="h")
    table = gauge_table(times, ["A"])
    table = table[table.time != pd.Timestamp("2020-01-01 03:00")]
    windows = climatology.station_windows(table, (2020, 2020), 6)
    assert windows.sizes["valid_time"] == 366 * 4 and windows.station_id.values.tolist() == ["A"]
    assert np.isnan(windows.sel(valid_time="2020-01-01 06:00").item())  # an hour is missing
    assert windows.sel(valid_time="2020-01-01 12:00").item() == pytest.approx(6 * 0.0)
    assert windows.sel(valid_time="2020-07-01 18:00").item() == pytest.approx(0.0)


def test_gauge_climatology_is_per_station_and_cached_by_department(tmp_path, past_gauges):
    source = {"reference": "gauges", "years": [2020, 2022], "days_around": 1}
    leads = benchmark.lead_times(6, 12, 6)
    field = climatology.load_climatology(
        "climatology_gauges",
        source,
        {"type": "meteo_france_gauges"},
        pd.date_range("2025-03-01", periods=2),
        leads,
        BOX,
        None,
        None,
        6,
        tmp_path,
    )
    assert field.dims == ("init_time", "lead_time", "member", "station") and field.sizes["member"] == 9
    members = field.sel(init_time="2025-03-02", lead_time=np.timedelta64(12, "h")).values  # window ending 12 UTC
    a, b = list(field.station_id.values).index("A"), list(field.station_id.values).index("B")
    assert sorted(set(members[:, a].tolist())) == [0.0, 6.0, 12.0]  # 6 hours x 2020, 2021, 2022
    assert np.allclose(members[3:6, b], members[[0, 1, 2, 6, 7, 8], b].mean())  # March 2021 missing at B
    assert sorted(past_gauges) == ["15", "63"]
    climatology.load_climatology(
        "climatology_gauges",
        source,
        {"type": "meteo_france_gauges"},
        pd.date_range("2025-03-01", periods=2),
        leads,
        BOX,
        None,
        None,
        6,
        tmp_path,
    )
    assert sorted(past_gauges) == ["15", "63"]  # departments read once, then from the cache


def test_benchmark_scores_the_gauge_climatology_against_gauges_only(tmp_path, monkeypatch, past_gauges):
    monkeypatch.setattr(
        benchmark,
        "load_forecasts",
        lambda name, source, inits, leads, box, lat, lon, *rest: fake_ensemble(inits, leads, lat, lon),
    )
    monkeypatch.setattr(
        observations, "load_gauges", lambda times, cache, bbox=None: gauge_table(times, ["A", "B", "C"])
    )

    def fake_reference(name, reference, hours, box, latitudes, longitudes, cache, workers=1):
        values = np.random.default_rng(1).gamma(0.5, 1, (len(hours), len(latitudes), len(longitudes)))
        return xr.DataArray(values, dims=("time", "latitude", "longitude"), coords={"time": hours})

    monkeypatch.setattr(benchmark, "load_reference", fake_reference)
    settings = {
        "regions": {"box": BOX},
        "region": "box",
        "grid_degrees": 0.25,
        "period": {"start": "2025-10-01", "end": "2025-10-03"},
        "lead_times_hours": {"first": 12, "last": 24, "step": 12},
        "accumulation_hours": 12,
        "references": ["gauges", "maps"],
        "members": "all",
        "fss_sizes_cells": [],
        "bootstrap_samples": 10,
        "workers": 1,
        "baseline_forecast": "ensemble",
        "cache_dir": str(tmp_path / "cache"),
        "output_dir": str(tmp_path / "out"),
    }
    sources = {
        "forecasts": {
            "ensemble": {"catalog": "fake-ens"},
            "climatology_gauges": {
                "type": "climatology",
                "reference": "gauges",
                "years": [2020, 2022],
                "days_around": 1,
            },
        },
        "references": {"gauges": {"type": "meteo_france_gauges", "min_fraction": 0.5}, "maps": {"type": "pardig"}},
    }
    table = benchmark.run({**settings, "forecasts": ["ensemble", "climatology_gauges"]}, sources)
    rmse = table[table.score == "rmse_mm"]
    assert set(rmse[rmse.forecast == "climatology_gauges"].reference) == {"gauges"}  # not scored against maps
    assert rmse[rmse.forecast == "climatology_gauges"].difference_to_baseline.notna().all()
    alone = benchmark.run({**settings, "forecasts": ["ensemble"], "output_dir": str(tmp_path / "alone")}, sources)
    ensemble = rmse[rmse.forecast == "ensemble"].set_index(["reference", "lead_time_hours"]).value.sort_index()
    ensemble_alone = alone[alone.score == "rmse_mm"].set_index(["reference", "lead_time_hours"]).value.sort_index()
    assert np.allclose(ensemble, ensemble_alone)  # station C, without history, drops no case of the other models
    assert len(rmse[rmse.forecast == "climatology_gauges"]) == 2  # two lead times
