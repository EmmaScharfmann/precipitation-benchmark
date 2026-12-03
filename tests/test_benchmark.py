"""The whole benchmark on synthetic forecasts and a synthetic reference."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from precipitation_benchmark.data import forecasts
from precipitation_benchmark.evaluation import benchmark


def fake_forecast(members):
    inits = pd.date_range("2025-10-01", periods=3, freq="D")
    leads = np.arange(0, 49, 6).astype("timedelta64[h]").astype("timedelta64[ns]")
    latitude, longitude = np.arange(51.0, 43.75, -0.25), np.arange(-1.0, 6.25, 0.25)
    rng = np.random.default_rng(0)
    shape = (len(inits), len(leads), members, len(latitude), len(longitude))
    rate = rng.gamma(0.5, 1, shape) / 3600 * (rng.random(shape) > 0.5)
    rate[:, 0] = np.nan
    return xr.Dataset(
        {"precipitation_surface": (("init_time", "lead_time", "ensemble_member", "latitude", "longitude"), rate)},
        coords={
            "init_time": inits,
            "lead_time": leads,
            "ensemble_member": np.arange(members),
            "latitude": latitude,
            "longitude": longitude,
        },
    )


def test_benchmark_scores_every_forecast_and_lead_time(tmp_path, monkeypatch):
    datasets = {"fake-ens": fake_forecast(4), "fake-single": fake_forecast(1).isel(ensemble_member=0)}
    monkeypatch.setattr(forecasts, "open_catalog_dataset", lambda name: datasets[name])

    def fake_reference(name, reference, hours, box, latitudes, longitudes, cache, workers=1):
        rng = np.random.default_rng(1)
        values = rng.gamma(0.5, 1, (len(hours), len(latitudes), len(longitudes))) * (
            rng.random((len(hours), 1, 1)) > 0.3
        )
        return xr.DataArray(
            values,
            dims=("time", "latitude", "longitude"),
            coords={"time": hours, "latitude": latitudes, "longitude": longitudes},
        )

    monkeypatch.setattr(benchmark, "load_reference", fake_reference)
    settings = {
        "regions": {"box": {"south": 45.0, "north": 50.0, "west": 0.0, "east": 5.0}},
        "region": "box",
        "grid_degrees": 0.25,
        "period": {"start": "2025-10-01", "end": "2025-10-03"},
        "lead_times_hours": {"first": 12, "last": 48, "step": 12},
        "accumulation_hours": 12,
        "forecasts": ["ensemble", "single", "climatology"],
        "references": ["reference"],
        "members": "all",
        "fss_sizes_cells": [1, 3],
        "bootstrap_samples": 20,
        "workers": 4,
        "cache_dir": str(tmp_path / "cache"),
        "output_dir": str(tmp_path / "out"),
    }
    sources = {
        "forecasts": {
            "ensemble": {
                "catalog": "fake-ens",
                "variable": "precipitation_surface",
                "kind": "rate",
                "member_dim": "ensemble_member",
            },
            "single": {"catalog": "fake-single", "variable": "precipitation_surface", "kind": "rate"},
            "climatology": {"type": "climatology", "reference": "reference", "years": [2023, 2024], "days_around": 1},
        },
        "references": {"reference": {"type": "pardig"}},
    }
    from precipitation_benchmark.data import climatology

    monkeypatch.setattr(climatology, "load_reference", fake_reference)
    table = benchmark.run(settings, sources)
    crps = table[table.score == "ensemble_crps_mm"]
    assert set(crps.forecast) == {"ensemble", "single", "climatology"}
    rmse = table[(table.score == "rmse_mm") & (table.forecast == "climatology")]
    assert rmse.value.notna().all() and rmse.difference_to_baseline.notna().all()
    assert sorted(crps.lead_time_hours.unique()) == [12, 24, 36, 48]
    assert (tmp_path / "out" / "scores.csv").exists()
    daily = pd.read_csv(tmp_path / "out" / "scores_daily.csv")  # lead times 12 and 24 h are day 1, 36 and 48 h day 2
    assert sorted(daily.lead_day.unique()) == [1, 2]
    rmse = (
        table[(table.score == "rmse_mm") & (table.forecast == "ensemble")]
        .set_index("lead_time_hours")
        .value.astype(float)
    )
    day_one = daily[(daily.score == "rmse_mm") & (daily.forecast == "ensemble") & (daily.lead_day == 1)].iloc[0]
    assert day_one.value == pytest.approx(np.sqrt((rmse[12] ** 2 + rmse[24] ** 2) / 2))  # pooled, not averaged
    assert day_one.low < day_one.value < day_one.high
    assert daily[(daily.forecast == "ensemble")].difference_to_baseline.fillna(0).eq(0).all()  # the baseline
    cached = sorted((tmp_path / "cache" / "forecasts").glob("*/ensemble/12h_allmembers/*.nc"))
    assert len(cached) == 3
    again = benchmark.run({**settings, "workers": 1}, sources)  # from the cache, scored in a single process
    assert np.allclose(again.value.astype(float).fillna(-1), table.value.astype(float).fillna(-1))
    assert table.difference_to_baseline[table.forecast == "ensemble"].fillna(0).eq(0).all()  # the baseline

    import matplotlib

    matplotlib.use("Agg")
    from precipitation_benchmark.visualization import plots

    plots.scorecard_figure(table, ["single"], ["reference"], "ensemble", lead_days=(1, 2))
    plots.performance_diagram(table, ["reference"], lead_time_hours=24)
    plots.rain_characteristics_figure(table, ["reference"], lead_days=(1, 2))
    plots.lead_time_figure(table, "reference", single_forecasts=["single"])


def test_initialisations_with_different_lead_times_share_one_window_per_lead(tmp_path, monkeypatch):
    dataset = fake_forecast(2)
    dataset["precipitation_surface"][1, 5:] = np.nan  # second forecast cut short after 24 h
    short = dataset.isel(init_time=[1], lead_time=slice(0, 5))
    full = dataset.isel(init_time=[0, 2])
    monkeypatch.setattr(
        forecasts,
        "open_catalog_dataset",
        lambda name: xr.concat([full, short], "init_time", join="outer").sortby("init_time"),
    )
    source = {"catalog": "fake", "variable": "precipitation_surface", "kind": "rate", "member_dim": "ensemble_member"}
    leads = benchmark.lead_times(12, 48, 12)
    box = {"south": 45.0, "north": 50.0, "west": 0.0, "east": 5.0}
    latitudes, longitudes = benchmark.target_grid(box, 0.25)
    field = forecasts.load_forecasts(
        "fake",
        source,
        pd.date_range("2025-10-01", periods=3, freq="D"),
        leads,
        box,
        latitudes,
        longitudes,
        12,
        tmp_path,
    )
    assert field.window_hours.dims == ("lead_time",) and field.window_hours.values.tolist() == [12, 12, 12, 12]
    assert np.isnan(field.sel(init_time="2025-10-02", lead_time=leads[-1])).all()
    assert np.isfinite(field.sel(init_time="2025-10-01")).all()


def test_cache_folders_differ_by_region_and_members(tmp_path, monkeypatch):
    monkeypatch.setattr(forecasts, "open_catalog_dataset", lambda name: fake_forecast(4))
    source = {"catalog": "fake", "variable": "precipitation_surface", "kind": "rate", "member_dim": "ensemble_member"}
    leads = benchmark.lead_times(12, 24, 12)
    inits = pd.date_range("2025-10-01", periods=1)
    for box, members in [
        ({"south": 45.0, "north": 50.0, "west": 0.0, "east": 5.0}, 2),
        ({"south": 46.0, "north": 48.0, "west": 1.0, "east": 3.0}, 2),
        ({"south": 45.0, "north": 50.0, "west": 0.0, "east": 5.0}, None),
    ]:
        latitudes, longitudes = benchmark.target_grid(box, 0.25)
        field = forecasts.load_forecasts(
            "fake", source, inits, leads, box, latitudes, longitudes, 12, tmp_path, members
        )
        assert field.sizes["latitude"] == len(latitudes) and field.sizes["member"] == (members or 4)
    assert len(list((tmp_path / "forecasts").glob("*/fake/*/*.nc"))) == 3


def test_reference_hours_after_the_archive_are_missing_not_an_error(tmp_path, monkeypatch):
    from precipitation_benchmark.data import references

    times = pd.date_range("2025-12-31T00:15", "2025-12-31T23:45", freq="15min")
    latitude, longitude = np.arange(44.0, 47.01, 0.1), np.arange(1.0, 4.01, 0.1)
    rate = np.full((len(times), len(latitude), len(longitude)), 0.001)
    archive = xr.Dataset(
        {"precipitation": (("time", "latitude", "longitude"), rate)},
        coords={"time": times, "latitude": latitude, "longitude": longitude},
    )
    monkeypatch.setattr(references, "open_store", lambda url: archive)
    reference = {
        "type": "pardig",
        "url": "",
        "variable": "precipitation",
        "samples_per_hour": 4,
        "to_mm_per_hour": 1000.0,
    }
    box = {"south": 45.0, "north": 46.0, "west": 2.0, "east": 3.0}
    latitudes, longitudes = benchmark.target_grid(box, 0.25)
    hours = pd.date_range("2025-12-31T22:00", "2026-01-01T02:00", freq="h")
    hourly = references.load_reference("pardig", reference, hours, box, latitudes, longitudes, tmp_path)
    assert np.allclose(hourly.sel(time="2025-12-31T23:00"), 1.0)
    assert np.isnan(hourly.sel(time=slice("2026-01-01T01:00", None))).all()


def test_catalog_analyses_read_in_storage_blocks_match_hour_by_hour(tmp_path, monkeypatch):
    from precipitation_benchmark.data import references
    from precipitation_benchmark.processing.regridding import regrid

    times = pd.date_range("2025-10-01T00:00", periods=60, freq="30min")  # labelled by the start of each half hour
    latitude, longitude = np.arange(44.005, 45.0, 0.01)[::-1], np.arange(2.005, 3.0, 0.01)
    rng = np.random.default_rng(2)
    rate = rng.gamma(0.5, 1e-4, (len(times), len(latitude), len(longitude)))
    rate[:, -40:, :40] = np.nan  # an unobserved south-west corner (latitudes are descending)
    field = xr.DataArray(
        rate,
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": latitude, "longitude": longitude},
    )
    field.encoding["chunks"] = (7, 50, 50)  # blocks of 7 half hours, not aligned with hours
    monkeypatch.setattr(references, "open_catalog_dataset", lambda name: xr.Dataset({"rate": field}))
    reference = {
        "type": "catalog",
        "catalog": "fake",
        "variable": "rate",
        "samples_per_hour": 2,
        "label_offset_minutes": 30,
        "to_mm_per_hour": 3600.0,
    }
    box = {"south": 44.1, "north": 44.9, "west": 2.1, "east": 2.9}
    latitudes, longitudes = benchmark.target_grid(box, 0.25)
    hours = pd.date_range("2025-10-01T01:00", periods=20, freq="h")
    blocks = references.read_catalog_hours(reference, hours, box, latitudes, longitudes, tile=30)
    for i, hour in enumerate(hours):
        stamps = [hour - pd.Timedelta(minutes=60), hour - pd.Timedelta(minutes=30)]
        direct = regrid(field.sel(time=stamps).mean("time", skipna=False) * 3600.0, latitudes, longitudes)
        assert np.allclose(blocks[i], direct, equal_nan=True, atol=1e-5)
    assert np.isnan(blocks[:, 0, 0]).all() and np.isfinite(blocks[:, -1, -1]).all()
    late = references.read_catalog_hours(reference, pd.DatetimeIndex(["2025-10-02T12:00"]), box, latitudes, longitudes)
    assert np.isnan(late).all()  # after the end of the data


def test_reference_falls_back_on_per_step_stores_after_its_archive(monkeypatch):
    from precipitation_benchmark.data import references

    latitude, longitude = np.arange(44.0, 47.01, 0.1), np.arange(1.0, 4.01, 0.1)
    archive = xr.Dataset(
        {"precipitation": (("time", "latitude", "longitude"), np.zeros((1, len(latitude), len(longitude))))},
        coords={"time": [pd.Timestamp("2025-12-31T23:45")], "latitude": latitude, "longitude": longitude},
    )
    steps = {}
    for stamp in pd.date_range("2026-01-01T00:15", "2026-01-02T00:00", freq="15min"):
        if stamp != pd.Timestamp("2026-01-01T05:30"):  # one step never published
            field = np.full((len(latitude), len(longitude)), 0.002)
            steps[f"step/{stamp:%Y%m%dT%H%M%S}"] = xr.Dataset(
                {"precipitation": (("latitude", "longitude"), field)},
                coords={"time": stamp, "latitude": latitude, "longitude": longitude},
            )

    def open_store(url):
        if url == "archive":
            return archive
        if url not in steps:
            raise FileNotFoundError(url)
        return steps[url]

    monkeypatch.setattr(references, "open_store", open_store)
    reference = {
        "type": "pardig",
        "url": "archive",
        "steps_url": "step/{time:%Y%m%dT%H%M%S}",
        "variable": "precipitation",
        "samples_per_hour": 4,
        "to_mm_per_hour": 1000.0,
    }
    box = {"south": 45.0, "north": 46.0, "west": 2.0, "east": 3.0}
    latitudes, longitudes = benchmark.target_grid(box, 0.25)
    day = references.read_reference_day(reference, pd.Timestamp("2026-01-01"), box, latitudes, longitudes)
    assert np.allclose(day.sel(time="2026-01-01T05:00"), 2.0)
    assert np.isnan(day.sel(time="2026-01-01T06:00")).all()  # the hour with the missing step
    assert np.isfinite(day.sel(time="2026-01-01T07:00")).all()


def test_a_source_can_limit_its_parallel_downloads(tmp_path, monkeypatch):
    import threading

    active, peak, lock = [0], [0], threading.Lock()
    original = forecasts.read_forecast

    def counting(*args, **kwargs):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            return original(*args, **kwargs)
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(forecasts, "read_forecast", counting)
    monkeypatch.setattr(forecasts, "open_catalog_dataset", lambda name: fake_forecast(2))
    source = {
        "catalog": "fake",
        "variable": "precipitation_surface",
        "kind": "rate",
        "member_dim": "ensemble_member",
        "download_workers": 1,
    }
    box = {"south": 45.0, "north": 50.0, "west": 0.0, "east": 5.0}
    latitudes, longitudes = benchmark.target_grid(box, 0.25)
    forecasts.load_forecasts(
        "fake",
        source,
        pd.date_range("2025-10-01", periods=3),
        benchmark.lead_times(12, 24, 12),
        box,
        latitudes,
        longitudes,
        12,
        tmp_path,
        workers=8,
    )
    assert peak[0] == 1


def test_climatology_members_are_the_same_dates_in_past_years(tmp_path, monkeypatch):
    from precipitation_benchmark.data import climatology

    latitudes, longitudes = np.array([45.0, 45.25]), np.array([2.0, 2.25])

    def fake_reference(name, reference, hours, box, lat, lon, cache, workers=1):
        hours = pd.DatetimeIndex(hours)
        # One mm per hour times the year's last digit, so every window says which year it comes from.
        values = np.broadcast_to((hours.year % 10).values[:, None, None], (len(hours), 2, 2)).astype(float)
        if hours[0].year == 2021 and hours[0].month == 3:
            values = np.where(np.arange(2)[None, :, None] == 0, np.nan, values)  # one row unobserved in March 2021
        return xr.DataArray(values, dims=("time", "latitude", "longitude"), coords={"time": hours})

    monkeypatch.setattr(climatology, "load_reference", fake_reference)
    source = {"reference": "pardig", "years": [2020, 2022], "days_around": 1}
    field = climatology.load_climatology(
        "climatology",
        source,
        {"type": "pardig"},
        pd.date_range("2025-03-01", periods=2),
        benchmark.lead_times(6, 24, 6),
        {},
        latitudes,
        longitudes,
        6,
        tmp_path,
    )
    assert field.sizes["member"] == 9 and field.window_hours.values.tolist() == [6.0] * 4  # 3 years x 3 days
    members = field.sel(init_time="2025-03-02", lead_time=np.timedelta64(12, "h")).values  # window ending 12 UTC
    assert sorted(set(members[:, 1, 1].tolist())) == [0.0, 6.0, 12.0]  # 6 hours x 2020, 2021, 2022
    assert np.allclose(members[3:6, 0, 0], members[[0, 1, 2, 6, 7, 8], 0, 0].mean())  # 2021 missing: mean of others
    assert (tmp_path / "climatology").exists()  # built once, then read from the cache
    with pytest.raises(ValueError, match="must end before"):
        climatology.load_climatology(
            "climatology",
            {**source, "years": [2020, 2025]},
            {"type": "pardig"},
            pd.date_range("2025-03-01", periods=2),
            benchmark.lead_times(6, 24, 6),
            {},
            latitudes,
            longitudes,
            6,
            tmp_path,
        )
