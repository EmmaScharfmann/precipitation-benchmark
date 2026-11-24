"""Depths per step, accumulation windows and conservative regridding."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from precipitation_benchmark.processing.accumulation import accumulate, step_depths, window_sums
from precipitation_benchmark.processing.regridding import ConservativeRegridder, select_box, target_grid


def leads(*hours):
    return np.array(hours).astype("timedelta64[h]").astype("timedelta64[ns]")


def rates(hours, values):
    return xr.DataArray(np.array(values, dtype=float) / 3600.0, dims="lead_time", coords={"lead_time": leads(*hours)})


def test_rates_become_depths_over_unequal_steps():
    field = rates([0, 3, 6, 12], [np.nan, 1.0, 2.0, 0.5])  # mm per hour
    depths = step_depths(field, "rate")
    assert depths.values.tolist() == pytest.approx([3.0, 6.0, 3.0])
    assert depths.lead_time.values.tolist() == leads(3, 6, 12).tolist()


def test_cumulative_and_depth_fields_and_negative_artefacts():
    cumulative = xr.DataArray([0.0, 0.002, 0.005], dims="lead_time", coords={"lead_time": leads(0, 6, 12)})
    assert step_depths(cumulative, "cumulative_m").values.tolist() == pytest.approx([2.0, 3.0])
    depths = xr.DataArray([1.0, -0.01], dims="lead_time", coords={"lead_time": leads(6, 12)})
    assert step_depths(depths, "depth_mm").values.tolist() == [1.0, 0.0]


def test_windows_only_where_steps_allow_and_missing_steps_propagate():
    depths = step_depths(rates([0, 3, 6, 12, 18, 24], [np.nan, 1, 1, 1, 1, 1]), "rate")
    six = accumulate(depths, 6)
    assert six.lead_time.values.tolist() == leads(6, 12, 18, 24).tolist()
    assert six.values.tolist() == pytest.approx([6.0, 6.0, 6.0, 6.0])
    assert accumulate(depths, 24).values.tolist() == pytest.approx([24.0])
    with pytest.raises(ValueError):
        accumulate(depths.sel(lead_time=leads(12, 18, 24)), 3, start=leads(6)[0])
    gappy = depths.copy()
    gappy[2] = np.nan
    assert np.isnan(accumulate(gappy, 12).values).tolist() == [True, False]


def test_native_steps_keep_their_lengths():
    native = accumulate(step_depths(rates([0, 3, 6, 12], [np.nan, 1, 1, 1]), "rate"))
    assert native.window_hours.values.tolist() == [3, 3, 6]


def test_window_sums_need_every_hour():
    times = pd.date_range("2025-10-01T01:00", periods=6, freq="h")
    hourly = xr.DataArray([1.0, 2, 3, np.nan, 5, 6], dims="time", coords={"time": times})
    sums = window_sums(hourly, times[[2, 5]], 3)
    assert sums.values[0] == 6.0 and np.isnan(sums.values[1])


def test_regridding_averages_and_drops_poorly_covered_cells():
    source_lat, source_lon = np.arange(44.025, 45.0, 0.05), np.arange(2.025, 3.0, 0.05)
    target_lat, target_lon = target_grid({"south": 44.1, "north": 44.9, "west": 2.1, "east": 2.9}, 0.25)
    regridder = ConservativeRegridder(source_lat[::-1], source_lon, target_lat, target_lon)
    values = np.ones((len(source_lat), len(source_lon)))
    values[: len(source_lat) // 2] = 3.0  # southern half, since rows are flipped below
    out = regridder(values[::-1])
    assert out.shape == (len(target_lat), len(target_lon))
    assert out[0].tolist() == pytest.approx([3.0] * len(target_lon))
    values[:, :8] = np.nan
    assert np.isnan(regridder(values[::-1])[:, 0]).all()


def test_select_box_handles_0_360_longitudes():
    field = xr.DataArray(
        np.arange(8.0).reshape(2, 4),
        dims=("lat", "lon"),
        coords={"lat": [45.0, 44.0], "lon": [0.0, 90.0, 180.0, 355.0]},
    )
    box = select_box(field, {"south": 43, "north": 46, "west": -10, "east": 5})
    assert box.longitude.values.tolist() == [-5.0, 0.0] and box.latitude.values.tolist() == [44.0, 45.0]
