# Notes

## Sources (checked November 2026)

- dynamical.org stores precipitation of ECMWF and NOAA models as `precipitation_surface`, the average rate since the
  previous step in kg m-2 s-1. Steps differ: AIFS 6 h; IFS ENS and GEFS 3 h then 6 h; GFS 1 h then 3 h.
- IFS ENS precipitation is missing before 2024-11-13 in the 0.25° dataset; `valid_from` skips those initialisations.
- WeatherNext 2 stores `total_precipitation_surface` as the depth over each 6-hour step (kg m-2), starting at lead
  6 h, with small negative artefacts that are set to zero.
- WeatherNext 3 publishes the mean and quantiles (p10 to p90), not members, so it is scored as the mean only.
- PARDIG's public archive (`gs://pardig_1/NRT/zarr/2016_to_2025/`) holds 15-minute rates in m/h from 2016-01-01
  07:45 to 2025-12-31. From 2026, PARDIG is published as one Zarr store per 15-minute step
  (`gs://pardig_1/NRT/zarr/2026_to_present/<YYYYMMDDTHHMMSS>/predictions.zarr`, global, 0.1°, latitudes ascending);
  the reader falls back on them when the archive has no data for a day.
- MRMS on dynamical.org: hourly rates from 2014-11, pass 1, pass 2 and radar-only variants.
- IMERG (Late Run, V07) is half-hourly and labelled by the start of each half hour: its archive starts at 1998-01-01
  00:00, and on 2025-10-21 over France its hourly fields correlate with PARDIG at 0.79 with a 30-minute offset, 0.73
  without, 0.56 with -30 minutes.

## Decisions

- Common grid 0.25°: the native grid of every global model, so only the references are regridded.
- Gauges are compared with the cell containing them: a point sees sharper rain than a 25 km cell, which affects every
  forecast alike.
- Ensembles default to their first 10 members, to keep downloads reasonable; `--members all` uses every member.

## First run

`configs/smoke.yaml` (AIFS and GFS, 1-2 October 2025, leads 24 and 48 h, against PARDIG) runs in about two minutes
from an empty cache.
