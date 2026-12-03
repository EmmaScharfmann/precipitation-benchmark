---
license: cc-by-4.0
pretty_name: Rain forecasts and rain datasets for precipitation-benchmark
tags:
  - weather
  - precipitation
  - forecasting
  - evaluation
---

# Rain forecasts and rain datasets for precipitation-benchmark

Processed data behind the blog post [How to evaluate a rain forecast properly when no one really knows how much it
rains?](https://huggingface.co/blog/EmmaScharfmann/about-precipitations), made with
[precipitation-benchmark](https://github.com/EmmaScharfmann/precipitation-benchmark).

It holds four ensemble rain forecasts and four rain datasets, already cropped, put on the same grid and summed into
the same windows, so forecasts can be scored without downloading anything from the original sources.

## Contents

| | Details |
|---|---|
| Regions | France (41.5–51.5° N, 5.5° W–10° E) and the contiguous United States (25–49.5° N, 125–67° W) |
| Period | Forecasts initialised from 2 July 2025 to 30 June 2026, once a day at 00 UTC |
| Grid | 0.25° (about 28 km) |
| Forecasts | IFS ENS, GEFS, AIFS ENS, WeatherNext 2: first 10 members, rain in mm per 6-hour window, lead times 6 h to 10 days |
| Rain datasets | PARDIG and IMERG (both regions), MRMS (US), Météo-France hourly rain gauges (France) |

## Layout

```
forecasts/<grid>/<model>/6h_10members/<YYYYMMDDTHH>.nc   one file per initialisation
references/<grid>/<dataset>/<YYYYMMDD>.nc                 hourly rain of one day, in mm
gauges/<department>_<period>.csv.gz                       hourly gauge rain, one file per department and period
```

`<grid>` is `41.5N-51.5N_5.5W-10E_0.25` for France and `25N-49.5N_125W-67W_0.25` for the US.

- **Forecast files** have dimensions `(lead_time, member, latitude, longitude)` and a `window_hours` coordinate. Each
  value is the rain fallen in the 6 hours ending at the lead time.
- **Reference files** have dimensions `(time, latitude, longitude)`. Each value is the rain fallen in the hour ending
  at `time`, in mm; missing data is NaN.
- **Gauge files** have one row per station and hour: `station_id`, `name`, `lat`, `lon`, `elevation_m`, `time` (end
  of the hour, UTC) and `rain_mm`.

## Use with precipitation-benchmark

```bash
hf download EmmaScharfmann/<dataset-name> --repo-type dataset --local-dir data
uv run python scripts/evaluate.py --config configs/france.yaml --cache_dir data
```

The package reads these files instead of downloading the original data.

## Sources, licenses and changes

| Data | Source | License |
|---|---|---|
| IFS ENS, AIFS ENS | ECMWF open data, via [dynamical.org](https://dynamical.org) | CC BY 4.0, © ECMWF |
| GEFS | NOAA, via [dynamical.org](https://dynamical.org) | US government data, public domain |
| WeatherNext 2 | Google DeepMind, via [dynamical.org](https://dynamical.org) | CC BY 4.0 (historical data), © Google LLC |
| PARDIG | [Google DeepMind](https://developers.google.com/weathernext/guides/pardig) | CC BY 4.0, © Google LLC |
| IMERG (Late Run, V07) | [NASA GPM](https://gpm.nasa.gov/data/imerg), via [dynamical.org](https://dynamical.org) | NASA open data |
| MRMS | NOAA, via [dynamical.org](https://dynamical.org) | US government data, public domain |
| Rain gauges | [Météo-France](https://meteo.data.gouv.fr), hourly observations | Licence Ouverte / Etalab 2.0 |

Changes from the original data: cropped to the two regions; put on a common 0.25° grid with conservative
regridding (PARDIG, IMERG, MRMS); converted from rates or accumulations to rain depths in mm; summed into 6-hour
windows (forecasts) or hourly totals (rain datasets); forecasts reduced to their first 10 members and to lead times
up to 10 days. Gauges are kept as hourly station values, filtered to the period.

## Citation

If you use this data, please credit the original providers above and the blog post.
