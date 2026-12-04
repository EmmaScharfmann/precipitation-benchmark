# Precipitation benchmark

Scores precipitation forecasts against PARDIG, radar and rain gauges, for every lead time, with the metrics that
matter for rain: amounts, occurrence, structure across scales, heavy rain and probabilities.

## What it compares

**Forecasts** (`configs/sources.yaml`), read from the [dynamical.org](https://dynamical.org/catalog) catalog:

| Name | Model | Members | Initialisations |
|---|---|---|---|
| `aifs_single` | ECMWF AIFS | 1 | 2024-04 onwards |
| `aifs_ens` | ECMWF AIFS ENS | 51 | 2025-07 onwards |
| `ifs_ens` | ECMWF IFS ENS, 0.25° | 51 | precipitation from 2024-11-13 |
| `gfs` | NOAA GFS | 1 | 2021-05 onwards |
| `gefs` | NOAA GEFS | 31 | 2020-10 onwards |
| `weathernext2` | Google DeepMind WeatherNext 2 | 64 | 2025-01 onwards (`weathernext2_historical`: 2022 to 2024) |
| `weathernext3_mean` | Google DeepMind WeatherNext 3, 0.1° | mean only | 2026 onwards |

**References**:

| Name | What | Where | When |
|---|---|---|---|
| `pardig` | Google DeepMind's satellite-based precipitation estimate | global | public archive 2016 to 2025 |
| `mrms` | NOAA radar mosaic adjusted with gauges (pass 2) | United States | 2014-11 onwards |
| `imerg` | NASA satellite estimate | global | 1998 onwards |
| `meteo_france_gauges` | about 1,600 hourly rain gauges | mainland France | any period |
| `euradclim` | gauge-adjusted European radar (needs `KNMI_API_KEY`) | Europe | 2013 to 2023 |

## Quick start

```bash
uv sync
uv run python scripts/evaluate.py --config configs/smoke.yaml     # 2 days, 2 lead times, a few minutes
uv run python scripts/evaluate.py --config configs/france.yaml    # July to December 2025
uv run python scripts/evaluate.py --config configs/conus.yaml     # the same over the United States, against MRMS
```

Settings come from the YAML file and can be overridden on the command line:

```bash
uv run python scripts/evaluate.py --config configs/france.yaml --start 2025-10-01 --end 2025-10-31 \
    --accumulation_hours 24 --forecasts aifs_ens ifs_ens --members all
```

## How it works

- **Depths per step.** Each model stores precipitation differently (average rate since the previous step, depth per
  step, accumulation since the start). `processing/accumulation.py` turns them all into millimetres per step, labelled
  by the end of the step.
- **Accumulation windows.** `accumulation_hours` sums the steps into windows of any length ending at multiples of
  that length (6, 12, 24 hours...). A window is kept only when it falls on the model's step boundaries, and a missing
  step makes its window missing. `native` scores each model on its own steps, with the references summed over the
  same steps.
- **Grid.** Everything is compared on a 0.25° grid (`grid_degrees`). Global models are read on their native 0.25°
  cells; finer data (PARDIG at 0.1°, MRMS at 0.01°, WeatherNext 3) is conservatively averaged onto them. Gauges are
  compared with the cell that contains them.
- **Cases.** With `common_cases: true`, every forecast is scored on the initialisations they all have.
- **Metrics** (`evaluation/metrics/`, one file each): every forecast is scored with all of them by default, or with
  those listed in `metrics:`. See the table below.
- **Caching.** Forecasts are cached per initialisation and references per day in `cache_dir`, so a rerun or another
  forecast reads them once.

## Outputs

In `output_dir`: `scores.csv` (one row per forecast, reference, lead time and score), `scores.json` (everything,
including FSS curves and reliability tables), and one lead-time figure per reference.

`scores_daily.csv` has the same columns with a `lead_day` in place of the lead time: the scores of the cases of all the
lead times of a day pooled (an RMSE pools the squared errors), with intervals from the same bootstrap samples. Samples
are shared by all lead times, forecasts and references, so differences stay paired. Forecasts started on nearby days
are correlated; `bootstrap_block` (in initialisations, 1 by default) resamples that many consecutive ones together,
which widens the intervals to what the data support.

## Metrics

| Question | Metrics |
|---|---|
| How much rain? | `bias`, `mae`, `rmse` (of the ensemble mean), `crps` (whole ensemble) |
| Will it rain? | `brier` (probability above each threshold), `roc_area`, `reliability` |
| Where does it rain? | `csi`, `ets`, `sedi`, `detection`, `fss` (maps only) |
| Heavy rain? | the same at high thresholds (`thresholds_mm`), `frequency_bias`, `intensity` (quantiles) |
| Is the ensemble's spread right? | `spread_skill`, `rank_histogram` |

`uv run python scripts/list_metrics.py` lists them with what each answers; the scores each one writes are in
[`evaluation/metrics/__init__.py`](src/precipitation_benchmark/evaluation/metrics/__init__.py). To add a metric, see
[`evaluation/metrics/README.md`](src/precipitation_benchmark/evaluation/metrics/README.md): one file with a small
class, then one line in the registry.

## Climatology

`climatology_pardig` and `climatology_imerg` (in `configs/sources.yaml`) are the forecasts you make without a weather
model: for each window, the same date and time of day in 2016-2024 of PARDIG or IMERG, with the 3 days on each side,
as a 63-member ensemble. Add them to `forecasts` to score them like any model, e.g. as the reference line of an RMSE
figure. The past years are read once (an hour or so per dataset over France) and cached in
`cache_dir/climatology/`.

`climatology_gauges` does the same for each Météo-France station, from its own record, since a point rains
differently from a 28 km cell. It is scored against the gauges only, station by station: a station without history,
or with a gap at that date, is left out of the climatology's scores, not of the other forecasts'.

## Adding a forecast

Add an entry to `configs/sources.yaml` with its catalog identifier, precipitation variable, `kind` and member
dimension; a source on a finer regular grid needs `regrid: true`.

## Layout

- `src/precipitation_benchmark/`: `data/` (forecasts, gridded references, gauges and EURADCLIM), `processing/`
  (accumulation, regridding), `evaluation/` (`metrics/` one file per metric, `scoring.py` combining them,
  `bootstrap.py` for intervals, `benchmark.py` running it all), `visualization/` (figures).
- `scripts/`: `evaluate.py`, `list_sources.py`, `list_metrics.py`.
- `configs/`: sources and evaluation settings. `tests/`: `uv run pytest`, on synthetic data.
- `notes.md`: findings about the sources and decisions.
