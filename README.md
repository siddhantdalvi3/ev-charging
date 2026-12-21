# EV Charging Demand Forecast

Forecast daily electricity demand at public EV chargers, using real charging sessions from the City of Boulder, Colorado.

- Prophet for trend and weekly and yearly seasonality
- A scikit-learn gradient boosting model that corrects Prophet's errors using weather
- Daily weather from the Open-Meteo archive, and US public holidays

![Daily charging energy at Boulder's public chargers, actual vs forecast](docs/holdout_forecast.png)

## Data

[Electric Vehicle Charging Station Data](https://open-data.bouldercolorado.gov/) from the City of Boulder open data portal (CC0): one row per charging session at city-owned public chargers. `scripts/prepare_boulder.py` downloads all 148,136 sessions and sums the energy per day for:

| Region | What it covers | Days |
| --- | --- | ---: |
| `boulder_total` | all city chargers | 2,069 |
| `gillaspie` | 1360 Gillaspie Dr | 2,025 |
| `north_broadway` | 3172 Broadway | 1,836 |
| `pearl_st` | 1500 Pearl St | 1,986 |
| `spruce_st` | 1100 Spruce St | 1,725 |

The four sites are the ones with sessions from 2018 onwards. A day without sessions counts as zero demand. When a site has no sessions for 14 days or more in a row, it was closed or out of service (spring 2020, or Spruce St for most of the second half of 2022), so those days are left out.

The series runs from January 2018 to 31 August 2023. From September 2023 the number of sessions halves at every site at once, while the number of reporting stations goes up. I couldn't find the cause documented anywhere, so the data stops before that break. Run `prepare_boulder.py --end-date none` to keep everything.

## Results

The last 90 days of each region are held out (3 June to 31 August 2023; from 2 May at Pearl St, which was out of service for a month). The baseline repeats the last week before the holdout.

| Region | Mean kWh/day | Model MAE | Naive MAE | Model sMAPE | Naive sMAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `boulder_total` | 1,474 | **206** | 314 | **14.3%** | 23.0% |
| `gillaspie` | 190 | **79** | 106 | **48.9%** | 61.9% |
| `north_broadway` | 126 | **52** | 58 | **43.3%** | 49.3% |
| `pearl_st` | 89 | **42** | 57 | **52.8%** | 88.8% |
| `spruce_st` | 72 | **28** | 41 | **45.9%** | 58.2% |

- **City-wide**, the model is about a third more accurate than the baseline. It follows the level and the summer rise but smooths over day-to-day swings.
- **Single sites** are much noisier, since a few long sessions can double a day's energy. The model still beats the baseline at all four, but its errors are 40–50% of a typical day.
- The holdout uses observed weather, as if the weather forecast were perfect, so real forecasts would be somewhat less accurate.

## Approach

- Prophet models the trend, weekly and yearly seasonality, holidays and weather.
- A gradient boosting model learns what Prophet gets wrong from calendar and weather features. Lagged demand is left out, so a 90-day forecast doesn't depend on values it wouldn't have.
- Every step runs from the command line.

## Project layout

- `src/ev_demand/` core package
- `scripts/prepare_boulder.py` downloads the Boulder sessions and builds daily demand
- `scripts/plot_holdout.py` draws the chart above
- `data/raw/` demand and weather data
- `data/processed/` aligned modelling dataset
- `artifacts/models/` saved models
- `artifacts/reports/` evaluation and forecast outputs
- `tests/` tests

## Setup (uv)

```bash
uv sync
cp .env.example .env
```

Build the daily demand file from the Boulder data (about a minute):

```bash
uv run python scripts/prepare_boulder.py
```

`.env.example` already points at that file. To use another source, set `DEMAND_DATA_URL` to a URL or local path (CSV, Parquet, XLSX or XLSB) and map its columns with `DEMAND_DATE_COLUMN`, `DEMAND_REGION_COLUMN` and `DEMAND_TARGET_COLUMN`.

## Run pipeline

Load demand, fetch weather and build the training dataset:

```bash
uv run ev-demand pull-data
```

Train the models and write holdout metrics:

```bash
uv run ev-demand train --holdout-days 90
```

Generate a 30-day forecast:

```bash
uv run ev-demand predict
```

Run tests:

```bash
uv run pytest
```

## Data contract for demand labels

The demand dataset can be CSV, Parquet, XLSX, or XLSB and should provide at least these logical fields:

- date column: one of `ds`, `date`, `timestamp`
- region column: one of `region`, `city`, `zone`, `location`
- target column: one of `y`, `demand_kwh`, `energy_kwh`, `kwh`, `value`

The pipeline standardizes these to:

- `ds`: pandas datetime (daily)
- `region`: string region identifier
- `y`: demand in kWh

## Notes

- Open-Meteo doesn't need an API key for the endpoints used.
