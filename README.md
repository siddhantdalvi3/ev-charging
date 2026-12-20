# EV Charging Demand Forecast

Forecast daily regional EV charging electricity demand for Germany using:

- Prophet (time-series baseline)
- scikit-learn (residual correction)
- Open-Meteo weather APIs (external regressors)

## Data used so far

The pipeline expects daily charging demand per region. Open daily charging data for Germany was not available, so the current run uses Elaad's public outlook for the Netherlands (`outlook_personenautos_2024Q1.xlsb`): the projected number of electric cars per region, one value a year from 2023 to 2050.

On that data the holdout is the last 7 yearly values. The hybrid model beats a naive last-value forecast in 5 of 6 regions:

| Region | Model sMAPE | Naive sMAPE |
| --- | ---: | ---: |
| Noord | 10.9% | 55.0% |
| G4 | 11.6% | 33.1% |
| Zuidwest | 15.5% | 23.0% |
| Oost | 15.6% | 33.4% |
| Zuid | 16.6% | 31.1% |
| Noordwest | 21.6% | 19.8% |

These targets are themselves projections, not measurements, so the numbers show the pipeline works rather than how well it predicts real demand.

## Approach

- Prophet models the trend and weekly and yearly seasonality, which keeps the forecast easy to explain.
- A scikit-learn model then learns what Prophet gets wrong, using weather as extra input.
- Weather comes from the free Open-Meteo API, and every step can be rerun from the command line.

## Project layout

- `src/ev_demand/` core package
- `data/raw/` ingested demand + weather data
- `data/processed/` aligned modeling datasets
- `artifacts/models/` saved model artifacts
- `artifacts/reports/` evaluation and forecast outputs
- `tests/` schema and feature pipeline tests

## Setup (uv)

```bash
uv sync
cp .env.example .env
```

Update `.env` with `DEMAND_DATA_URL` as either a public dataset URL or a local file path.
If the source is Excel (`.xlsx` or `.xlsb`), optionally set `DEMAND_EXCEL_SHEET`.

Examples:

```bash
DEMAND_DATA_URL=/Users/you/Downloads/OUTLOOK_PASSENGERSAUTOS_2024Q1.XLSB
DEMAND_EXCEL_SHEET=0
```

For Elaad outlook files where columns are Dutch and yearly, provide explicit mapping:

```bash
DEMAND_DATA_URL=/path/to/outlook_personenautos_2024Q1.xlsb
DEMAND_EXCEL_SHEET=outlook_personenautos_2024Q1
DEMAND_DATE_COLUMN=Jaar
DEMAND_REGION_COLUMN=gemeente
DEMAND_TARGET_COLUMN=aantal_evs_M
```

## Run pipeline

Pull demand + weather data and build aligned datasets:

```bash
uv run ev-demand pull-data
```

Train Prophet + residual model and generate evaluation metrics:

```bash
uv run ev-demand train
```

If you are using yearly outlook data (for example Elaad outlook XLSB), use a smaller holdout window:

```bash
uv run ev-demand train --holdout-days 7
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

- Open-Meteo does not require an API key for the endpoints used.
- If direct German EV charging demand is sparse for your selected source, use a documented proxy target as a fallback and record assumptions in the report.
