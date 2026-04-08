# EV Charging Demand Forecast

Forecast daily regional EV charging electricity demand for Germany using:

- Prophet (time-series baseline)
- scikit-learn (residual correction)
- Open-Meteo weather APIs (external regressors)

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
