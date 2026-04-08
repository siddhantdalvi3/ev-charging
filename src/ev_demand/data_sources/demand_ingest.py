from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

import pandas as pd
import requests

from ev_demand.config import Settings

_DATE_COLUMNS = ("ds", "date", "timestamp", "datetime")
_REGION_COLUMNS = ("region", "city", "zone", "location")
_TARGET_COLUMNS = ("y", "demand_kwh", "energy_kwh", "kwh", "value")
_EXCEL_SUFFIXES = (".xls", ".xlsx", ".xlsm", ".xlsb")

_DATE_FALLBACK_COLUMNS = _DATE_COLUMNS + ("jaar", "year")
_REGION_FALLBACK_COLUMNS = _REGION_COLUMNS + (
    "gemeente",
    "provincie",
    "nal_regio",
    "res_regio",
    "bu_naam",
    "bu_code",
)
_TARGET_FALLBACK_COLUMNS = _TARGET_COLUMNS + (
    "aantal_evs_m",
    "aantal_evs_l",
    "aantal_evs_h",
    "aantal_evs",
)


class DemandIngestionError(ValueError):
    """Raised when demand ingestion cannot produce a valid target frame."""


def _pick_column(columns: list[str], candidates: tuple[str, ...],
                 field_name: str) -> str:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    raise DemandIngestionError(
        f"Missing {field_name} column. Expected one of: {', '.join(candidates)}"
    )


def _find_column(columns: list[str], requested_name: str,
                 field_name: str) -> str:
    lowered = {column.lower(): column for column in columns}
    candidate = requested_name.strip().lower()
    if candidate in lowered:
        return lowered[candidate]
    raise DemandIngestionError(
        f"Configured {field_name} column '{requested_name}' was not found in source data."
    )


def _file_suffix_from_url(source_url: str) -> str:
    parsed = urlparse(source_url)
    return Path(unquote(parsed.path)).suffix.lower()


def _filename_from_content_disposition(
        content_disposition: str | None) -> str | None:
    if not content_disposition:
        return None

    parts = [part.strip() for part in content_disposition.split(";")]
    for part in parts:
        lowered = part.lower()
        if lowered.startswith("filename*="):
            value = part.split("=", 1)[1].strip().strip('"')
            if "''" in value:
                value = value.split("''", 1)[1]
            return unquote(value)
        if lowered.startswith("filename="):
            return part.split("=", 1)[1].strip().strip('"')
    return None


def _infer_payload_kind(source_url: str, response: requests.Response) -> str:
    suffix = _file_suffix_from_url(source_url)
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".csv":
        return "csv"
    if suffix in _EXCEL_SUFFIXES:
        return "excel"

    filename = _filename_from_content_disposition(
        response.headers.get("Content-Disposition"))
    if filename:
        filename_suffix = Path(filename).suffix.lower()
        if filename_suffix == ".parquet":
            return "parquet"
        if filename_suffix == ".csv":
            return "csv"
        if filename_suffix in _EXCEL_SUFFIXES:
            return "excel"

    content_type = (response.headers.get("Content-Type") or "").lower()
    if "parquet" in content_type:
        return "parquet"
    if "csv" in content_type or "text/plain" in content_type:
        return "csv"
    if "excel" in content_type or "spreadsheet" in content_type:
        return "excel"

    return "csv"


def _normalize_excel_sheet(sheet_name: str | int | None) -> str | int | None:
    if sheet_name is None or isinstance(sheet_name, int):
        return sheet_name

    normalized = sheet_name.strip()
    if not normalized:
        return None
    if normalized.isdigit():
        return int(normalized)
    return normalized


def _read_excel_frame(payload: BytesIO | Path,
                      sheet_name: str | int | None = None) -> pd.DataFrame:
    selected_sheet = _normalize_excel_sheet(sheet_name)
    if selected_sheet is None:
        selected_sheet = 0

    engines: tuple[Literal["openpyxl", "pyxlsb"] | None,
                   ...] = (None, "openpyxl", "pyxlsb")
    for engine in engines:
        if isinstance(payload, BytesIO):
            payload.seek(0)
        try:
            if engine is None:
                frame = pd.read_excel(payload, sheet_name=selected_sheet)
            else:
                frame = pd.read_excel(payload,
                                      sheet_name=selected_sheet,
                                      engine=engine)
            if isinstance(frame, dict):
                if not frame:
                    raise DemandIngestionError("Excel file is empty.")
                return next(iter(frame.values()))
            return frame
        except Exception:
            continue

    raise DemandIngestionError(
        "Unable to read Excel demand file. Install required readers and check DEMAND_EXCEL_SHEET."
    )


def _read_remote_frame(source_url: str,
                       timeout: int,
                       token: str | None = None,
                       excel_sheet: str | int | None = None) -> pd.DataFrame:
    headers = {"Accept": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    response = requests.get(source_url, headers=headers, timeout=timeout)
    response.raise_for_status()

    payload = BytesIO(response.content)
    payload_kind = _infer_payload_kind(source_url, response)

    if payload_kind == "parquet":
        return pd.read_parquet(payload)
    if payload_kind == "excel":
        return _read_excel_frame(payload, sheet_name=excel_sheet)

    return pd.read_csv(payload)


def _read_local_frame(source_path: Path,
                      excel_sheet: str | int | None = None) -> pd.DataFrame:
    resolved_path = source_path.expanduser().resolve()
    if not resolved_path.exists():
        raise DemandIngestionError(
            f"Demand source file not found: {resolved_path}")

    suffix = resolved_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(resolved_path)
    if suffix in _EXCEL_SUFFIXES:
        return _read_excel_frame(resolved_path, sheet_name=excel_sheet)
    return pd.read_csv(resolved_path)


def _read_source_frame(source: str,
                       timeout: int,
                       token: str | None = None,
                       excel_sheet: str | int | None = None) -> pd.DataFrame:
    parsed = urlparse(source)
    if parsed.scheme in {"http", "https"}:
        return _read_remote_frame(
            source_url=source,
            timeout=timeout,
            token=token,
            excel_sheet=excel_sheet,
        )

    if parsed.scheme == "file":
        local_path = Path(unquote(parsed.path))
    else:
        local_path = Path(source)

    return _read_local_frame(local_path, excel_sheet=excel_sheet)


def standardize_demand_schema(
    raw_df: pd.DataFrame,
    date_column: str | None = None,
    region_column: str | None = None,
    target_column: str | None = None,
) -> pd.DataFrame:
    if raw_df.empty:
        raise DemandIngestionError("Demand source returned no rows.")

    source_columns = raw_df.columns.tolist()
    date_col = (_find_column(
        source_columns, date_column, "date") if date_column else _pick_column(
            source_columns, _DATE_FALLBACK_COLUMNS, "date"))
    region_col = (_find_column(source_columns, region_column, "region")
                  if region_column else _pick_column(
                      source_columns, _REGION_FALLBACK_COLUMNS, "region"))
    target_col = (_find_column(source_columns, target_column, "target")
                  if target_column else _pick_column(
                      source_columns, _TARGET_FALLBACK_COLUMNS, "target"))

    standardized = raw_df.rename(columns={
        date_col: "ds",
        region_col: "region",
        target_col: "y"
    })
    standardized = standardized[["ds", "region", "y"]].copy()

    raw_date = standardized["ds"]
    year_values = pd.to_numeric(raw_date, errors="coerce")
    looks_like_year = (year_values.notna().mean() > 0.95
                       and year_values.dropna().between(1900, 2200).all())
    if looks_like_year:
        standardized["ds"] = pd.to_datetime(
            year_values.astype("Int64").astype(str) + "-01-01",
            errors="coerce",
        )
    else:
        standardized["ds"] = pd.to_datetime(raw_date,
                                            errors="coerce").dt.floor("D")
    standardized["region"] = standardized["region"].astype(
        str).str.strip().str.lower()
    standardized["y"] = pd.to_numeric(standardized["y"], errors="coerce")

    standardized = standardized.dropna(subset=["ds", "region", "y"])
    standardized = standardized[standardized["y"] >= 0]

    if standardized.empty:
        raise DemandIngestionError(
            "No valid demand records remain after schema standardization.")

    # Collapse duplicate observations into one daily regional value.
    standardized = (standardized.groupby(
        ["ds", "region"],
        as_index=False)["y"].sum().sort_values(["region",
                                                "ds"]).reset_index(drop=True))

    return standardized


def ingest_public_demand(settings: Settings) -> pd.DataFrame:
    """Download and standardize public demand labels, then persist to parquet."""

    if not settings.demand_data_url:
        raise DemandIngestionError(
            "DEMAND_DATA_URL is not configured. Set it in .env before running pull-data."
        )

    frame = _read_source_frame(
        source=settings.demand_data_url,
        timeout=settings.weather_timeout_seconds,
        token=settings.demand_data_token,
        excel_sheet=settings.demand_excel_sheet,
    )
    standardized = standardize_demand_schema(
        frame,
        date_column=settings.demand_date_column,
        region_column=settings.demand_region_column,
        target_column=settings.demand_target_column,
    )

    output_path: Path = settings.demand_raw_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    standardized.to_parquet(output_path, index=False)

    metadata = pd.DataFrame([{
        "source_url": settings.demand_data_url,
        "rows": len(standardized),
        "start_ds": standardized["ds"].min(),
        "end_ds": standardized["ds"].max(),
        "regions": standardized["region"].nunique(),
    }])
    metadata.to_csv(settings.raw_dir / "demand_source_metadata.csv",
                    index=False)

    return standardized
