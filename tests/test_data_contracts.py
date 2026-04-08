from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ev_demand.data_sources import demand_ingest
from ev_demand.data_sources.demand_ingest import DemandIngestionError, standardize_demand_schema


def test_standardize_demand_schema_maps_and_aggregates() -> None:
    raw = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-01", "2025-01-02"],
        "city": ["Berlin", "Berlin", "Berlin"],
        "demand_kwh": [10.0, 12.0, 8.0],
    })

    standardized = standardize_demand_schema(raw)

    assert standardized.columns.tolist() == ["ds", "region", "y"]
    assert len(standardized) == 2
    assert standardized.loc[0, "region"] == "berlin"
    assert standardized.loc[0, "y"] == 22.0


def test_standardize_demand_schema_requires_target_column() -> None:
    raw = pd.DataFrame({
        "date": ["2025-01-01"],
        "region": ["berlin"],
        "not_target": [10.0],
    })

    with pytest.raises(DemandIngestionError):
        standardize_demand_schema(raw)


def test_read_remote_frame_supports_xlsb(
        monkeypatch: pytest.MonkeyPatch) -> None:

    class FakeResponse:
        headers = {
            "Content-Disposition":
            "attachment; filename=OUTLOOK_PASSENGERSAUTOS_2024Q1.XLSB"
        }
        content = b"not-a-real-binary"

        def raise_for_status(self) -> None:
            return None

    read_calls: list[str | None] = []

    def fake_get(url: str, headers: dict[str, str],
                 timeout: int) -> FakeResponse:
        return FakeResponse()

    def fake_read_excel(*args: object, **kwargs: object) -> pd.DataFrame:
        engine = kwargs.get("engine")
        read_calls.append(engine if isinstance(engine, str) else None)

        if engine in (None, "openpyxl"):
            raise ValueError("wrong engine for xlsb")

        return pd.DataFrame({
            "date": ["2025-01-01"],
            "region": ["berlin"],
            "demand_kwh": [123.0],
        })

    monkeypatch.setattr(demand_ingest.requests, "get", fake_get)
    monkeypatch.setattr(demand_ingest.pd, "read_excel", fake_read_excel)

    frame = demand_ingest._read_remote_frame(
        source_url="https://elaad.nl/nl/download/process/12274",
        timeout=30,
        token=None,
        excel_sheet="Sheet1",
    )

    assert not frame.empty
    assert "pyxlsb" in read_calls


def test_read_source_frame_supports_local_csv(tmp_path: Path) -> None:
    local_csv = tmp_path / "demand.csv"
    pd.DataFrame({
        "date": ["2025-01-01"],
        "region": ["berlin"],
        "demand_kwh": [12.0],
    }).to_csv(local_csv, index=False)

    frame = demand_ingest._read_source_frame(
        source=str(local_csv),
        timeout=30,
        token=None,
        excel_sheet=None,
    )

    assert len(frame) == 1
    assert frame.loc[0, "region"] == "berlin"


def test_normalize_excel_sheet_parses_numeric_index() -> None:
    assert demand_ingest._normalize_excel_sheet("0") == 0
    assert demand_ingest._normalize_excel_sheet(" Sheet1 ") == "Sheet1"


def test_standardize_demand_schema_with_column_overrides_and_year_dates(
) -> None:
    raw = pd.DataFrame({
        "Jaar": [2024, 2024, 2025],
        "gemeente": ["Berlin", "Berlin", "Berlin"],
        "aantal_evs_M": [10.0, 5.0, 20.0],
    })

    standardized = standardize_demand_schema(
        raw,
        date_column="Jaar",
        region_column="gemeente",
        target_column="aantal_evs_M",
    )

    assert standardized.loc[0, "ds"].strftime("%Y-%m-%d") == "2024-01-01"
    assert standardized.loc[0, "y"] == 15.0
