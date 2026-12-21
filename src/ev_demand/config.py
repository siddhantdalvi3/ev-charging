from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")

    demand_data_url: str | None = None
    demand_data_token: str | None = None
    demand_excel_sheet: str | None = None
    demand_date_column: str | None = None
    demand_region_column: str | None = None
    demand_target_column: str | None = None

    weather_timeout_seconds: int = 30

    target_country: str = "US"
    forecast_horizon_days: int = 30

    # Weather location for each demand region. All Boulder regions are within a
    # few kilometres of each other, so they share the city's coordinates.
    region_coordinates: dict[str, tuple[float, float]] = {
        "boulder_total": (40.0150, -105.2705),
        "gillaspie": (40.0150, -105.2705),
        "north_broadway": (40.0150, -105.2705),
        "pearl_st": (40.0150, -105.2705),
        "spruce_st": (40.0150, -105.2705),
    }

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def demand_raw_path(self) -> Path:
        return self.raw_dir / "demand.parquet"

    @property
    def weather_raw_path(self) -> Path:
        return self.raw_dir / "weather.parquet"

    @property
    def training_frame_path(self) -> Path:
        return self.processed_dir / "training_frame.parquet"

    @property
    def model_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"

    def ensure_directories(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
