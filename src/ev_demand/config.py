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

    target_country: str = "DE"
    forecast_horizon_days: int = 30

    # Daily regional defaults (major German cities as regional proxies)
    region_coordinates: dict[str, tuple[float, float]] = {
        "berlin": (52.5200, 13.4050),
        "hamburg": (53.5511, 9.9937),
        "munich": (48.1374, 11.5755),
        "cologne": (50.9375, 6.9603),
        "frankfurt": (50.1109, 8.6821),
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
