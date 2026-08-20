"""Service configuration."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_provider: str = "openai"
    storage_format: str = "parquet"
    lake_root: str = "lake"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = SettingsConfigDict(env_prefix="GRIDOPS_", env_file=".env", extra="ignore")


settings = Settings()
