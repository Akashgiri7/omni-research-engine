"""Centralized application configuration for OMNI Research Engine."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="OMNI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "testing", "production"] = Field(
        default="development",
        description="Runtime environment mode.",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Application logging verbosity level.",
    )
    request_timeout_seconds: float = Field(
        default=15.0,
        gt=0.0,
        le=120.0,
        description="Maximum HTTP/network request timeout in seconds.",
    )
    max_concurrent_research_jobs: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Maximum number of concurrent research jobs (4 GB RAM target).",
    )
    data_dir: Path = Field(
        default=Path("data"),
        description="Base directory for local research data.",
    )


def get_settings() -> Settings:
    """Return a configured Settings instance."""
    return Settings()
