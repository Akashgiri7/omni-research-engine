"""Unit tests for the centralized OMNI Research Engine configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from omni_research.app import create_app
from omni_research.core.config import Settings, get_settings


def test_default_configuration_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Settings returns expected defaults when no overrides are present."""
    for env_var in (
        "OMNI_ENVIRONMENT",
        "OMNI_LOG_LEVEL",
        "OMNI_REQUEST_TIMEOUT_SECONDS",
        "OMNI_MAX_CONCURRENT_RESEARCH_JOBS",
        "OMNI_DATA_DIR",
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.chdir(tmp_path)

    settings = get_settings()

    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.request_timeout_seconds == 15.0
    assert settings.max_concurrent_research_jobs == 1
    assert settings.data_dir == Path("data")


def test_settings_reads_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify Settings loads values from OMNI_-prefixed environment variables."""
    custom_data_dir = tmp_path / "custom_data"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OMNI_ENVIRONMENT", "testing")
    monkeypatch.setenv("OMNI_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("OMNI_REQUEST_TIMEOUT_SECONDS", "30.5")
    monkeypatch.setenv("OMNI_MAX_CONCURRENT_RESEARCH_JOBS", "3")
    monkeypatch.setenv("OMNI_DATA_DIR", str(custom_data_dir))
    monkeypatch.setenv("OMNI_UNRELATED_EXTRA_VAR", "ignored_value")

    settings = get_settings()

    assert settings.environment == "testing"
    assert settings.log_level == "DEBUG"
    assert settings.request_timeout_seconds == 30.5
    assert settings.max_concurrent_research_jobs == 3
    assert settings.data_dir == custom_data_dir


@pytest.mark.parametrize("invalid_timeout", [0.0, -1.0, 120.1])
def test_invalid_request_timeout_is_rejected(invalid_timeout: float) -> None:
    """Verify request_timeout_seconds rejects values <= 0 or > 120."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, request_timeout_seconds=invalid_timeout)


@pytest.mark.parametrize("invalid_concurrency", [0, -2, 5])
def test_invalid_concurrency_is_rejected(invalid_concurrency: int) -> None:
    """Verify max_concurrent_research_jobs rejects values < 1 or > 4."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_concurrent_research_jobs=invalid_concurrency)


def test_settings_instantiation_does_not_create_directories(tmp_path: Path) -> None:
    """Verify instantiating Settings does not create data_dir on disk."""
    target_dir = tmp_path / "nonexistent_omni_data"
    assert not target_dir.exists()

    settings = Settings(_env_file=None, data_dir=target_dir)

    assert settings.data_dir == target_dir
    assert not target_dir.exists()


def test_create_app_stores_provided_settings_in_app_state(tmp_path: Path) -> None:
    """Verify create_app() attaches the provided Settings object to app.state.settings."""
    custom_settings = Settings(
        _env_file=None,
        environment="production",
        log_level="WARNING",
        request_timeout_seconds=45.0,
        max_concurrent_research_jobs=2,
        data_dir=tmp_path / "app_data",
    )

    configured_app = create_app(settings=custom_settings)

    assert configured_app.state.settings is custom_settings
    assert configured_app.state.settings.environment == "production"
    assert configured_app.state.settings.max_concurrent_research_jobs == 2


def test_create_app_loads_default_settings_when_omitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify create_app() loads default Settings into app.state.settings when omitted."""
    for env_var in (
        "OMNI_ENVIRONMENT",
        "OMNI_LOG_LEVEL",
        "OMNI_REQUEST_TIMEOUT_SECONDS",
        "OMNI_MAX_CONCURRENT_RESEARCH_JOBS",
        "OMNI_DATA_DIR",
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.chdir(tmp_path)

    default_app = create_app()

    assert isinstance(default_app.state.settings, Settings)
    assert default_app.state.settings.environment == "development"
    assert default_app.state.settings.max_concurrent_research_jobs == 1
