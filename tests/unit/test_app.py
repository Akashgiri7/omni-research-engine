"""Unit tests for the OMNI Research Engine FastAPI application."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from omni_research import __version__
from omni_research.app import APP_DESCRIPTION, APP_TITLE, HealthResponse, app


def test_app_import_and_metadata() -> None:
    """Verify that the FastAPI application imports with the expected metadata."""
    assert isinstance(app, FastAPI)
    assert app.title == "OMNI Research Engine"
    assert app.title == APP_TITLE
    assert app.description == APP_DESCRIPTION
    assert app.version == "0.1.0"
    assert app.version == __version__


def test_health_endpoint_returns_200_and_expected_payload() -> None:
    """Verify GET /health returns HTTP 200 and the expected JSON payload."""
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "application": "OMNI Research Engine",
        "version": "0.1.0",
    }


def test_health_response_matches_pydantic_schema() -> None:
    """Verify the /health payload validates against HealthResponse."""
    with TestClient(app) as client:
        response = client.get("/health")

    payload = response.json()
    validated = HealthResponse.model_validate(payload)

    assert validated.status == "healthy"
    assert validated.application == "OMNI Research Engine"
    assert validated.version == "0.1.0"
    assert set(payload.keys()) == set(HealthResponse.model_fields.keys())
