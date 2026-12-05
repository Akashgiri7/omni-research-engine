"""FastAPI application entrypoint for OMNI Research Engine."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from omni_research import __version__
from omni_research.core.config import Settings, get_settings

APP_TITLE = "OMNI Research Engine"
APP_DESCRIPTION = (
    "Universal AI Research Engine for intent understanding, multi-source search, "
    "crawling, extraction, evidence verification, and deep research synthesis."
)


class HealthResponse(BaseModel):
    """Schema for the service health-check response."""

    status: Literal["healthy"] = Field(
        default="healthy",
        description="Operational status of the API service.",
    )
    application: str = Field(
        default=APP_TITLE,
        description="Human-readable application name.",
    )
    version: str = Field(
        default=__version__,
        description="Current API version.",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings if settings is not None else get_settings()

    application = FastAPI(
        title=APP_TITLE,
        description=APP_DESCRIPTION,
        version=__version__,
    )
    application.state.settings = resolved_settings

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["system"],
        summary="Service health check",
    )
    def health_check() -> HealthResponse:
        """Return the current health status, application name, and version."""
        return HealthResponse(
            status="healthy",
            application=APP_TITLE,
            version=__version__,
        )

    return application


app = create_app()
