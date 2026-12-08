"""Search provider registry, configuration, and default factory for OMNI Research Engine.

Manages instantiated ``SearchProvider`` adapters without duplicating provider
implementations, bypassing per-provider rate limits, creating HTTP clients, or
performing network/DNS requests during configuration or registration.
"""

import re
from collections.abc import Iterator, Sequence
from typing import Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from omni_research.core.config import Settings
from omni_research.crawling.url_policy import Resolver
from omni_research.search.aggregator import (
    DEFAULT_PROVIDER_TIMEOUT_SECONDS,
    SearchAggregator,
)
from omni_research.search.models import MAX_AGGREGATE_RESULTS, MAX_PROVIDERS
from omni_research.search.protocols import SearchProvider
from omni_research.search.providers.crossref import CrossrefSearchProvider
from omni_research.search.providers.pubmed import PubMedSearchProvider
from omni_research.search.providers.searxng import (
    SearXNGProviderError,
    SearXNGSearchProvider,
)

SUPPORTED_PROVIDER_NAMES: tuple[str, ...] = ("crossref", "pubmed", "searxng")
DEFAULT_ENABLED_PROVIDERS: tuple[str, ...] = ("crossref", "pubmed")

_PROVIDER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class SearchRegistryError(Exception):
    """Base exception raised for SearchProviderRegistry and configuration errors."""


class DuplicateProviderError(SearchRegistryError, ValueError):
    """Raised when registering a provider whose name is already registered."""


class ProviderNotFoundError(SearchRegistryError, KeyError):
    """Raised when looking up a provider name that is not registered."""


class InvalidProviderError(SearchRegistryError, ValueError):
    """Raised when a provider object or provider name fails validation."""


class ProviderLimitError(SearchRegistryError, ValueError):
    """Raised when registering another provider would exceed MAX_PROVIDERS."""


class ProviderConfigurationError(SearchRegistryError, ValueError):
    """Raised when search registry or default provider configuration is invalid."""


def _validate_provider_name(name: object) -> str:
    """Validate that a provider name is non-blank and syntactically well-formed."""
    if not isinstance(name, str):
        raise InvalidProviderError("Provider name must be a string.")
    if not name or name != name.strip() or not _PROVIDER_NAME_RE.match(name):
        raise InvalidProviderError(
            "Provider name must be non-empty, without whitespace, and use only "
            "alphanumeric characters, '.', '_', or '-'."
        )
    return name


class SearchRegistryConfig(BaseModel):
    """Lightweight, offline configuration for constructing a default search registry."""

    model_config = ConfigDict(frozen=True)

    enabled_providers: tuple[str, ...] = Field(
        default=DEFAULT_ENABLED_PROVIDERS,
        description="Ordered tuple of enabled built-in provider names.",
    )
    crossref_contact_email: str | None = Field(
        default=None,
        repr=False,
        description="Optional polite-pool contact email passed to CrossrefSearchProvider.",
    )
    pubmed_contact_email: str | None = Field(
        default=None,
        repr=False,
        description="Optional developer contact email passed to PubMedSearchProvider.",
    )
    searxng_base_url: str | None = Field(
        default=None,
        description="Explicit HTTPS base URL required when 'searxng' is enabled.",
    )

    @field_validator("enabled_providers")
    @classmethod
    def _validate_enabled_providers(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) > MAX_PROVIDERS:
            raise ValueError(f"Enabled providers cannot exceed {MAX_PROVIDERS}.")
        seen: set[str] = set()
        validated: list[str] = []
        for raw_name in value:
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("Enabled provider names must be non-empty strings.")
            if raw_name != raw_name.strip() or raw_name not in SUPPORTED_PROVIDER_NAMES:
                raise ValueError(
                    f"Unsupported provider name '{raw_name}'. "
                    f"Supported providers: {', '.join(SUPPORTED_PROVIDER_NAMES)}."
                )
            if raw_name in seen:
                raise ValueError(f"Duplicate enabled provider name '{raw_name}'.")
            seen.add(raw_name)
            validated.append(raw_name)
        return tuple(validated)

    @model_validator(mode="after")
    def _validate_searxng_requirement(self) -> Self:
        if "searxng" in self.enabled_providers:
            if self.searxng_base_url is None or not self.searxng_base_url.strip():
                raise ValueError(
                    "searxng_base_url must be supplied when 'searxng' is enabled."
                )
        return self


class SearchProviderRegistry:
    """Ordered, bounded registry of instantiated SearchProvider adapters."""

    def __init__(self, providers: Sequence[SearchProvider] = ()) -> None:
        self._providers: dict[str, SearchProvider] = {}
        self._names_lower: set[str] = set()
        for provider in providers:
            self.register(provider)

    def register(self, provider: SearchProvider) -> None:
        """Register a validated SearchProvider instance while preserving order."""
        if not isinstance(provider, SearchProvider):
            raise InvalidProviderError(
                "Registered object must implement the SearchProvider protocol."
            )

        name = _validate_provider_name(provider.name)
        lowered = name.lower()
        if lowered in self._names_lower:
            raise DuplicateProviderError(
                f"Search provider '{name}' is already registered."
            )

        if len(self._providers) >= MAX_PROVIDERS:
            raise ProviderLimitError(
                f"Cannot register more than {MAX_PROVIDERS} search providers."
            )

        self._providers[name] = provider
        self._names_lower.add(lowered)

    def get(self, name: str) -> SearchProvider:
        """Retrieve a registered SearchProvider by exact name."""
        validated_name = _validate_provider_name(name)
        provider = self._providers.get(validated_name)
        if provider is None:
            raise ProviderNotFoundError(
                f"Search provider '{validated_name}' is not registered."
            )
        return provider

    @property
    def providers(self) -> tuple[SearchProvider, ...]:
        """Return an immutable tuple of registered providers in registration order."""
        return tuple(self._providers.values())

    @property
    def provider_names(self) -> tuple[str, ...]:
        """Return an immutable tuple of registered provider names in order."""
        return tuple(self._providers.keys())

    def list_names(self) -> tuple[str, ...]:
        """Return registered provider names in registration order."""
        return self.provider_names

    def has_provider(self, name: str) -> bool:
        """Return True if a provider with the given exact name is registered."""
        if not isinstance(name, str) or not name or name != name.strip():
            return False
        return name in self._providers

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.has_provider(name)

    def __len__(self) -> int:
        return len(self._providers)

    def __iter__(self) -> Iterator[SearchProvider]:
        return iter(self._providers.values())

    def create_aggregator(
        self,
        *,
        provider_timeout_seconds: float = DEFAULT_PROVIDER_TIMEOUT_SECONDS,
        max_results: int = MAX_AGGREGATE_RESULTS,
    ) -> SearchAggregator:
        """Construct a SearchAggregator reusing the registered provider instances."""
        return SearchAggregator(
            self.providers,
            provider_timeout_seconds=provider_timeout_seconds,
            max_results=max_results,
        )


def create_default_search_registry(
    *,
    config: SearchRegistryConfig | None = None,
    enabled_providers: Sequence[str] | None = None,
    crossref_contact_email: str | None = None,
    pubmed_contact_email: str | None = None,
    searxng_base_url: str | None = None,
    settings: Settings | None = None,
    resolver: Resolver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> SearchProviderRegistry:
    """Create a SearchProviderRegistry with configured built-in search providers.

    By default, ``crossref`` and ``pubmed`` are enabled while ``searxng``
    remains disabled unless both explicitly included in ``enabled_providers``
    and given a valid HTTPS ``searxng_base_url``. Performs zero network or DNS
    requests during construction and instantiates each enabled provider once.
    """
    if config is not None:
        if any(
            value is not None
            for value in (
                enabled_providers,
                crossref_contact_email,
                pubmed_contact_email,
                searxng_base_url,
            )
        ):
            raise ProviderConfigurationError(
                "Pass either 'config' or individual provider configuration arguments, not both."
            )
        if not isinstance(config, SearchRegistryConfig):
            raise ProviderConfigurationError("config must be a SearchRegistryConfig instance.")
        resolved_config = config
    else:
        resolved_enabled = (
            tuple(enabled_providers)
            if enabled_providers is not None
            else DEFAULT_ENABLED_PROVIDERS
        )
        try:
            resolved_config = SearchRegistryConfig(
                enabled_providers=resolved_enabled,
                crossref_contact_email=crossref_contact_email,
                pubmed_contact_email=pubmed_contact_email,
                searxng_base_url=searxng_base_url,
            )
        except ValidationError as exc:
            raise ProviderConfigurationError(str(exc)) from exc

    registry = SearchProviderRegistry()
    for provider_name in resolved_config.enabled_providers:
        try:
            if provider_name == "crossref":
                provider: SearchProvider = CrossrefSearchProvider(
                    contact_email=resolved_config.crossref_contact_email,
                    settings=settings,
                    resolver=resolver,
                    transport=transport,
                )
            elif provider_name == "pubmed":
                provider = PubMedSearchProvider(
                    email=resolved_config.pubmed_contact_email,
                    settings=settings,
                    resolver=resolver,
                    transport=transport,
                )
            elif provider_name == "searxng":
                if resolved_config.searxng_base_url is None:
                    raise ProviderConfigurationError(
                        "searxng_base_url must be supplied when 'searxng' is enabled."
                    )
                provider = SearXNGSearchProvider(
                    resolved_config.searxng_base_url,
                    settings=settings,
                    resolver=resolver,
                    transport=transport,
                )
            else:
                raise ProviderConfigurationError(
                    f"Unsupported provider name '{provider_name}'."
                )
        except (SearXNGProviderError, ValueError) as exc:
            raise ProviderConfigurationError(
                f"Invalid configuration for search provider '{provider_name}'."
            ) from exc

        registry.register(provider)

    return registry
