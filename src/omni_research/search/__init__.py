"""Multi-source search discovery and query execution."""

from omni_research.search.aggregator import SearchAggregator
from omni_research.search.models import (
    ProviderSearchStatus,
    SearchQuery,
    SearchResponse,
    SearchResult,
    normalize_search_url,
)
from omni_research.search.protocols import SearchProvider
from omni_research.search.registry import (
    DuplicateProviderError,
    InvalidProviderError,
    ProviderConfigurationError,
    ProviderLimitError,
    ProviderNotFoundError,
    SearchProviderRegistry,
    SearchRegistryConfig,
    SearchRegistryError,
    create_default_search_registry,
)

__all__ = [
    "DuplicateProviderError",
    "InvalidProviderError",
    "ProviderConfigurationError",
    "ProviderLimitError",
    "ProviderNotFoundError",
    "ProviderSearchStatus",
    "SearchAggregator",
    "SearchProvider",
    "SearchProviderRegistry",
    "SearchQuery",
    "SearchRegistryConfig",
    "SearchRegistryError",
    "SearchResponse",
    "SearchResult",
    "create_default_search_registry",
    "normalize_search_url",
]
