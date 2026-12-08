"""External search provider adapters for OMNI Research Engine."""

from omni_research.search.providers.crossref import (
    CrossrefProviderError,
    CrossrefSearchProvider,
)
from omni_research.search.providers.pubmed import (
    PubMedProviderError,
    PubMedSearchProvider,
)
from omni_research.search.providers.searxng import (
    SearXNGProviderError,
    SearXNGSearchProvider,
)

__all__ = [
    "CrossrefProviderError",
    "CrossrefSearchProvider",
    "PubMedProviderError",
    "PubMedSearchProvider",
    "SearXNGProviderError",
    "SearXNGSearchProvider",
]
