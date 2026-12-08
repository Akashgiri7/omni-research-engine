"""External search provider adapters for OMNI Research Engine."""

from omni_research.search.providers.crossref import (
    CrossrefProviderError,
    CrossrefSearchProvider,
)
from omni_research.search.providers.pubmed import (
    PubMedProviderError,
    PubMedSearchProvider,
)

__all__ = [
    "CrossrefProviderError",
    "CrossrefSearchProvider",
    "PubMedProviderError",
    "PubMedSearchProvider",
]
