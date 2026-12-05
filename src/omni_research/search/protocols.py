"""Provider protocol definitions for OMNI Research Engine search discovery."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from omni_research.search.models import SearchQuery, SearchResult


@runtime_checkable
class SearchProvider(Protocol):
    """Interface implemented by modular, provider-independent search backends."""

    name: str

    async def search(self, query: SearchQuery) -> Sequence[SearchResult]:
        """Execute a search query and return provider-ranked SearchResult entries."""
        ...
