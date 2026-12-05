"""Sequential, bounded search aggregator for OMNI Research Engine.

Executes configured ``SearchProvider`` instances one at a time, enforces
per-provider timeouts, validates and normalizes untrusted result URLs,
deduplicates results deterministically, and records provider telemetry without
performing DNS lookups, HTTP fetches, or SQLite writes.
"""

import asyncio
import time
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import ValidationError

from omni_research.search.models import (
    MAX_AGGREGATE_RESULTS,
    MAX_PROVIDERS,
    ProviderSearchStatus,
    SearchQuery,
    SearchResponse,
    SearchResult,
    normalize_search_url,
)
from omni_research.search.protocols import SearchProvider

DEFAULT_PROVIDER_TIMEOUT_SECONDS: float = 10.0
MAX_PROVIDER_TIMEOUT_SECONDS: float = 120.0


def _validate_provider_item(raw_item: object) -> SearchResult:
    """Strictly validate and normalize a raw item returned by a provider."""
    if isinstance(raw_item, dict):
        validated = SearchResult.model_validate(raw_item)
    elif isinstance(raw_item, SearchResult):
        validated = SearchResult.model_validate(
            {
                "title": raw_item.title,
                "url": raw_item.url,
                "normalized_url": getattr(raw_item, "normalized_url", ""),
                "snippet": getattr(raw_item, "snippet", ""),
                "provider": raw_item.provider,
                "rank": raw_item.rank,
                "retrieved_at": raw_item.retrieved_at,
            }
        )
    else:
        raise TypeError("Provider result must be a SearchResult instance.")

    # Re-verify syntactic URL normalization explicitly even for prebuilt instances.
    normalize_search_url(validated.url)
    return validated


class SearchAggregator:
    """Deterministic sequential search aggregator across multiple providers.

    Ranking Policy:
        Results retain provider execution order (first configured provider to
        last) and each provider's internal 1-based ``rank``. When multiple
        providers return the same normalized URL, the first retained occurrence
        takes precedence. This is deterministic aggregation, not AI relevance
        scoring.
    """

    def __init__(
        self,
        providers: Sequence[SearchProvider],
        *,
        provider_timeout_seconds: float = DEFAULT_PROVIDER_TIMEOUT_SECONDS,
        max_results: int = MAX_AGGREGATE_RESULTS,
    ) -> None:
        if len(providers) > MAX_PROVIDERS:
            raise ValueError(f"Configured providers cannot exceed {MAX_PROVIDERS}.")
        if (
            provider_timeout_seconds <= 0
            or provider_timeout_seconds > MAX_PROVIDER_TIMEOUT_SECONDS
        ):
            raise ValueError(
                f"provider_timeout_seconds must be > 0 and <= {MAX_PROVIDER_TIMEOUT_SECONDS}."
            )
        if not 1 <= max_results <= MAX_AGGREGATE_RESULTS:
            raise ValueError(f"max_results must be between 1 and {MAX_AGGREGATE_RESULTS}.")

        validated_providers: list[SearchProvider] = []
        for provider in providers:
            if not isinstance(provider, SearchProvider):
                raise TypeError("All providers must implement the SearchProvider protocol.")
            if not isinstance(provider.name, str) or not provider.name.strip():
                raise ValueError("Each SearchProvider must define a non-empty name.")
            validated_providers.append(provider)

        self.providers: tuple[SearchProvider, ...] = tuple(validated_providers)
        self.provider_timeout_seconds: float = float(provider_timeout_seconds)
        self.max_results: int = max_results

    async def search(self, query: SearchQuery) -> SearchResponse:
        """Execute search providers sequentially and aggregate deduplicated results."""
        started_at = datetime.now(UTC)
        effective_limit = min(query.max_results, self.max_results)

        retained_results: list[SearchResult] = []
        seen_normalized_urls: set[str] = set()
        provider_statuses: list[ProviderSearchStatus] = []
        duplicate_count = 0
        rejected_count = 0
        limit_reached = False

        for provider in self.providers:
            if len(retained_results) >= effective_limit:
                limit_reached = True
                break

            provider_name = provider.name.strip()
            t0 = time.perf_counter()
            try:
                raw_items = await asyncio.wait_for(
                    provider.search(query),
                    timeout=self.provider_timeout_seconds,
                )
            except asyncio.CancelledError:
                raise
            except TimeoutError as exc:
                duration_ms = (time.perf_counter() - t0) * 1000.0
                provider_statuses.append(
                    ProviderSearchStatus(
                        provider=provider_name,
                        status="timeout",
                        results_count=0,
                        duration_ms=duration_ms,
                        error_type=type(exc).__name__,
                    )
                )
                continue
            except Exception as exc:
                duration_ms = (time.perf_counter() - t0) * 1000.0
                provider_statuses.append(
                    ProviderSearchStatus(
                        provider=provider_name,
                        status="failed",
                        results_count=0,
                        duration_ms=duration_ms,
                        error_type=type(exc).__name__,
                    )
                )
                continue

            duration_ms = (time.perf_counter() - t0) * 1000.0
            valid_items: list[tuple[int, int, SearchResult]] = []
            for idx, raw_item in enumerate(raw_items):
                try:
                    validated_item = _validate_provider_item(raw_item)
                except (ValidationError, ValueError, TypeError):
                    rejected_count += 1
                    continue
                valid_items.append((validated_item.rank, idx, validated_item))

            valid_items.sort(key=lambda entry: (entry[0], entry[1]))

            retained_for_provider = 0
            for _, _, item in valid_items:
                if item.normalized_url in seen_normalized_urls:
                    duplicate_count += 1
                    continue
                if len(retained_results) >= effective_limit:
                    limit_reached = True
                    break

                seen_normalized_urls.add(item.normalized_url)
                retained_results.append(item)
                retained_for_provider += 1

            provider_statuses.append(
                ProviderSearchStatus(
                    provider=provider_name,
                    status="success",
                    results_count=retained_for_provider,
                    duration_ms=duration_ms,
                    error_type=None,
                )
            )

        if len(retained_results) >= effective_limit:
            limit_reached = True

        finished_at = datetime.now(UTC)
        return SearchResponse(
            query=query,
            results=retained_results,
            provider_statuses=provider_statuses,
            total_results=len(retained_results),
            duplicate_count=duplicate_count,
            rejected_count=rejected_count,
            limit_reached=limit_reached,
            started_at=started_at,
            finished_at=finished_at,
        )
