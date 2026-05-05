"""Seed URL discovery helpers for approved open sources."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

import httpx
from pydantic import BaseModel, ConfigDict, Field

from crawler.fetcher import DEFAULT_USER_AGENT, FetchFailure


class SourceRegistryEntry(BaseModel):
    """One approved source-discovery entry."""

    model_config = ConfigDict(frozen=True)

    name: str
    kind: str = "rss"
    url: str
    allow_domains: list[str] = Field(default_factory=list)
    enabled: bool = True


class DiscoveredSeed(BaseModel):
    """One discovered candidate URL from an approved source."""

    model_config = ConfigDict(frozen=True)

    source_name: str
    source_kind: str
    source_url: str
    discovered_url: str


class RegistryValidationIssue(BaseModel):
    """One structural or policy-oriented registry validation issue."""

    model_config = ConfigDict(frozen=True)

    level: str
    source_name: str | None = None
    field: str | None = None
    message: str


class RegistryValidationResult(BaseModel):
    """Validation result for an approved source registry."""

    model_config = ConfigDict(frozen=True)

    total_sources: int
    enabled_sources: int
    valid: bool
    errors: list[RegistryValidationIssue]
    warnings: list[RegistryValidationIssue]


def load_source_registry(path: Path) -> list[SourceRegistryEntry]:
    """Load approved source definitions from JSON."""

    payload = path.read_text(encoding="utf-8")
    raw = SourceRegistryEntry.model_validate_json
    try:
        data = __import__("json").loads(payload)
    except ValueError as error:
        msg = f"Invalid source registry JSON: {error}"
        raise ValueError(msg) from error

    if isinstance(data, dict):
        entries = data.get("sources", [])
    else:
        entries = data
    if not isinstance(entries, list):
        raise ValueError("Source registry must contain a list or a `sources` list.")

    return [raw(__import__("json").dumps(item)) for item in entries]


def discover_seed_urls(
    sources: list[SourceRegistryEntry],
    *,
    max_urls_per_source: int = 20,
    timeout: float = 10.0,
    client: httpx.Client | None = None,
) -> tuple[list[DiscoveredSeed], list[FetchFailure]]:
    """Discover seed URLs from approved source registry entries."""

    owns_client = client is None
    if client is None:
        client = httpx.Client(
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=timeout,
        )

    discovered: list[DiscoveredSeed] = []
    failures: list[FetchFailure] = []
    try:
        for source in sources:
            if not source.enabled:
                continue
            if source.kind != "rss":
                failures.append(
                    FetchFailure(
                        url=source.url,
                        error=f"Unsupported source kind: {source.kind}",
                    )
                )
                continue
            source_discovered, source_failures = _discover_rss_source(
                source,
                client=client,
                max_urls_per_source=max_urls_per_source,
            )
            discovered.extend(source_discovered)
            failures.extend(source_failures)
    finally:
        if owns_client:
            client.close()

    return discovered, failures


def validate_source_registry(
    sources: list[SourceRegistryEntry],
) -> RegistryValidationResult:
    """Validate source registry entries without performing network access."""

    errors: list[RegistryValidationIssue] = []
    warnings: list[RegistryValidationIssue] = []
    seen_names: set[str] = set()
    seen_urls: set[str] = set()

    for source in sources:
        parsed = urlparse(source.url)
        source_name = source.name

        if source.kind != "rss":
            errors.append(
                RegistryValidationIssue(
                    level="error",
                    source_name=source_name,
                    field="kind",
                    message=f"Unsupported source kind: {source.kind}",
                )
            )

        if parsed.scheme not in {"http", "https"}:
            errors.append(
                RegistryValidationIssue(
                    level="error",
                    source_name=source_name,
                    field="url",
                    message=f"Unsupported source URL scheme: {parsed.scheme or 'missing'}",
                )
            )

        if not parsed.hostname:
            errors.append(
                RegistryValidationIssue(
                    level="error",
                    source_name=source_name,
                    field="url",
                    message="Source URL does not contain a valid hostname",
                )
            )

        normalized_name = source.name.strip().lower()
        if normalized_name in seen_names:
            warnings.append(
                RegistryValidationIssue(
                    level="warning",
                    source_name=source_name,
                    field="name",
                    message="Duplicate source name detected",
                )
            )
        else:
            seen_names.add(normalized_name)

        normalized_url = source.url.strip().lower()
        if normalized_url in seen_urls:
            warnings.append(
                RegistryValidationIssue(
                    level="warning",
                    source_name=source_name,
                    field="url",
                    message="Duplicate source URL detected",
                )
            )
        else:
            seen_urls.add(normalized_url)

        if source.enabled and not source.allow_domains:
            warnings.append(
                RegistryValidationIssue(
                    level="warning",
                    source_name=source_name,
                    field="allow_domains",
                    message="Enabled source has no allow_domains restriction",
                )
            )

        for domain in source.allow_domains:
            normalized_domain = domain.strip().lower()
            if not normalized_domain:
                errors.append(
                    RegistryValidationIssue(
                        level="error",
                        source_name=source_name,
                        field="allow_domains",
                        message="allow_domains contains an empty value",
                    )
                )
                continue
            if "://" in normalized_domain or "/" in normalized_domain or " " in normalized_domain:
                errors.append(
                    RegistryValidationIssue(
                        level="error",
                        source_name=source_name,
                        field="allow_domains",
                        message=f"allow_domains contains an invalid hostname value: {domain}",
                    )
                )
            elif "." not in normalized_domain:
                warnings.append(
                    RegistryValidationIssue(
                        level="warning",
                        source_name=source_name,
                        field="allow_domains",
                        message=f"allow_domains may be too broad: {domain}",
                    )
                )

    if not sources:
        warnings.append(
            RegistryValidationIssue(
                level="warning",
                field="sources",
                message="Registry does not contain any source entries",
            )
        )

    return RegistryValidationResult(
        total_sources=len(sources),
        enabled_sources=sum(1 for source in sources if source.enabled),
        valid=not errors,
        errors=errors,
        warnings=warnings,
    )


def _discover_rss_source(
    source: SourceRegistryEntry,
    *,
    client: httpx.Client,
    max_urls_per_source: int,
) -> tuple[list[DiscoveredSeed], list[FetchFailure]]:
    try:
        response = client.get(source.url)
        if response.status_code >= 400:
            return [], [
                FetchFailure(
                    url=source.url,
                    error=f"HTTP {response.status_code}",
                    status_code=response.status_code,
                )
            ]
        links = _extract_feed_links(response.text)
    except (httpx.HTTPError, ET.ParseError) as error:
        return [], [FetchFailure(url=source.url, error=str(error))]

    approved_links: list[str] = []
    seen: set[str] = set()
    normalized_allow_domains = [
        domain.strip().lower()
        for domain in source.allow_domains
        if domain.strip()
    ]
    for link in links:
        parsed = urlparse(link)
        if parsed.scheme not in {"http", "https"}:
            continue
        hostname = parsed.hostname.lower() if parsed.hostname else None
        if hostname is None:
            continue
        if normalized_allow_domains and not _hostname_allowed(hostname, normalized_allow_domains):
            continue
        if link in seen:
            continue
        seen.add(link)
        approved_links.append(link)
        if len(approved_links) >= max_urls_per_source:
            break

    return [
        DiscoveredSeed(
            source_name=source.name,
            source_kind=source.kind,
            source_url=source.url,
            discovered_url=link,
        )
        for link in approved_links
    ], []


def _extract_feed_links(feed_text: str) -> list[str]:
    root = ET.fromstring(feed_text)
    links: list[str] = []

    for element in root.findall(".//item/link"):
        value = (element.text or "").strip()
        if value:
            links.append(value)

    atom_entry_path = ".//{http://www.w3.org/2005/Atom}entry/{http://www.w3.org/2005/Atom}link"
    for element in root.findall(atom_entry_path):
        href = element.attrib.get("href", "").strip()
        rel = element.attrib.get("rel", "alternate").strip()
        if href and rel in {"", "alternate"}:
            links.append(href)

    return links


def _hostname_allowed(hostname: str, allow_domains: list[str]) -> bool:
    return any(
        hostname == allowed or hostname.endswith(f".{allowed}")
        for allowed in allow_domains
    )
