"""Recursive site crawling helpers for domain-scoped open-web traversal."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from crawler.fetcher import (
    DEFAULT_USER_AGENT,
    FetchedPage,
    FetchFailure,
    fetch_open_pages,
)

BLOCKED_PATH_SEGMENTS = (
    "/login",
    "/logout",
    "/signin",
    "/signup",
    "/register",
    "/account",
    "/settings",
    "/checkout",
    "/cart",
    "/auth",
)
BLOCKED_FILE_EXTENSIONS = (
    ".pdf",
    ".zip",
    ".gz",
    ".rar",
    ".7z",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".mp4",
    ".mp3",
    ".avi",
    ".mov",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
)


class CrawlPolicyRejection(BaseModel):
    """One URL rejected before fetch due to crawler policy."""

    model_config = ConfigDict(frozen=True)

    url: str
    reason: str
    depth: int
    discovered_from: str | None = None


class SiteCrawlResult(BaseModel):
    """Result of one recursive domain-scoped crawl run."""

    model_config = ConfigDict(frozen=True)

    seed_urls: list[str]
    allow_domains: list[str]
    max_depth: int
    max_pages: int
    discovered_urls: int
    duplicate_urls_skipped: int
    skipped_existing_urls: int
    pages: list[FetchedPage] = Field(default_factory=list)
    failures: list[FetchFailure] = Field(default_factory=list)
    rejections: list[CrawlPolicyRejection] = Field(default_factory=list)


class _AnchorHrefParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for name, value in attrs:
            if name.lower() == "href" and value:
                self.hrefs.append(value)


def crawl_site(
    seed_urls: list[str],
    *,
    max_pages: int = 20,
    max_depth: int = 1,
    allow_domains: list[str] | None = None,
    should_skip_url: Callable[[str], bool] | None = None,
    timeout: float = 10.0,
    client: httpx.Client | None = None,
) -> SiteCrawlResult:
    """Recursively crawl open pages within the allowed domain scope."""

    normalized_seeds = []
    for url in seed_urls:
        normalized = canonicalize_url(url)
        if normalized is not None:
            normalized_seeds.append(normalized)
    normalized_allow_domains = _normalize_allow_domains(
        allow_domains or _derive_allow_domains(normalized_seeds)
    )

    queue: deque[tuple[str, int, str | None]] = deque(
        (url, 0, None) for url in normalized_seeds
    )
    seen_urls = set(normalized_seeds)
    pages: list[FetchedPage] = []
    failures: list[FetchFailure] = []
    rejections: list[CrawlPolicyRejection] = []
    duplicate_urls_skipped = 0
    skipped_existing_urls = 0
    discovered_urls = 0
    fetch_attempts = 0

    owns_client = client is None
    if client is None:
        client = httpx.Client(
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=timeout,
        )

    try:
        while queue and fetch_attempts < max_pages:
            url, depth, discovered_from = queue.popleft()
            rejection_reason = evaluate_crawl_url(
                url,
                allow_domains=normalized_allow_domains,
            )
            if rejection_reason is not None:
                rejections.append(
                    CrawlPolicyRejection(
                        url=url,
                        reason=rejection_reason,
                        depth=depth,
                        discovered_from=discovered_from,
                    )
                )
                continue

            if should_skip_url is not None and should_skip_url(url):
                skipped_existing_urls += 1
                continue

            fetch_attempts += 1
            fetched_pages, fetch_failures = fetch_open_pages(
                [url],
                timeout=timeout,
                client=client,
            )
            pages.extend(fetched_pages)
            failures.extend(fetch_failures)

            if depth >= max_depth:
                continue

            for page in fetched_pages:
                if page.source_type != "html":
                    continue
                for discovered_url in extract_html_links(page.content, base_url=page.url):
                    if discovered_url in seen_urls:
                        duplicate_urls_skipped += 1
                        continue
                    seen_urls.add(discovered_url)
                    discovered_urls += 1
                    queue.append((discovered_url, depth + 1, page.url))
    finally:
        if owns_client:
            client.close()

    return SiteCrawlResult(
        seed_urls=normalized_seeds,
        allow_domains=normalized_allow_domains,
        max_depth=max_depth,
        max_pages=max_pages,
        discovered_urls=discovered_urls,
        duplicate_urls_skipped=duplicate_urls_skipped,
        skipped_existing_urls=skipped_existing_urls,
        pages=pages,
        failures=failures,
        rejections=rejections,
    )


def extract_html_links(html: str, *, base_url: str) -> list[str]:
    """Extract normalized absolute HTTP(S) links from HTML."""

    parser = _AnchorHrefParser()
    parser.feed(html)

    links: list[str] = []
    seen: set[str] = set()
    for href in parser.hrefs:
        normalized = normalize_discovered_url(href, base_url=base_url)
        if normalized is None or normalized in seen:
            continue
        seen.add(normalized)
        links.append(normalized)
    return links


def normalize_discovered_url(href: str, *, base_url: str) -> str | None:
    """Resolve one extracted link against the current page URL."""

    value = href.strip()
    if not value:
        return None
    resolved = urljoin(base_url, value)
    normalized, _fragment = urldefrag(resolved)
    return canonicalize_url(normalized)


def canonicalize_url(url: str) -> str | None:
    """Normalize a URL for queue deduplication."""

    parsed = urlsplit(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    hostname = parsed.hostname.lower() if parsed.hostname else None
    if hostname is None:
        return None

    netloc = hostname
    if parsed.port is not None and not (
        (parsed.scheme.lower() == "http" and parsed.port == 80)
        or (parsed.scheme.lower() == "https" and parsed.port == 443)
    ):
        netloc = f"{netloc}:{parsed.port}"

    path = parsed.path or "/"
    return urlunsplit(
        (
            parsed.scheme.lower(),
            netloc,
            path,
            parsed.query,
            "",
        )
    )


def evaluate_crawl_url(url: str, *, allow_domains: list[str]) -> str | None:
    """Return a policy rejection reason for a URL, if any."""

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return f"Unsupported URL scheme: {parsed.scheme or 'missing'}"

    hostname = parsed.hostname.lower() if parsed.hostname else None
    if hostname is None:
        return "URL does not contain a valid hostname"

    if allow_domains and not hostname_allowed(hostname, allow_domains):
        return f"Domain `{hostname}` is not in the crawl allowlist"

    normalized_path = (parsed.path or "/").lower()
    for blocked_segment in BLOCKED_PATH_SEGMENTS:
        if blocked_segment in normalized_path:
            return f"Blocked sensitive path pattern: {blocked_segment}"

    for extension in BLOCKED_FILE_EXTENSIONS:
        if normalized_path.endswith(extension):
            return f"Blocked non-HTML resource extension: {extension}"

    return None


def hostname_allowed(hostname: str, allow_domains: list[str]) -> bool:
    return any(
        hostname == allowed_domain or hostname.endswith(f".{allowed_domain}")
        for allowed_domain in allow_domains
    )


def _derive_allow_domains(seed_urls: list[str]) -> list[str]:
    domains: list[str] = []
    seen: set[str] = set()
    for url in seed_urls:
        parsed = urlsplit(url)
        hostname = parsed.hostname.lower() if parsed.hostname else None
        if hostname is None or hostname in seen:
            continue
        seen.add(hostname)
        domains.append(hostname)
    return domains


def _normalize_allow_domains(domains: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for domain in domains:
        value = domain.strip().lower()
        if not value or value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    return normalized
