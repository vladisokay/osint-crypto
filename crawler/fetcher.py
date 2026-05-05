"""Minimal fetcher for open web pages used by the thesis MVP."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
from pydantic import BaseModel, ConfigDict

from contexts.builder import SourceType

DEFAULT_USER_AGENT = "osint-crypto-labeling/0.1 (+research prototype)"


class FetchedPage(BaseModel):
    """A successfully fetched page suitable for downstream processing."""

    model_config = ConfigDict(frozen=True)

    url: str
    status_code: int
    content_type: str
    source_type: SourceType
    content: str
    fetched_at: datetime


class FetchFailure(BaseModel):
    """A failed fetch attempt or unsupported response."""

    model_config = ConfigDict(frozen=True)

    url: str
    error: str
    status_code: int | None = None


def fetch_open_pages(
    urls: list[str],
    *,
    timeout: float = 10.0,
    client: httpx.Client | None = None,
) -> tuple[list[FetchedPage], list[FetchFailure]]:
    """Fetch a list of open URLs and keep only HTML/text responses."""

    owns_client = client is None
    if client is None:
        client = httpx.Client(
            follow_redirects=True,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=timeout,
        )

    pages: list[FetchedPage] = []
    failures: list[FetchFailure] = []
    try:
        for url in urls:
            try:
                response = client.get(url)
                if response.status_code >= 400:
                    failures.append(
                        FetchFailure(
                            url=url,
                            error=f"HTTP {response.status_code}",
                            status_code=response.status_code,
                        )
                    )
                    continue

                content_type = response.headers.get("content-type", "").lower()
                source_type = _infer_response_type(content_type)
                if source_type is None:
                    failures.append(
                        FetchFailure(
                            url=url,
                            error=f"Unsupported content type: {content_type or 'unknown'}",
                            status_code=response.status_code,
                        )
                    )
                    continue

                pages.append(
                    FetchedPage(
                        url=str(response.url),
                        status_code=response.status_code,
                        content_type=content_type,
                        source_type=source_type,
                        content=response.text,
                        fetched_at=datetime.now(UTC),
                    )
                )
            except httpx.HTTPError as error:
                failures.append(FetchFailure(url=url, error=str(error)))
    finally:
        if owns_client:
            client.close()

    return pages, failures


def _infer_response_type(content_type: str) -> SourceType | None:
    if "text/html" in content_type:
        return "html"
    if "text/plain" in content_type:
        return "text"
    return None
