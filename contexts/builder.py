"""Build mention contexts for extracted cryptocurrency addresses."""

from __future__ import annotations

import re
from html import unescape
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict

from extractors import ExtractedAddress, extract_addresses

SourceType = Literal["text", "html"]

TITLE_RE = re.compile(r"<title[^>]*>(?P<title>.*?)</title>", re.IGNORECASE | re.DOTALL)
SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")


class AddressMention(BaseModel):
    """Structured mention context for one extracted address."""

    model_config = ConfigDict(frozen=True)

    address: str
    normalized_address: str
    network: str
    source_url: str
    domain: str | None
    page_title: str | None
    source_type: SourceType
    evidence_text: str
    start: int
    end: int


def build_address_mentions(
    content: str,
    source_url: str,
    source_type: SourceType | None = None,
    evidence_window: int = 120,
) -> list[AddressMention]:
    """Build mention-level contexts from text or HTML content."""

    inferred_source_type = source_type or infer_source_type(content)
    page_title = extract_title(content) if inferred_source_type == "html" else None
    normalized_text = (
        html_to_text(content)
        if inferred_source_type == "html"
        else normalize_text(content)
    )
    domain = extract_domain(source_url)

    mentions: list[AddressMention] = []
    for match in extract_addresses(normalized_text):
        mentions.append(
            AddressMention(
                address=match.value,
                normalized_address=match.normalized_value,
                network=match.network,
                source_url=source_url,
                domain=domain,
                page_title=page_title,
                source_type=inferred_source_type,
                evidence_text=build_evidence_text(
                    text=normalized_text,
                    extracted_address=match,
                    evidence_window=evidence_window,
                ),
                start=match.start,
                end=match.end,
            )
        )
    return mentions


def infer_source_type(content: str) -> SourceType:
    """Infer whether the provided content looks like HTML or plain text."""

    if re.search(r"<html\b|<body\b|<p\b|<div\b|<title\b", content, re.IGNORECASE):
        return "html"
    return "text"


def extract_title(html: str) -> str | None:
    """Extract and normalize the title from HTML content."""

    match = TITLE_RE.search(html)
    if not match:
        return None
    title = TAG_RE.sub(" ", match.group("title"))
    return normalize_text(unescape(title)) or None


def extract_domain(source_url: str) -> str | None:
    """Extract the normalized hostname from a URL."""

    parsed = urlparse(source_url)
    return parsed.hostname.lower() if parsed.hostname else None


def html_to_text(html: str) -> str:
    """Convert a small HTML fragment into normalized plain text."""

    without_scripts = SCRIPT_STYLE_RE.sub(" ", html)
    without_tags = TAG_RE.sub(" ", without_scripts)
    return normalize_text(unescape(without_tags))


def normalize_text(text: str) -> str:
    """Collapse whitespace for stable extraction and evidence windows."""

    return WHITESPACE_RE.sub(" ", text).strip()


def build_evidence_text(
    text: str,
    extracted_address: ExtractedAddress,
    evidence_window: int = 120,
) -> str:
    """Build a short text window around an extracted address."""

    start = max(0, extracted_address.start - evidence_window)
    end = min(len(text), extracted_address.end + evidence_window)
    evidence = text[start:end].strip()
    if start > 0:
        evidence = f"...{evidence}"
    if end < len(text):
        evidence = f"{evidence}..."
    return evidence
