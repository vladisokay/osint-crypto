"""Utilities for extracting cryptocurrency addresses from plain text."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

Network = Literal["BTC", "ETH"]

ETH_ADDRESS_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<value>0x[a-fA-F0-9]{40})(?![A-Za-z0-9])"
)

BTC_LEGACY_ADDRESS_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<value>[13][a-km-zA-HJ-NP-Z1-9]{25,34})(?![A-Za-z0-9])"
)

BTC_BECH32_ADDRESS_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<value>(?:bc1)[ac-hj-np-z02-9]{11,71})(?![A-Za-z0-9])",
    re.IGNORECASE,
)


class ExtractedAddress(BaseModel):
    """One extracted cryptocurrency address mention."""

    model_config = ConfigDict(frozen=True)

    value: str
    normalized_value: str
    network: Network
    start: int
    end: int


def normalize_address(value: str, network: Network) -> str:
    """Apply minimal normalization without doing expensive validation."""

    normalized = value.strip()
    if network == "ETH":
        return normalized.lower()
    if normalized[:3].lower() == "bc1":
        return normalized.lower()
    return normalized


def detect_network(value: str) -> Network | None:
    """Infer the network from the address shape."""

    if ETH_ADDRESS_RE.fullmatch(value):
        return "ETH"
    if BTC_LEGACY_ADDRESS_RE.fullmatch(value) or BTC_BECH32_ADDRESS_RE.fullmatch(value):
        return "BTC"
    return None


def extract_eth_addresses(text: str) -> list[ExtractedAddress]:
    """Extract Ethereum addresses from free text."""

    return _extract_with_pattern(text=text, pattern=ETH_ADDRESS_RE, network="ETH")


def extract_btc_addresses(text: str) -> list[ExtractedAddress]:
    """Extract Bitcoin addresses from free text."""

    matches = _extract_with_pattern(
        text=text,
        pattern=BTC_LEGACY_ADDRESS_RE,
        network="BTC",
    )
    matches.extend(
        _extract_with_pattern(
            text=text,
            pattern=BTC_BECH32_ADDRESS_RE,
            network="BTC",
        )
    )
    return sorted(matches, key=lambda item: item.start)


def extract_addresses(text: str) -> list[ExtractedAddress]:
    """Extract supported cryptocurrency addresses from free text."""

    matches = extract_eth_addresses(text)
    matches.extend(extract_btc_addresses(text))
    return sorted(matches, key=lambda item: item.start)


def _extract_with_pattern(
    text: str,
    pattern: re.Pattern[str],
    network: Network,
) -> list[ExtractedAddress]:
    matches: list[ExtractedAddress] = []
    for match in pattern.finditer(text):
        value = match.group("value")
        matches.append(
            ExtractedAddress(
                value=value,
                normalized_value=normalize_address(value=value, network=network),
                network=network,
                start=match.start("value"),
                end=match.end("value"),
            )
        )
    return matches

