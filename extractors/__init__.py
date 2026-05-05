"""Public exports for crypto-address extraction."""

from extractors.addresses import (
    ExtractedAddress,
    detect_network,
    extract_addresses,
    extract_btc_addresses,
    extract_eth_addresses,
    normalize_address,
)

__all__ = [
    "ExtractedAddress",
    "detect_network",
    "extract_addresses",
    "extract_btc_addresses",
    "extract_eth_addresses",
    "normalize_address",
]
