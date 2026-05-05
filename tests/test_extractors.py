from extractors.addresses import (
    detect_network,
    extract_addresses,
    extract_btc_addresses,
    extract_eth_addresses,
    normalize_address,
)


def test_extract_eth_address_and_normalize_to_lowercase() -> None:
    text = "Reported wallet: 0xAbCDEF1234567890abcdef1234567890ABCDEF12 in a phishing post."

    matches = extract_eth_addresses(text)

    assert len(matches) == 1
    assert matches[0].value == "0xAbCDEF1234567890abcdef1234567890ABCDEF12"
    assert matches[0].normalized_value == "0xabcdef1234567890abcdef1234567890abcdef12"
    assert matches[0].network == "ETH"
    assert matches[0].start == text.index("0xAbCDEF1234567890abcdef1234567890ABCDEF12")


def test_extract_btc_legacy_and_bech32_addresses() -> None:
    text = (
        "Deposit to 1BoatSLRHtKNngkdXEeobR76b53LETtpyT or "
        "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080."
    )

    matches = extract_btc_addresses(text)

    assert [match.value for match in matches] == [
        "1BoatSLRHtKNngkdXEeobR76b53LETtpyT",
        "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080",
    ]
    assert all(match.network == "BTC" for match in matches)


def test_extract_addresses_returns_matches_in_text_order() -> None:
    text = (
        "ETH first 0x1111111111111111111111111111111111111111 and then BTC "
        "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy."
    )

    matches = extract_addresses(text)

    assert [match.network for match in matches] == ["ETH", "BTC"]
    assert matches[0].start < matches[1].start


def test_invalid_candidates_are_not_extracted() -> None:
    text = (
        "Invalid ETH 0x1234 should be ignored. "
        "Invalid BTC 1BoatSLRHtKNngkdXEeobR76b53LETtp0 must also be ignored. "
        "Invalid bech32 bc1O508d6qejxtdg4y5r3zarvary0c5xw7kg should not match."
    )

    matches = extract_addresses(text)

    assert matches == []


def test_detect_network_returns_expected_values() -> None:
    assert detect_network("0x1111111111111111111111111111111111111111") == "ETH"
    assert detect_network("1BoatSLRHtKNngkdXEeobR76b53LETtpyT") == "BTC"
    assert detect_network("bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080") == "BTC"
    assert detect_network("not-an-address") is None


def test_normalize_address_preserves_btc_legacy_case_and_lowercases_bech32() -> None:
    assert normalize_address("1BoatSLRHtKNngkdXEeobR76b53LETtpyT", "BTC") == (
        "1BoatSLRHtKNngkdXEeobR76b53LETtpyT"
    )
    assert normalize_address("BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KYGt080", "BTC") == (
        "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080"
    )

