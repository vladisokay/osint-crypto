from contexts.builder import AddressMention
from labeling.rules import label_address_mention, label_address_mentions


def make_mention(
    evidence_text: str,
    *,
    page_title: str | None = None,
    domain: str | None = "example.org",
) -> AddressMention:
    return AddressMention(
        address="0x1111111111111111111111111111111111111111",
        normalized_address="0x1111111111111111111111111111111111111111",
        network="ETH",
        source_url="https://example.org/post",
        domain=domain,
        page_title=page_title,
        source_type="text",
        evidence_text=evidence_text,
        start=0,
        end=42,
    )


def test_scam_label_detects_phishing_keywords() -> None:
    mention = make_mention(
        "This wallet was linked to a phishing scam targeting exchange users."
    )

    result = label_address_mention(mention)

    assert result.label == "scam"
    assert result.confidence >= 0.88
    assert result.matched_keywords == ["scam", "phishing"]
    assert "Matched weak-label keywords" in result.explanation


def test_ransomware_label_has_priority_when_match_is_stronger() -> None:
    mention = make_mention(
        "The ransomware operators demanded payment and shared a decrypt portal.",
        page_title="Malware incident response",
    )

    result = label_address_mention(mention)

    assert result.label == "ransomware"
    assert result.matched_keywords == ["ransomware", "decrypt", "malware"]
    assert result.confidence >= 0.97


def test_sanctions_label_can_match_title_or_domain_context() -> None:
    mention = make_mention(
        "Address listed in a compliance report.",
        page_title="OFAC SDN update",
        domain="sanctions.example",
    )

    result = label_address_mention(mention)

    assert result.label == "sanctions"
    assert result.matched_keywords == ["ofac", "sdn"]


def test_exchange_label_detects_deposit_and_withdrawal_keywords() -> None:
    mention = make_mention(
        "Use this wallet only for deposit and withdrawal on the exchange."
    )

    result = label_address_mention(mention)

    assert result.label == "exchange"
    assert result.matched_keywords == ["exchange", "deposit", "withdrawal"]


def test_unknown_label_when_no_keywords_match() -> None:
    mention = make_mention("Observed this address in a generic blockchain discussion.")

    result = label_address_mention(mention)

    assert result.label == "unknown"
    assert result.confidence == 0.1
    assert result.matched_keywords == []


def test_label_address_mentions_labels_batch() -> None:
    mentions = [
        make_mention("Community fundraiser, donate to this address to support us."),
        make_mention("Weekly mining pool payout was sent to this wallet."),
        make_mention("Players can place a bet through this gambling portal."),
    ]

    results = label_address_mentions(mentions)

    assert [result.label for result in results] == ["donation", "mining", "gambling"]

