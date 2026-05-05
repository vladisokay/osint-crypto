from contexts.builder import build_address_mentions


def test_build_address_mentions_from_plain_text() -> None:
    source_url = "https://example.org/report/incident"
    text = (
        "Investigators reported wallet 0x1111111111111111111111111111111111111111 "
        "in a phishing campaign targeting exchange users."
    )

    mentions = build_address_mentions(content=text, source_url=source_url)

    assert len(mentions) == 1
    mention = mentions[0]
    assert mention.address == "0x1111111111111111111111111111111111111111"
    assert mention.normalized_address == "0x1111111111111111111111111111111111111111"
    assert mention.network == "ETH"
    assert mention.source_type == "text"
    assert mention.domain == "example.org"
    assert mention.page_title is None
    assert "phishing campaign" in mention.evidence_text


def test_build_address_mentions_from_html_extracts_title_and_domain() -> None:
    source_url = "https://alerts.example.com/post/1"
    html = """
    <html>
      <head>
        <title>Wallet Exposure Alert</title>
      </head>
      <body>
        <p>Victims were asked to send funds to
        bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080 after the compromise.</p>
      </body>
    </html>
    """

    mentions = build_address_mentions(content=html, source_url=source_url)

    assert len(mentions) == 1
    mention = mentions[0]
    assert mention.network == "BTC"
    assert mention.source_type == "html"
    assert mention.page_title == "Wallet Exposure Alert"
    assert mention.domain == "alerts.example.com"
    assert "Victims were asked to send funds" in mention.evidence_text
    assert (
        mention.address == "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080"
    )


def test_build_address_mentions_returns_multiple_matches_in_order() -> None:
    source_url = "https://example.net/thread"
    text = (
        "First address 1BoatSLRHtKNngkdXEeobR76b53LETtpyT. "
        "Second address 0x2222222222222222222222222222222222222222."
    )

    mentions = build_address_mentions(content=text, source_url=source_url)

    assert [mention.network for mention in mentions] == ["BTC", "ETH"]
    assert mentions[0].start < mentions[1].start


def test_html_source_type_can_be_forced_for_fragment_without_html_tag() -> None:
    source_url = "https://fragment.example/path"
    html_fragment = (
        "<title>Fragment title</title><p>Donation wallet: "
        "0x3333333333333333333333333333333333333333</p>"
    )

    mentions = build_address_mentions(
        content=html_fragment,
        source_url=source_url,
        source_type="html",
    )

    assert len(mentions) == 1
    assert mentions[0].page_title == "Fragment title"
    assert mentions[0].source_type == "html"

