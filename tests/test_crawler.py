from pathlib import Path

import httpx

from contexts.builder import build_address_mentions
from crawler.discovery import (
    discover_seed_urls,
    load_source_registry,
    validate_source_registry,
)
from crawler.fetcher import fetch_open_pages
from crawler.site import crawl_site, extract_html_links
from labeling import label_address_mentions


def test_fetch_open_pages_keeps_html_and_text_and_reports_unsupported_content() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/html":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="<title>Alert</title><p>Wallet 0x1111111111111111111111111111111111111111</p>",
            )
        if request.url.path == "/text":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                text="Plain text wallet 1BoatSLRHtKNngkdXEeobR76b53LETtpyT",
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            text='{"ignored": true}',
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))

    pages, failures = fetch_open_pages(
        [
            "https://example.org/html",
            "https://example.org/text",
            "https://example.org/json",
        ],
        client=client,
    )

    assert [page.source_type for page in pages] == ["html", "text"]
    assert failures[0].error.startswith("Unsupported content type:")


def test_fetch_open_pages_reports_http_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/missing":
            return httpx.Response(404, text="Not found")
        raise httpx.ConnectError("connection failed", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))

    pages, failures = fetch_open_pages(
        [
            "https://example.org/missing",
            "https://example.org/error",
        ],
        client=client,
    )

    assert pages == []
    assert failures[0].status_code == 404
    assert failures[0].error == "HTTP 404"
    assert "connection failed" in failures[1].error


def test_load_source_registry_accepts_sources_wrapper(tmp_path: Path) -> None:
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(
        '{"sources":[{"name":"Example feed","kind":"rss","url":"https://example.org/feed.xml","allow_domains":["example.org"],"enabled":true}]}',
        encoding="utf-8",
    )

    sources = load_source_registry(registry_file)

    assert len(sources) == 1
    assert sources[0].name == "Example feed"
    assert sources[0].kind == "rss"
    assert sources[0].allow_domains == ["example.org"]


def test_discover_seed_urls_reads_rss_and_filters_domains() -> None:
    feed_xml = """
    <rss version="2.0">
      <channel>
        <item><link>https://allowed.example/post-1</link></item>
        <item><link>https://blocked.example/post-2</link></item>
        <item><link>ftp://allowed.example/file</link></item>
        <item><link>https://allowed.example/post-1</link></item>
      </channel>
    </rss>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/rss+xml"},
            text=feed_xml,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    registry = load_source_registry_from_json(
        '[{"name":"Allowed feed","kind":"rss","url":"https://feeds.example/rss.xml","allow_domains":["allowed.example"],"enabled":true}]'
    )

    discovered, failures = discover_seed_urls(registry, client=client)

    assert failures == []
    assert [seed.discovered_url for seed in discovered] == ["https://allowed.example/post-1"]


def test_discover_seed_urls_reads_atom_entries() -> None:
    atom_xml = """
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry><link href="https://news.example/post-1" rel="alternate" /></entry>
      <entry><link href="https://news.example/post-2" /></entry>
    </feed>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/atom+xml"},
            text=atom_xml,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    registry = load_source_registry_from_json(
        '[{"name":"Atom feed","kind":"rss","url":"https://feeds.example/atom.xml","enabled":true}]'
    )

    discovered, failures = discover_seed_urls(registry, client=client)

    assert failures == []
    assert [seed.discovered_url for seed in discovered] == [
        "https://news.example/post-1",
        "https://news.example/post-2",
    ]


def test_discover_seed_urls_reports_fetch_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="Not found")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    registry = load_source_registry_from_json(
        '[{"name":"Broken feed","kind":"rss","url":"https://feeds.example/missing.xml","enabled":true}]'
    )

    discovered, failures = discover_seed_urls(registry, client=client)

    assert discovered == []
    assert failures[0].status_code == 404
    assert failures[0].error == "HTTP 404"


def test_example_source_registry_is_valid_and_disabled_by_default() -> None:
    registry = load_source_registry(Path("crawler/source_registry.example.json"))

    assert len(registry) == 2
    assert all(source.enabled is False for source in registry)
    assert all(source.kind == "rss" for source in registry)


def test_validate_source_registry_reports_warnings_for_example_template() -> None:
    registry = load_source_registry(Path("crawler/source_registry.example.json"))

    validation = validate_source_registry(registry)

    assert validation.valid is True
    assert validation.total_sources == 2
    assert validation.enabled_sources == 0
    assert validation.errors == []
    assert validation.warnings == []


def test_validate_source_registry_reports_structural_errors() -> None:
    registry = load_source_registry_from_json(
        """
        [
          {
            "name": "Broken source",
            "kind": "json",
            "url": "ftp://example.org/feed",
            "allow_domains": ["bad domain", ""],
            "enabled": true
          }
        ]
        """
    )

    validation = validate_source_registry(registry)

    assert validation.valid is False
    assert validation.total_sources == 1
    assert validation.enabled_sources == 1
    messages = [issue.message for issue in validation.errors]
    assert "Unsupported source kind: json" in messages
    assert "Unsupported source URL scheme: ftp" in messages
    assert "allow_domains contains an empty value" in messages


def test_extract_html_links_normalizes_relative_and_absolute_urls() -> None:
    html = """
    <html>
      <body>
        <a href="/post-1#comments">Post 1</a>
        <a href="https://example.org/post-2">Post 2</a>
        <a href="mailto:test@example.org">Mail</a>
        <a href="/post-1">Duplicate</a>
      </body>
    </html>
    """

    links = extract_html_links(html, base_url="https://example.org/start")

    assert links == [
        "https://example.org/post-1",
        "https://example.org/post-2",
    ]


def test_crawl_site_recursively_fetches_same_domain_pages_and_rejects_off_domain_links() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text="""
                <html><body>
                  <a href="/post-1">post</a>
                  <a href="/start#again">dup</a>
                  <a href="/archive/report.pdf">pdf</a>
                  <a href="https://blocked.example/outside">outside</a>
                </body></html>
                """,
            )
        if request.url.path == "/post-1":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            )
        raise AssertionError(f"Unexpected URL fetched: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))

    result = crawl_site(
        ["https://example.org/start"],
        max_pages=5,
        max_depth=1,
        allow_domains=["example.org"],
        client=client,
    )

    assert [page.url for page in result.pages] == [
        "https://example.org/start",
        "https://example.org/post-1",
    ]
    assert result.failures == []
    assert result.discovered_urls == 3
    assert result.duplicate_urls_skipped == 1
    assert [rejection.reason for rejection in result.rejections] == [
        "Blocked non-HTML resource extension: .pdf",
        "Domain `blocked.example` is not in the crawl allowlist",
    ]


def test_crawl_fixture_pack_supports_recursive_end_to_end_validation() -> None:
    fixture_dir = Path("datasets/demo/crawl_fixture")
    manifest = load_json(Path("datasets/demo/crawl_fixture_manifest.json"))
    pages_by_path = {
        "/index.html": (fixture_dir / "index.html").read_text(encoding="utf-8"),
        "/scam-report.html": (fixture_dir / "scam-report.html").read_text(encoding="utf-8"),
        "/donation.html": (fixture_dir / "donation.html").read_text(encoding="utf-8"),
        "/empty.html": (fixture_dir / "empty.html").read_text(encoding="utf-8"),
        "/broken.html": (fixture_dir / "broken.html").read_text(encoding="utf-8"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path in pages_by_path:
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=pages_by_path[request.url.path],
            )
        raise AssertionError(f"Unexpected URL fetched: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))

    result = crawl_site(
        [manifest["seed_url"]],
        max_pages=10,
        max_depth=manifest["max_depth"],
        allow_domains=manifest["allow_domains"],
        client=client,
    )

    all_labels: list[str] = []
    total_mentions = 0
    pages_with_mentions = 0
    for page in result.pages:
        mentions = build_address_mentions(
            content=page.content,
            source_url=page.url,
            source_type=page.source_type,
        )
        if mentions:
            pages_with_mentions += 1
        total_mentions += len(mentions)
        all_labels.extend(label.label for label in label_address_mentions(mentions))

    assert len(result.pages) == manifest["expected"]["fetched_pages"]
    assert result.duplicate_urls_skipped == manifest["expected"]["duplicate_urls_skipped"]
    assert pages_with_mentions == manifest["expected"]["pages_with_mentions"]
    assert total_mentions == manifest["expected"]["total_mentions"]
    assert sorted(rejection.reason for rejection in result.rejections) == sorted(
        manifest["expected"]["rejected_reasons"]
    )
    assert sorted(all_labels) == sorted(
        [
            "scam",
            "donation",
            "sanctions",
        ]
    )


def load_source_registry_from_json(payload: str):
    path = Path("dummy_registry.json")
    path.write_text(payload, encoding="utf-8")
    try:
        return load_source_registry(path)
    finally:
        path.unlink(missing_ok=True)


def load_json(path: Path) -> dict[str, object]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))
