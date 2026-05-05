import json
from pathlib import Path

import httpx

from contexts.builder import build_address_mentions
from crawler.site import crawl_site
from datasets.crawl_fixture import (
    DEFAULT_CRAWL_FIXTURE_MANIFEST_NAME,
    generate_large_crawl_fixture,
)
from labeling import label_address_mentions


def test_generate_large_crawl_fixture_writes_site_and_manifest(tmp_path: Path) -> None:
    summary = generate_large_crawl_fixture(output_dir=tmp_path, page_count=8)

    manifest_path = tmp_path / DEFAULT_CRAWL_FIXTURE_MANIFEST_NAME
    index_path = tmp_path / "index.html"
    pages_dir = tmp_path / "pages"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert summary["page_count"] == 8
    assert manifest["expected"]["fetched_pages"] == 9
    assert manifest["expected"]["rejected_urls"] == 27
    assert index_path.exists()
    assert pages_dir.exists()
    assert len(list(pages_dir.glob("*.html"))) == 8


def test_generated_large_crawl_fixture_is_crawlable_end_to_end(tmp_path: Path) -> None:
    generate_large_crawl_fixture(output_dir=tmp_path, page_count=8)
    manifest = json.loads(
        (tmp_path / DEFAULT_CRAWL_FIXTURE_MANIFEST_NAME).read_text(encoding="utf-8")
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host != "fixture-large.example":
            raise AssertionError(f"Unexpected host fetched: {request.url.host}")

        if request.url.path == "/index.html":
            path = tmp_path / "index.html"
        elif request.url.path.startswith("/pages/"):
            path = tmp_path / request.url.path.lstrip("/")
        else:
            raise AssertionError(f"Unexpected URL fetched: {request.url}")

        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=path.read_text(encoding="utf-8"),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = crawl_site(
        [manifest["seed_url"]],
        max_pages=manifest["max_pages"],
        max_depth=manifest["max_depth"],
        allow_domains=manifest["allow_domains"],
        client=client,
    )

    labels = {}
    total_mentions = 0
    pages_with_mentions = 0
    for page in result.pages:
        mentions = build_address_mentions(
            content=page.content,
            source_url=page.url,
            source_type=page.source_type,
        )
        label_results = label_address_mentions(mentions)
        if mentions:
            pages_with_mentions += 1
        total_mentions += len(mentions)
        for label_result in label_results:
            labels[label_result.label] = labels.get(label_result.label, 0) + 1

    assert len(result.pages) == manifest["expected"]["fetched_pages"]
    assert result.discovered_urls == manifest["expected"]["discovered_urls"]
    assert result.duplicate_urls_skipped == manifest["expected"]["duplicate_urls_skipped"]
    assert len(result.rejections) == manifest["expected"]["rejected_urls"]
    assert pages_with_mentions == manifest["expected"]["pages_with_mentions"]
    assert total_mentions == manifest["expected"]["total_mentions"]
    assert labels == manifest["expected"]["labels_distribution"]
