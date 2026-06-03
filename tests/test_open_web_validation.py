import json
from pathlib import Path

from crawler.fetcher import FetchedPage, FetchFailure
from report.open_web_validation import (
    build_open_web_validation_markdown,
    build_open_web_validation_payload,
    generate_open_web_validation_report,
)


def test_build_open_web_validation_payload_handles_success_failure_and_rejection(
    monkeypatch,
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "open_web.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "id": "donation-page",
                    "url": "https://example.org/donate",
                    "expected_label": "donation",
                    "min_mentions": 1,
                },
                {
                    "id": "failed-page",
                    "url": "https://example.org/fail",
                    "expected_label": "sanctions",
                    "min_mentions": 1,
                },
                {
                    "id": "rejected-page",
                    "url": "ftp://example.org/file",
                    "expected_label": "donation",
                    "min_mentions": 1,
                },
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    def fake_fetch_open_pages(urls: list[str], **_kwargs):
        assert len(urls) == 1
        if urls[0] == "https://example.org/donate":
            return (
                [
                    FetchedPage.model_validate(
                        {
                            "url": "https://example.org/donate",
                            "status_code": 200,
                            "content_type": "text/plain",
                            "source_type": "text",
                            "content": (
                                "Donate with ETH to 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
                            ),
                            "fetched_at": "2026-05-05T00:00:00Z",
                        }
                    )
                ],
                [],
            )
        if urls[0] == "https://example.org/fail":
            return (
                [],
                [
                    FetchFailure.model_validate(
                        {
                            "url": urls[0],
                            "error": "HTTP 404",
                            "status_code": 404,
                        }
                    )
                ],
            )
        raise AssertionError(f"Unexpected URL: {urls[0]}")

    monkeypatch.setattr("report.open_web_validation.fetch_open_pages", fake_fetch_open_pages)

    payload = build_open_web_validation_payload(manifest_path=manifest_path, timeout=1.0)

    assert payload["total_targets"] == 3
    assert payload["matched_targets"] == 1
    assert payload["failed_targets"] == 1
    assert payload["rejected_targets"] == 1
    assert payload["labels_distribution"] == {"donation": 1}
    assert payload["domains_distribution"] == {"example.org": 2}


def test_generate_open_web_validation_report_writes_files(monkeypatch, tmp_path: Path) -> None:
    manifest_path = tmp_path / "open_web.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "id": "sanctions-page",
                    "url": "https://example.org/ofac",
                    "expected_label": "sanctions",
                    "min_mentions": 1,
                }
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    def fake_fetch_open_pages(urls: list[str], **_kwargs):
        return (
            [
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/ofac",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": (
                            "OFAC SDN address 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb."
                        ),
                        "fetched_at": "2026-05-05T00:00:00Z",
                    }
                )
            ],
            [],
        )

    monkeypatch.setattr("report.open_web_validation.fetch_open_pages", fake_fetch_open_pages)

    output_markdown = tmp_path / "open_web_validation.md"
    output_json = tmp_path / "open_web_validation.json"
    summary = generate_open_web_validation_report(
        manifest_path=manifest_path,
        output_markdown_path=output_markdown,
        output_json_path=output_json,
        timeout=1.0,
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    markdown = output_markdown.read_text(encoding="utf-8")

    assert summary["total_targets"] == 1
    assert summary["matched_targets"] == 1
    assert payload["results"][0]["matched"] is True
    assert "# Живая проверка на открытых страницах" in markdown
    assert "## Результаты по страницам" in markdown


def test_build_open_web_validation_markdown_contains_summary_and_notes() -> None:
    payload = {
        "manifest_path": "datasets/demo/open_web_validation_urls.json",
        "total_targets": 2,
        "matched_targets": 1,
        "failed_targets": 1,
        "rejected_targets": 0,
        "labels_distribution": {"donation": 1},
        "domains_distribution": {"example.org": 2},
        "results": [
            {
                "id": "one",
                "url": "https://example.org/one",
                "status": "ok",
                "expected_label": "donation",
                "total_mentions": 1,
                "matched": True,
            },
            {
                "id": "two",
                "url": "https://example.org/two",
                "status": "failed",
                "expected_label": "sanctions",
            },
        ],
    }

    markdown = build_open_web_validation_markdown(payload)

    assert "## Сводка" in markdown
    assert "## Распределение найденных меток" in markdown
    assert "## Примечания" in markdown
