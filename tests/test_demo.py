import json
from collections import Counter
from pathlib import Path

from typer.testing import CliRunner

import cli.main
from cli.main import app
from crawler.fetcher import FetchFailure

DEMO_DATASET = Path("datasets/demo/sample_contexts.jsonl")
runner = CliRunner()


def test_demo_dataset_covers_all_expected_labels_with_two_examples_each() -> None:
    records = [
        json.loads(line)
        for line in DEMO_DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    counts = Counter(record["expected_label"] for record in records)

    assert counts == {
        "scam": 2,
        "stolen": 2,
        "ransomware": 2,
        "sanctions": 2,
        "exchange": 2,
        "donation": 2,
        "mining": 2,
        "gambling": 2,
        "unknown": 2,
    }


def test_demo_command_scores_sample_dataset() -> None:
    result = runner.invoke(app, ["demo", "--dataset", str(DEMO_DATASET)])

    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["total_records"] == 18
    assert payload["matched_records"] == 18
    assert len(payload["records"]) == 18


def test_fixture_score_command_scores_sample_dataset() -> None:
    result = runner.invoke(app, ["fixture-score", "--dataset", str(DEMO_DATASET)])

    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["total_records"] == 18
    assert payload["matched_records"] == 18
    assert len(payload["records"]) == 18


def test_demo_pipeline_runs_combined_demo_flow(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("https://example.org/fail\n", encoding="utf-8")
    report_output = tmp_path / "demo_report.md"

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/fail"]
        return (
            [],
            [
                FetchFailure.model_validate(
                    {
                        "url": "https://example.org/fail",
                        "error": "HTTP 404",
                        "status_code": 404,
                    }
                )
            ],
        )

    def fake_generate_report(*, output_path: Path, demo_dataset_path: Path, **_: object):
        output_path.write_text("# demo report\n", encoding="utf-8")
        return {
            "output_path": str(output_path),
            "scope": "demo_dataset",
            "total_fetch_attempts": 0,
            "successful_fetches": 0,
            "failed_fetches": 0,
            "policy_rejections": 0,
            "total_pages": 18,
            "pages_with_mentions": 18,
            "total_contexts": 18,
            "unique_addresses": 18,
            "unique_sources": 18,
            "examples_written": 5,
            "dataset": str(demo_dataset_path),
        }

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)
    monkeypatch.setattr(cli.main, "generate_report", fake_generate_report)

    result = runner.invoke(
        app,
        [
            "demo-pipeline",
            "--dataset",
            str(DEMO_DATASET),
            "--urls-file",
            str(urls_file),
            "--report-output",
            str(report_output),
        ],
    )

    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["demo"]["total_records"] == 18
    assert payload["crawl_summary"]["requested_urls"] == 1
    assert payload["crawl_summary"]["failed_urls"] == 1
    assert payload["crawl_summary"]["failure_rate"] == 1.0
    assert payload["report"]["output_path"] == str(report_output)
    assert report_output.exists()


def test_pipeline_check_runs_combined_fixture_flow(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("https://example.org/fail\n", encoding="utf-8")
    report_output = tmp_path / "pipeline_report.md"

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/fail"]
        return (
            [],
            [
                FetchFailure.model_validate(
                    {
                        "url": "https://example.org/fail",
                        "error": "HTTP 404",
                        "status_code": 404,
                    }
                )
            ],
        )

    def fake_generate_report(*, output_path: Path, demo_dataset_path: Path, **_: object):
        output_path.write_text("# pipeline report\n", encoding="utf-8")
        return {
            "output_path": str(output_path),
            "scope": "demo_dataset",
            "total_fetch_attempts": 0,
            "successful_fetches": 0,
            "failed_fetches": 0,
            "policy_rejections": 0,
            "total_pages": 18,
            "pages_with_mentions": 18,
            "total_contexts": 18,
            "unique_addresses": 18,
            "unique_sources": 18,
            "examples_written": 5,
            "dataset": str(demo_dataset_path),
        }

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)
    monkeypatch.setattr(cli.main, "generate_report", fake_generate_report)

    result = runner.invoke(
        app,
        [
            "pipeline-check",
            "--dataset",
            str(DEMO_DATASET),
            "--urls-file",
            str(urls_file),
            "--report-output",
            str(report_output),
        ],
    )

    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["fixture_score"]["total_records"] == 18
    assert payload["crawl_summary"]["requested_urls"] == 1
    assert payload["crawl_summary"]["failed_urls"] == 1
    assert payload["crawl_summary"]["failure_rate"] == 1.0
    assert payload["report"]["output_path"] == str(report_output)
    assert report_output.exists()
