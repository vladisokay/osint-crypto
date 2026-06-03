import json
from pathlib import Path

from alembic.config import Config
from typer.testing import CliRunner

import cli.main
from alembic import command
from cli.main import app
from contexts.builder import build_address_mentions
from crawler import DiscoveredSeed
from crawler.fetcher import FetchedPage, FetchFailure
from crawler.site import CrawlPolicyRejection, SiteCrawlResult
from labeling import label_address_mentions
from storage import StorageService
from storage.models import FetchAttempt, Page

runner = CliRunner()


def upgrade_database(database_url: str) -> None:
    config = Config("alembic.ini")
    config.set_main_option("script_location", str(Path("alembic").resolve()))
    config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(config, "head")


def test_cli_help_lists_main_commands() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "extract" in result.stdout
    assert "label" in result.stdout
    assert "score" in result.stdout
    assert "postgres-check" in result.stdout
    assert "postgres-live-check" in result.stdout
    assert "report-smoke" in result.stdout
    assert "discover-seeds" in result.stdout
    assert "registry-validate" in result.stdout
    assert "discover-ingest" in result.stdout
    assert "crawl-site" in result.stdout
    assert "storage-clear" in result.stdout
    assert "storage-check" in result.stdout
    assert "storage-summary" in result.stdout
    assert "storage-breakdown" in result.stdout
    assert "crawl-runs" in result.stdout
    assert "crawl-run-show" in result.stdout
    assert "crawl-run-pages" in result.stdout
    assert "crawl-run-trace" in result.stdout
    assert "crawl-run-evidence" in result.stdout
    assert "crawl-run-export" in result.stdout
    assert "crawl-run-artifact" in result.stdout
    assert "benchmark" in result.stdout
    assert "validation-summary" in result.stdout
    assert "validation-pack" in result.stdout
    assert "validation-workflow" in result.stdout
    assert "generate-large-datasets" in result.stdout
    assert "generate-large-crawl-fixture" in result.stdout
    assert "open-web-validate" in result.stdout
    assert "open-web-validate-large" in result.stdout
    assert "storage-smoke" in result.stdout
    assert "api-smoke" in result.stdout


def test_benchmark_command_writes_artifacts(tmp_path: Path) -> None:
    output_json = tmp_path / "benchmark_report.json"
    output_markdown = tmp_path / "benchmark_report.md"
    output_thesis_metrics = tmp_path / "thesis_metrics.md"
    output_defense_metrics = tmp_path / "defense_metrics.md"

    result = runner.invoke(
        app,
        [
            "benchmark",
            "--output-json",
            str(output_json),
            "--output-markdown",
            str(output_markdown),
            "--output-thesis-metrics",
            str(output_thesis_metrics),
            "--output-defense-metrics",
            str(output_defense_metrics),
            "--score-iterations",
            "2",
            "--metrics-iterations",
            "1",
            "--prediction-repetitions",
            "2",
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["output_json_path"] == str(output_json)
    assert payload["output_markdown_path"] == str(output_markdown)
    assert payload["output_thesis_metrics_path"] == str(output_thesis_metrics)
    assert payload["output_defense_metrics_path"] == str(output_defense_metrics)
    assert payload["baseline_model_accuracy"] >= 0
    assert payload["baseline_model_macro_f1"] >= 0
    assert payload["pipeline_full_avg_ms"] >= 0
    assert payload["api_score_avg_ms"] >= 0
    assert payload["crawl_processing_avg_ms"] >= 0
    assert payload["storage_persist_score_avg_ms"] >= 0
    assert output_json.exists()
    assert output_markdown.exists()
    assert output_thesis_metrics.exists()
    assert output_defense_metrics.exists()


def test_validation_summary_command_writes_artifacts(tmp_path: Path) -> None:
    output_markdown = tmp_path / "validation_dataset_summary.md"
    output_json = tmp_path / "validation_dataset_summary.json"

    result = runner.invoke(
        app,
        [
            "validation-summary",
            "--output-markdown",
            str(output_markdown),
            "--output-json",
            str(output_json),
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["output_markdown_path"] == str(output_markdown)
    assert payload["output_json_path"] == str(output_json)
    assert payload["total_datasets"] >= 3
    assert payload["total_records"] >= 50
    assert payload["zero_mention_cases"] >= 3
    assert output_markdown.exists()
    assert output_json.exists()


def test_validation_workflow_command_writes_full_bundle(tmp_path: Path) -> None:
    output_dir = tmp_path / "validation_workflow"

    result = runner.invoke(
        app,
        [
            "validation-workflow",
            "--output-dir",
            str(output_dir),
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["output_dir"] == str(output_dir)
    assert (output_dir / "validation_dataset_summary.md").exists()
    assert (output_dir / "validation_dataset_summary.json").exists()
    assert (output_dir / "benchmark_report.json").exists()
    assert (output_dir / "benchmark_report.md").exists()
    assert (output_dir / "thesis_metrics.md").exists()
    assert (output_dir / "defense_metrics.md").exists()
    assert (output_dir / "validation_pack.md").exists()
    assert (output_dir / "validation_pack.json").exists()


def test_open_web_validate_command_writes_artifacts(monkeypatch, tmp_path: Path) -> None:
    output_markdown = tmp_path / "open_web_validation.md"
    output_json = tmp_path / "open_web_validation.json"

    monkeypatch.setattr(
        cli.main,
        "generate_open_web_validation_report",
        lambda **_kwargs: {
            "output_markdown_path": str(output_markdown),
            "output_json_path": str(output_json),
            "total_targets": 2,
            "matched_targets": 2,
            "failed_targets": 0,
            "rejected_targets": 0,
        },
    )

    result = runner.invoke(
        app,
        [
            "open-web-validate",
            "--output-markdown",
            str(output_markdown),
            "--output-json",
            str(output_json),
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["output_markdown_path"] == str(output_markdown)
    assert payload["output_json_path"] == str(output_json)
    assert payload["matched_targets"] == 2


def test_open_web_validate_large_command_writes_artifacts(monkeypatch, tmp_path: Path) -> None:
    output_markdown = tmp_path / "open_web_validation_large.md"
    output_json = tmp_path / "open_web_validation_large.json"

    monkeypatch.setattr(
        cli.main,
        "generate_open_web_validation_report",
        lambda **_kwargs: {
            "output_markdown_path": str(output_markdown),
            "output_json_path": str(output_json),
            "total_targets": 20,
            "matched_targets": 18,
            "failed_targets": 2,
            "rejected_targets": 0,
        },
    )

    result = runner.invoke(
        app,
        [
            "open-web-validate-large",
            "--output-markdown",
            str(output_markdown),
            "--output-json",
            str(output_json),
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["output_markdown_path"] == str(output_markdown)
    assert payload["output_json_path"] == str(output_json)
    assert payload["total_targets"] == 20
    assert payload["matched_targets"] == 18


def test_generate_large_datasets_command_writes_generated_files(tmp_path: Path) -> None:
    output_dir = tmp_path / "generated"

    result = runner.invoke(
        app,
        [
            "generate-large-datasets",
            "--output-dir",
            str(output_dir),
            "--validation-per-label",
            "3",
            "--classifier-per-label",
            "4",
            "--edge-case-records",
            "32",
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["output_dir"] == str(output_dir)
    assert payload["validation_dataset"]["total_records"] == 27
    assert payload["classifier_dataset"]["total_records"] == 36
    assert payload["edge_case_dataset"]["total_records"] == 32
    assert (output_dir / "validation_contexts_large.jsonl").exists()
    assert (output_dir / "edge_cases_large.jsonl").exists()
    assert (output_dir / "classifier_contexts_large.jsonl").exists()
    assert (output_dir / "generation_manifest.json").exists()


def test_generate_large_crawl_fixture_command_writes_fixture_site(tmp_path: Path) -> None:
    output_dir = tmp_path / "crawl_fixture_large"

    result = runner.invoke(
        app,
        [
            "generate-large-crawl-fixture",
            "--output-dir",
            str(output_dir),
            "--page-count",
            "10",
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["output_dir"] == str(output_dir)
    assert payload["page_count"] == 10
    assert payload["expected"]["fetched_pages"] == 11
    assert (output_dir / "index.html").exists()
    assert (output_dir / "pages").exists()
    assert (output_dir / "crawl_fixture_large_manifest.json").exists()


def test_storage_check_reports_disabled_without_database_url() -> None:
    result = runner.invoke(app, ["storage-check"])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "disabled"
    assert payload["storage_configured"] is False
    assert payload["schema_ready"] is False
    assert payload["has_data"] is False
    assert payload["is_empty"] is True


def test_discover_seeds_command_returns_registry_results(
    monkeypatch,
    tmp_path: Path,
) -> None:
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(
        '[{"name":"Approved feed","kind":"rss","url":"https://feeds.example/rss.xml","enabled":true}]',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cli.main,
        "discover_seed_urls",
        lambda sources, max_urls_per_source=20: (
            [
                DiscoveredSeed(
                    source_name=sources[0].name,
                    source_kind=sources[0].kind,
                    source_url=sources[0].url,
                    discovered_url="https://allowed.example/post-1",
                )
            ],
            [],
        ),
    )

    result = runner.invoke(
        app,
        ["discover-seeds", "--registry-file", str(registry_file)],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["total_sources"] == 1
    assert payload["enabled_sources"] == 1
    assert payload["discovered_seed_urls"] == 1
    assert payload["results"][0]["source_name"] == "Approved feed"
    assert payload["results"][0]["discovered_url"] == "https://allowed.example/post-1"


def test_registry_validate_accepts_example_registry() -> None:
    result = runner.invoke(
        app,
        ["registry-validate", "--registry-file", "crawler/source_registry.example.json"],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["valid"] is True
    assert payload["total_sources"] == 2
    assert payload["enabled_sources"] == 0
    assert payload["errors"] == []


def test_registry_validate_rejects_invalid_registry(
    tmp_path: Path,
) -> None:
    registry_file = tmp_path / "invalid_registry.json"
    registry_file.write_text(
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
        """,
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["registry-validate", "--registry-file", str(registry_file)],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["valid"] is False
    messages = [issue["message"] for issue in payload["errors"]]
    assert "Unsupported source kind: json" in messages
    assert "Unsupported source URL scheme: ftp" in messages
    assert "allow_domains contains an empty value" in messages


def test_discover_ingest_command_runs_discovery_and_ingestion(
    monkeypatch,
    tmp_path: Path,
) -> None:
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(
        '[{"name":"Approved feed","kind":"rss","url":"https://feeds.example/rss.xml","enabled":true}]',
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cli.main,
        "discover_seed_urls",
        lambda sources, max_urls_per_source=20: (
            [
                DiscoveredSeed(
                    source_name=sources[0].name,
                    source_kind=sources[0].kind,
                    source_url=sources[0].url,
                    discovered_url="https://allowed.example/post-1",
                )
            ],
            [],
        ),
    )
    monkeypatch.setattr(
        cli.main,
        "_execute_crawl_urls",
        lambda urls, allow_domains: {
            "requested_urls": len(urls),
            "accepted_urls": len(urls),
            "rejected_urls": 0,
            "fetched_pages": 1,
            "failed_urls": 0,
            "pages_with_mentions": 1,
            "pages_without_mentions": 0,
            "total_mentions": 1,
            "success_rate": 1.0,
            "failure_rate": 0.0,
            "rejection_rate": 0.0,
            "mention_yield": 1.0,
            "labels_distribution": {"scam": 1},
            "networks_distribution": {"ETH": 1},
            "source_type_distribution": {"html": 1},
            "domains_distribution": {"allowed.example": 1},
            "domains_with_mentions_distribution": {"allowed.example": 1},
            "rejection_reasons_distribution": {},
            "failure_reasons_distribution": {},
            "results": [
                {
                    "url": "https://allowed.example/post-1",
                    "status_code": 200,
                    "source_type": "html",
                    "total_mentions": 1,
                    "results": [{"label": "scam", "network": "ETH"}],
                }
            ],
            "rejections": [],
            "failures": [],
        },
    )

    result = runner.invoke(
        app,
        ["discover-ingest", "--registry-file", str(registry_file)],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["total_sources"] == 1
    assert payload["enabled_sources"] == 1
    assert payload["discovered_seed_urls"] == 1
    assert payload["discovery_results"][0]["discovered_url"] == "https://allowed.example/post-1"
    assert payload["ingest"]["requested_urls"] == 1
    assert payload["ingest"]["fetched_pages"] == 1
    assert payload["ingest"]["results"][0]["results"][0]["label"] == "scam"


def test_discover_ingest_skips_already_persisted_urls_when_storage_is_configured(
    monkeypatch,
    tmp_path: Path,
) -> None:
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(
        '[{"name":"Approved feed","kind":"rss","url":"https://feeds.example/rss.xml","enabled":true}]',
        encoding="utf-8",
    )
    database_path = tmp_path / "discover_ingest.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    fetch_calls: list[list[str]] = []

    monkeypatch.setattr(
        cli.main,
        "discover_seed_urls",
        lambda sources, max_urls_per_source=20: (
            [
                DiscoveredSeed(
                    source_name=sources[0].name,
                    source_kind=sources[0].kind,
                    source_url=sources[0].url,
                    discovered_url="https://allowed.example/post-1",
                )
            ],
            [],
        ),
    )

    def fake_fetch_open_pages(urls: list[str]):
        fetch_calls.append(urls)
        if not urls:
            return ([], [])
        return (
            [
                FetchedPage.model_validate(
                    {
                        "url": "https://allowed.example/post-1",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": (
                            "Reported phishing scam wallet "
                            "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
                        ),
                        "fetched_at": "2026-04-29T00:00:00Z",
                    }
                )
            ],
            [],
        )

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    first_result = runner.invoke(
        app,
        ["discover-ingest", "--registry-file", str(registry_file)],
        env={"DATABASE_URL": database_url},
    )
    second_result = runner.invoke(
        app,
        ["discover-ingest", "--registry-file", str(registry_file)],
        env={"DATABASE_URL": database_url},
    )

    first_payload = json.loads(first_result.stdout)
    second_payload = json.loads(second_result.stdout)

    assert first_result.exit_code == 0
    assert second_result.exit_code == 0
    assert fetch_calls == [["https://allowed.example/post-1"], []]
    assert first_payload["dedup"]["storage_backed"] is True
    assert first_payload["dedup"]["new_seed_urls"] == 1
    assert first_payload["dedup"]["skipped_existing_urls"] == 0
    assert second_payload["dedup"]["storage_backed"] is True
    assert second_payload["dedup"]["new_seed_urls"] == 0
    assert second_payload["dedup"]["skipped_existing_urls"] == 1
    assert second_payload["dedup"]["skipped_urls"] == ["https://allowed.example/post-1"]
    assert second_payload["ingest"]["requested_urls"] == 0
    assert second_payload["ingest"]["fetched_pages"] == 0


def test_discover_ingest_refetch_existing_overrides_storage_backed_dedup(
    monkeypatch,
    tmp_path: Path,
) -> None:
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(
        '[{"name":"Approved feed","kind":"rss","url":"https://feeds.example/rss.xml","enabled":true}]',
        encoding="utf-8",
    )
    database_path = tmp_path / "discover_ingest_refetch.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    fetch_calls: list[list[str]] = []

    monkeypatch.setattr(
        cli.main,
        "discover_seed_urls",
        lambda sources, max_urls_per_source=20: (
            [
                DiscoveredSeed(
                    source_name=sources[0].name,
                    source_kind=sources[0].kind,
                    source_url=sources[0].url,
                    discovered_url="https://allowed.example/post-1",
                )
            ],
            [],
        ),
    )

    def fake_fetch_open_pages(urls: list[str]):
        fetch_calls.append(urls)
        if not urls:
            return ([], [])
        return (
            [
                FetchedPage.model_validate(
                    {
                        "url": "https://allowed.example/post-1",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": (
                            "Reported phishing scam wallet "
                            "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
                        ),
                        "fetched_at": "2026-04-29T00:00:00Z",
                    }
                )
            ],
            [],
        )

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    first_result = runner.invoke(
        app,
        ["discover-ingest", "--registry-file", str(registry_file)],
        env={"DATABASE_URL": database_url},
    )
    second_result = runner.invoke(
        app,
        [
            "discover-ingest",
            "--registry-file",
            str(registry_file),
            "--refetch-existing",
        ],
        env={"DATABASE_URL": database_url},
    )

    first_payload = json.loads(first_result.stdout)
    second_payload = json.loads(second_result.stdout)

    assert first_result.exit_code == 0
    assert second_result.exit_code == 0
    assert fetch_calls == [
        ["https://allowed.example/post-1"],
        ["https://allowed.example/post-1"],
    ]
    assert first_payload["dedup"]["dedup_applied"] is True
    assert first_payload["dedup"]["refetch_existing"] is False
    assert second_payload["dedup"]["storage_backed"] is True
    assert second_payload["dedup"]["dedup_applied"] is False
    assert second_payload["dedup"]["refetch_existing"] is True
    assert second_payload["dedup"]["new_seed_urls"] == 1
    assert second_payload["dedup"]["skipped_existing_urls"] == 0
    assert second_payload["dedup"]["skipped_urls"] == []
    assert second_payload["ingest"]["requested_urls"] == 1
    assert second_payload["ingest"]["fetched_pages"] == 1


def test_postgres_check_requires_database_url() -> None:
    result = runner.invoke(app, ["postgres-check"])
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "disabled"
    assert payload["configured"] is False
    assert payload["is_postgres"] is False


def test_postgres_check_reports_postgres_target_without_connecting() -> None:
    result = runner.invoke(
        app,
        ["postgres-check"],
        env={"DATABASE_URL": "postgresql+psycopg://osint:osint@localhost:5432/osint"},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "postgres"
    assert payload["configured"] is True
    assert payload["dialect"] == "postgresql"
    assert payload["driver"] == "psycopg"
    assert payload["is_postgres"] is True


def test_postgres_check_rejects_non_postgres_target() -> None:
    result = runner.invoke(
        app,
        ["postgres-check"],
        env={"DATABASE_URL": "sqlite:///C:/tmp/osint.sqlite3"},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "non_postgres"
    assert payload["configured"] is True
    assert payload["dialect"] == "sqlite"
    assert payload["is_postgres"] is False


def test_postgres_live_check_requires_database_url() -> None:
    result = runner.invoke(app, ["postgres-live-check"])
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "disabled"
    assert payload["configured"] is False
    assert payload["can_connect"] is False


def test_postgres_live_check_rejects_non_postgres_target() -> None:
    result = runner.invoke(
        app,
        ["postgres-live-check"],
        env={"DATABASE_URL": "sqlite:///C:/tmp/osint.sqlite3"},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "non_postgres"
    assert payload["configured"] is True
    assert payload["can_connect"] is False


def test_postgres_live_check_reports_connected_state(monkeypatch) -> None:
    monkeypatch.setattr(
        cli.main,
        "inspect_postgres_connection",
        lambda _database_url: type(
            "FakeStatus",
            (),
            {
                "to_dict": lambda self: {
                    "status": "connected",
                    "database_url": "postgresql+psycopg://osint:osint@localhost:5432/osint",
                    "configured": True,
                    "dialect": "postgresql",
                    "driver": "psycopg",
                    "is_postgres": True,
                    "can_connect": True,
                    "server_version": "PostgreSQL 16.2",
                    "detail": "Connected to PostgreSQL successfully.",
                }
            },
        )(),
    )

    result = runner.invoke(
        app,
        ["postgres-live-check"],
        env={"DATABASE_URL": "postgresql+psycopg://osint:osint@localhost:5432/osint"},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "connected"
    assert payload["configured"] is True
    assert payload["can_connect"] is True


def test_storage_check_reports_ready_when_database_is_migrated(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_check.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    result = runner.invoke(
        app,
        ["storage-check"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "ready"
    assert payload["storage_configured"] is True
    assert payload["schema_ready"] is True
    assert payload["has_data"] is False
    assert payload["is_empty"] is True
    assert payload["database_url"] == database_url


def test_storage_check_reports_data_presence_when_rows_exist(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_check_with_data.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_url="https://stored.example/post",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://stored.example/post",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["storage-check"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "ready"
    assert payload["has_data"] is True
    assert payload["is_empty"] is False


def test_storage_check_reports_not_ready_when_schema_is_missing(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_check_unmigrated.sqlite3"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["storage-check"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "not_ready"
    assert payload["storage_configured"] is True
    assert payload["schema_ready"] is False
    assert payload["has_data"] is False
    assert payload["is_empty"] is True
    assert "make db-migrate" in payload["detail"]


def test_storage_smoke_requires_ready_storage(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_smoke_unmigrated.sqlite3"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "not_ready"
    assert payload["schema_ready"] is False


def test_api_smoke_reports_disabled_without_database_url() -> None:
    result = runner.invoke(app, ["api-smoke"])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "ok"
    assert payload["endpoints"]["health_storage"]["status_code"] == 200
    assert payload["endpoints"]["health_storage"]["body"]["status"] == "disabled"
    assert payload["endpoints"]["metrics_summary"]["status_code"] == 200
    assert payload["endpoints"]["metrics_summary"]["body"]["scope"] == "demo_dataset"
    assert payload["endpoints"]["metrics_storage_breakdown"]["status_code"] == 200
    assert payload["endpoints"]["metrics_storage_breakdown"]["body"]["status"] == "disabled"


def test_api_smoke_requires_migrated_schema(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "api_smoke_unmigrated.sqlite3"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["api-smoke"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "not_ready"
    assert payload["endpoints"]["health_storage"]["status_code"] == 503
    assert payload["endpoints"]["metrics_summary"]["status_code"] == 503
    assert payload["endpoints"]["metrics_storage_breakdown"]["status_code"] == 503


def test_api_smoke_reports_ready_storage_api_path(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "api_smoke.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_url="https://stored.example/donate",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://stored.example/donate",
            raw_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["api-smoke"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "ok"
    assert payload["endpoints"]["health_storage"]["status_code"] == 200
    assert payload["endpoints"]["health_storage"]["body"]["status"] == "ready"
    assert payload["endpoints"]["metrics_summary"]["status_code"] == 200
    assert payload["endpoints"]["metrics_summary"]["body"]["scope"] == "storage"
    assert payload["endpoints"]["metrics_summary"]["body"]["total_contexts"] == 1
    assert payload["endpoints"]["metrics_storage_breakdown"]["status_code"] == 200
    assert payload["endpoints"]["metrics_storage_breakdown"]["body"]["status"] == "ready"


def test_report_smoke_returns_structured_not_ready_status(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "report_smoke_unmigrated.sqlite3"
    output_path = tmp_path / "report_unmigrated.md"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["report-smoke", "--output", str(output_path)],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "not_ready"
    assert payload["report"]["status"] == "not_ready"
    assert output_path.exists() is False


def test_report_smoke_writes_storage_backed_report(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "report_smoke.sqlite3"
    output_path = tmp_path / "report_smoke.md"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_url="https://stored.example/post",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://stored.example/post",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["report-smoke", "--output", str(output_path)],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "ok"
    assert payload["report"]["scope"] == "storage"
    assert payload["report"]["storage_status"] == "ready"
    assert payload["report"]["has_data"] is True
    assert output_path.exists() is True


def test_storage_summary_reports_disabled_without_database_url() -> None:
    result = runner.invoke(app, ["storage-summary"])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["storage"]["status"] == "disabled"
    assert payload["summary"] is None


def test_storage_clear_requires_ready_storage(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_clear_unmigrated.sqlite3"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["storage-clear", "--confirm-local-dev"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "not_ready"
    assert payload["summary"] is None


def test_storage_clear_requires_explicit_confirmation(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_clear_confirmation.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    result = runner.invoke(
        app,
        ["storage-clear"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["status"] == "confirmation_required"
    assert "confirm-local-dev" in payload["detail"]


def test_storage_clear_removes_persisted_runtime_data(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_clear.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    smoke_result = runner.invoke(
        app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    clear_result = runner.invoke(
        app,
        ["storage-clear", "--confirm-local-dev"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(clear_result.stdout)

    assert smoke_result.exit_code == 0
    assert clear_result.exit_code == 0
    assert payload["status"] == "ok"
    assert payload["before"]["total_pages"] == 1
    assert payload["before"]["total_contexts"] == 1
    assert payload["after"]["total_pages"] == 0
    assert payload["after"]["total_contexts"] == 0
    assert payload["storage"]["has_data"] is False
    assert payload["storage"]["is_empty"] is True


def test_storage_summary_requires_migrated_schema(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_summary_unmigrated.sqlite3"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["storage-summary"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["storage"]["status"] == "not_ready"
    assert payload["summary"] is None


def test_storage_breakdown_reports_disabled_without_database_url() -> None:
    result = runner.invoke(app, ["storage-breakdown"])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["storage"]["status"] == "disabled"
    assert payload["breakdown"] is None


def test_crawl_runs_reports_disabled_without_database_url() -> None:
    result = runner.invoke(app, ["crawl-runs"])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["storage"]["status"] == "disabled"
    assert payload["runs"] is None


def test_crawl_run_show_reports_disabled_without_database_url() -> None:
    result = runner.invoke(app, ["crawl-run-show", "--run-id", "1"])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["storage"]["status"] == "disabled"
    assert payload["run"] is None


def test_storage_breakdown_requires_migrated_schema(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_breakdown_unmigrated.sqlite3"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["storage-breakdown"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["storage"]["status"] == "not_ready"
    assert payload["breakdown"] is None


def test_crawl_runs_requires_migrated_schema(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_runs_unmigrated.sqlite3"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["crawl-runs"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["storage"]["status"] == "not_ready"
    assert payload["runs"] is None


def test_crawl_run_show_requires_migrated_schema(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_show_unmigrated.sqlite3"
    database_url = f"sqlite:///{database_path}"

    result = runner.invoke(
        app,
        ["crawl-run-show", "--run-id", "1"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["storage"]["status"] == "not_ready"
    assert payload["run"] is None


def test_storage_summary_returns_live_metrics_for_populated_storage(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_summary.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_url="https://stored.example/donate",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://stored.example/donate",
            raw_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["storage-summary"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["storage"]["status"] == "ready"
    assert payload["storage"]["has_data"] is True
    assert payload["summary"]["total_pages"] == 1
    assert payload["summary"]["pages_with_mentions"] == 1
    assert payload["summary"]["total_contexts"] == 1
    assert payload["summary"]["success_rate"] is None
    assert payload["summary"]["failure_rate"] is None
    assert payload["summary"]["rejection_rate"] is None
    assert payload["summary"]["mention_yield"] is None
    assert payload["summary"]["labels_distribution"] == {"donation": 1}


def test_storage_breakdown_returns_live_analytics_for_populated_storage(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_breakdown.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_url="https://stored.example/post",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://stored.example/post",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
        storage_service.record_fetch_attempt(
            url="https://stored.example/post",
            is_success=True,
            status_code=200,
            content_type="text/plain",
            source_type="text",
        )
        storage_service.record_fetch_attempt(
            url="https://stored.example/missing",
            is_success=False,
            status_code=404,
            error="HTTP 404",
        )
        storage_service.record_policy_rejection(
            url="https://blocked.example/post",
            reason="Domain `blocked.example` is not in the crawl allowlist",
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["storage-breakdown"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["storage"]["status"] == "ready"
    assert payload["storage"]["has_data"] is True
    assert payload["breakdown"]["source_type_distribution"] == {"text": 1}
    assert payload["breakdown"]["top_domains_by_pages"] == {"stored.example": 1}
    assert payload["breakdown"]["top_domains_with_mentions"] == {"stored.example": 1}
    assert payload["breakdown"]["failure_reasons_distribution"] == {"HTTP 404": 1}
    assert payload["breakdown"]["rejection_reasons_distribution"] == {
        "Domain `blocked.example` is not in the crawl allowlist": 1
    }
    assert payload["breakdown"]["site_crawl_runs_total"] == 0
    assert payload["breakdown"]["latest_site_crawl_run"] is None
    assert len(payload["breakdown"]["evidence_examples"]) == 1
    assert payload["breakdown"]["evidence_examples"][0]["label"] == "scam"
    assert payload["breakdown"]["evidence_examples"][0]["source_url"] == "https://stored.example/post"


def test_crawl_runs_returns_recent_persisted_site_crawl_history(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_runs.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/first"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=1,
            duplicate_urls_skipped=0,
            requested_urls=1,
            accepted_urls=1,
            rejected_urls=0,
            fetched_pages=1,
            failed_urls=0,
            pages_with_mentions=1,
            total_mentions=1,
            labels_distribution={"scam": 1},
            networks_distribution={"ETH": 1},
        )
        storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/second"],
            allow_domains=["example.org"],
            max_depth=2,
            max_pages=20,
            discovered_urls=3,
            duplicate_urls_skipped=1,
            requested_urls=4,
            accepted_urls=3,
            rejected_urls=1,
            fetched_pages=2,
            failed_urls=1,
            pages_with_mentions=1,
            total_mentions=2,
            labels_distribution={"donation": 1, "unknown": 1},
            networks_distribution={"BTC": 1, "ETH": 1},
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["crawl-runs", "--limit", "5"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["storage"]["status"] == "ready"
    assert payload["total_runs"] == 2
    assert payload["runs"][0]["id"] > payload["runs"][1]["id"]
    assert payload["runs"][0]["seed_urls"] == ["https://example.org/second"]
    assert payload["runs"][1]["seed_urls"] == ["https://example.org/first"]
    assert payload["runs"][0]["labels_distribution"] == {"donation": 1, "unknown": 1}
    assert payload["runs"][0]["networks_distribution"] == {"BTC": 1, "ETH": 1}


def test_crawl_run_show_returns_specific_persisted_site_crawl_run(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_show.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/one"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=1,
            duplicate_urls_skipped=0,
            requested_urls=1,
            accepted_urls=1,
            rejected_urls=0,
            fetched_pages=1,
            failed_urls=0,
            pages_with_mentions=1,
            total_mentions=1,
            labels_distribution={"scam": 1},
            networks_distribution={"ETH": 1},
        )
        storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/two"],
            allow_domains=["example.org"],
            max_depth=2,
            max_pages=20,
            discovered_urls=3,
            duplicate_urls_skipped=1,
            requested_urls=4,
            accepted_urls=3,
            rejected_urls=1,
            fetched_pages=2,
            failed_urls=1,
            pages_with_mentions=1,
            total_mentions=2,
            labels_distribution={"donation": 1, "unknown": 1},
            networks_distribution={"BTC": 1, "ETH": 1},
        )
        run_id = storage_service.list_recent_site_crawl_runs(limit=1)[0].id
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["crawl-run-show", "--run-id", str(run_id)],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["storage"]["status"] == "ready"
    assert payload["run"]["id"] == run_id
    assert payload["run"]["seed_urls"] == ["https://example.org/two"]
    assert payload["run"]["requested_urls"] == 4
    assert payload["run"]["labels_distribution"] == {"donation": 1, "unknown": 1}
    assert payload["run"]["networks_distribution"] == {"BTC": 1, "ETH": 1}


def test_crawl_run_show_reports_missing_run(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_show_missing.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    result = runner.invoke(
        app,
        ["crawl-run-show", "--run-id", "999"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["storage"]["status"] == "ready"
    assert payload["run"] is None
    assert "was not found" in payload["detail"]


def test_crawl_run_pages_returns_persisted_page_trace(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_pages.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        run_id = storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=3,
            duplicate_urls_skipped=1,
            requested_urls=4,
            accepted_urls=3,
            rejected_urls=1,
            fetched_pages=2,
            failed_urls=1,
            pages_with_mentions=1,
            total_mentions=2,
            labels_distribution={"scam": 1, "unknown": 1},
            networks_distribution={"BTC": 1, "ETH": 1},
            page_summaries=[
                {
                    "url": "https://example.org/start",
                    "status_code": 200,
                    "source_type": "text",
                    "total_mentions": 2,
                    "labels_distribution": {"scam": 1, "unknown": 1},
                    "networks_distribution": {"BTC": 1, "ETH": 1},
                },
                {
                    "url": "https://example.org/empty",
                    "status_code": 200,
                    "source_type": "text",
                    "total_mentions": 0,
                    "labels_distribution": {},
                    "networks_distribution": {},
                },
            ],
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["crawl-run-pages", "--run-id", str(run_id)],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["run"]["id"] == run_id
    assert payload["total_pages"] == 2
    assert payload["pages"][0]["url"] == "https://example.org/start"
    assert payload["pages"][0]["total_mentions"] == 2
    assert payload["pages"][0]["labels_distribution"] == {"scam": 1, "unknown": 1}
    assert payload["pages"][0]["networks_distribution"] == {"BTC": 1, "ETH": 1}
    assert payload["pages"][1]["url"] == "https://example.org/empty"
    assert payload["pages"][1]["total_mentions"] == 0


def test_crawl_run_pages_reports_missing_run(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_pages_missing.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    result = runner.invoke(
        app,
        ["crawl-run-pages", "--run-id", "999"],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["pages"] is None
    assert "was not found" in payload["detail"]


def test_crawl_run_trace_returns_pages_failures_and_rejections(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_trace.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        run_id = storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=4,
            duplicate_urls_skipped=1,
            requested_urls=4,
            accepted_urls=2,
            rejected_urls=1,
            fetched_pages=1,
            failed_urls=1,
            pages_with_mentions=1,
            total_mentions=1,
            labels_distribution={"scam": 1},
            networks_distribution={"ETH": 1},
            page_summaries=[
                {
                    "url": "https://example.org/start",
                    "status_code": 200,
                    "source_type": "text",
                    "total_mentions": 1,
                    "labels_distribution": {"scam": 1},
                    "networks_distribution": {"ETH": 1},
                }
            ],
            issue_summaries=[
                {
                    "issue_type": "failure",
                    "url": "https://example.org/fail",
                    "status_code": 404,
                    "reason": "HTTP 404",
                },
                {
                    "issue_type": "rejection",
                    "url": "https://blocked.example/post",
                    "reason": "Domain `blocked.example` is not in the crawl allowlist",
                    "depth": 1,
                    "discovered_from": "https://example.org/start",
                },
            ],
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["crawl-run-trace", "--run-id", str(run_id)],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["run"]["id"] == run_id
    assert payload["trace"]["pages"][0]["url"] == "https://example.org/start"
    assert payload["trace"]["failures"][0]["url"] == "https://example.org/fail"
    assert payload["trace"]["failures"][0]["reason"] == "HTTP 404"
    assert payload["trace"]["rejections"][0]["url"] == "https://blocked.example/post"
    assert payload["trace"]["rejections"][0]["depth"] == 1


def test_crawl_run_evidence_returns_persisted_examples(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_evidence.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_url="https://example.org/start",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://example.org/start",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
        run_id = storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=1,
            duplicate_urls_skipped=0,
            requested_urls=1,
            accepted_urls=1,
            rejected_urls=0,
            fetched_pages=1,
            failed_urls=0,
            pages_with_mentions=1,
            total_mentions=1,
            labels_distribution={"scam": 1},
            networks_distribution={"ETH": 1},
            page_summaries=[
                {
                    "url": "https://example.org/start",
                    "status_code": 200,
                    "source_type": "text",
                    "total_mentions": 1,
                    "labels_distribution": {"scam": 1},
                    "networks_distribution": {"ETH": 1},
                }
            ],
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        ["crawl-run-evidence", "--run-id", str(run_id)],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["run"]["id"] == run_id
    assert payload["total_examples"] == 1
    assert payload["examples"][0]["label"] == "scam"
    assert payload["examples"][0]["source_url"] == "https://example.org/start"
    assert payload["examples"][0]["address"] == "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def test_crawl_run_export_writes_markdown_summary(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_export.sqlite3"
    database_url = f"sqlite:///{database_path}"
    output_path = tmp_path / "crawl_run_1.md"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_url="https://example.org/start",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://example.org/start",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
        storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=3,
            duplicate_urls_skipped=1,
            skipped_existing_urls=2,
            requested_urls=5,
            accepted_urls=3,
            rejected_urls=2,
            fetched_pages=2,
            failed_urls=1,
            pages_with_mentions=1,
            total_mentions=2,
            labels_distribution={"scam": 1, "unknown": 1},
            networks_distribution={"BTC": 1, "ETH": 1},
            page_summaries=[
                {
                    "url": "https://example.org/start",
                    "status_code": 200,
                    "source_type": "text",
                    "total_mentions": 2,
                    "labels_distribution": {"scam": 1, "unknown": 1},
                    "networks_distribution": {"BTC": 1, "ETH": 1},
                }
            ],
            issue_summaries=[
                {
                    "issue_type": "failure",
                    "url": "https://example.org/fail",
                    "status_code": 404,
                    "reason": "HTTP 404",
                },
                {
                    "issue_type": "rejection",
                    "url": "https://blocked.example/post",
                    "reason": "Domain `blocked.example` is not in the crawl allowlist",
                    "depth": 1,
                    "discovered_from": "https://example.org/start",
                },
            ],
        )
        run_id = storage_service.list_recent_site_crawl_runs(limit=1)[0].id
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        [
            "crawl-run-export",
            "--run-id",
            str(run_id),
            "--output",
            str(output_path),
        ],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert output_path.exists() is True
    content = output_path.read_text(encoding="utf-8")
    assert payload["run"]["id"] == run_id
    assert "# Запуск обхода сайта" in content
    assert "- Стартовые ссылки: https://example.org/start" in content
    assert "- Пропущенных уже сохраненных ссылок: 2" in content
    assert "- Найденных упоминаний: 2" in content
    assert '- Распределение меток: {"scam": 1, "unknown": 1}' in content
    assert '- Распределение сетей: {"BTC": 1, "ETH": 1}' in content
    assert "## Страницы" in content
    assert "https://example.org/start" in content
    assert "## Ошибки загрузки" in content
    assert "https://example.org/fail" in content
    assert "## Отклоненные ссылки" in content
    assert "https://blocked.example/post" in content
    assert "## Примеры подтверждающих фрагментов" in content
    assert "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" in content


def test_crawl_run_export_reports_missing_run(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_export_missing.sqlite3"
    database_url = f"sqlite:///{database_path}"
    output_path = tmp_path / "missing.md"
    upgrade_database(database_url)

    result = runner.invoke(
        app,
        [
            "crawl-run-export",
            "--run-id",
            "999",
            "--output",
            str(output_path),
        ],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["run"] is None
    assert output_path.exists() is False


def test_crawl_run_artifact_writes_markdown_and_json_bundle(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_artifact.sqlite3"
    database_url = f"sqlite:///{database_path}"
    output_dir = tmp_path / "artifact"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_url="https://example.org/start",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://example.org/start",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
        run_id = storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=3,
            duplicate_urls_skipped=1,
            requested_urls=3,
            accepted_urls=2,
            rejected_urls=1,
            fetched_pages=1,
            failed_urls=1,
            pages_with_mentions=1,
            total_mentions=1,
            labels_distribution={"scam": 1},
            networks_distribution={"ETH": 1},
            page_summaries=[
                {
                    "url": "https://example.org/start",
                    "status_code": 200,
                    "source_type": "text",
                    "total_mentions": 1,
                    "labels_distribution": {"scam": 1},
                    "networks_distribution": {"ETH": 1},
                }
            ],
            issue_summaries=[
                {
                    "issue_type": "failure",
                    "url": "https://example.org/fail",
                    "status_code": 404,
                    "reason": "HTTP 404",
                }
            ],
        )
    finally:
        storage_service.close()

    result = runner.invoke(
        app,
        [
            "crawl-run-artifact",
            "--run-id",
            str(run_id),
            "--output-dir",
            str(output_dir),
        ],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    markdown_path = output_dir / f"crawl_run_{run_id}.md"
    json_path = output_dir / f"crawl_run_{run_id}.json"
    assert result.exit_code == 0
    assert markdown_path.exists() is True
    assert json_path.exists() is True
    artifact_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["artifact"]["run_id"] == run_id
    assert artifact_json["run"]["id"] == run_id
    assert artifact_json["trace"]["pages"][0]["url"] == "https://example.org/start"
    assert artifact_json["trace"]["failures"][0]["url"] == "https://example.org/fail"
    assert (
        artifact_json["evidence_examples"][0]["address"]
        == "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    )


def test_crawl_run_artifact_reports_missing_run(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_run_artifact_missing.sqlite3"
    database_url = f"sqlite:///{database_path}"
    output_dir = tmp_path / "artifact_missing"
    upgrade_database(database_url)

    result = runner.invoke(
        app,
        [
            "crawl-run-artifact",
            "--run-id",
            "999",
            "--output-dir",
            str(output_dir),
        ],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 1
    assert payload["artifact"] is None
    assert output_dir.exists() is False


def test_storage_smoke_persists_and_reports_summary_delta(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_smoke.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    result = runner.invoke(
        app,
        [
            "storage-smoke",
            "--text",
            "Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            "--source-url",
            "https://stored.example/donate",
        ],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["status"] == "ok"
    assert payload["before"]["storage"]["has_data"] is False
    assert payload["after"]["storage"]["has_data"] is True
    assert payload["persisted"]["total_mentions"] == 1
    assert payload["persisted"]["labels"] == ["donation"]
    assert payload["delta"]["total_pages"] == 1
    assert payload["delta"]["pages_with_mentions"] == 1
    assert payload["delta"]["total_contexts"] == 1
    assert payload["delta"]["unique_addresses"] == 1


def test_storage_smoke_is_idempotent_for_repeated_default_sample(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_smoke_idempotent.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    first_result = runner.invoke(
        app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    first_payload = json.loads(first_result.stdout)

    second_result = runner.invoke(
        app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    second_payload = json.loads(second_result.stdout)

    assert first_result.exit_code == 0
    assert second_result.exit_code == 0
    assert first_payload["after"]["summary"]["total_contexts"] == 1
    assert second_payload["before"]["summary"]["total_contexts"] == 1
    assert second_payload["after"]["summary"]["total_contexts"] == 1
    assert second_payload["delta"]["total_contexts"] == 0
    assert second_payload["delta"]["total_pages"] == 0


def test_extract_command_outputs_addresses_as_json() -> None:
    result = runner.invoke(
        app,
        [
            "extract",
            "--text",
            "Send funds to 0x1111111111111111111111111111111111111111 and "
            "1BoatSLRHtKNngkdXEeobR76b53LETtpyT.",
        ],
    )

    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert [item["network"] for item in payload] == ["ETH", "BTC"]


def test_label_command_outputs_weak_labels() -> None:
    result = runner.invoke(
        app,
        [
            "label",
            "--text",
            "This phishing scam used wallet 0x1111111111111111111111111111111111111111.",
            "--source-url",
            "https://example.org/post",
        ],
    )

    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert len(payload) == 1
    assert payload[0]["label"] == "scam"
    assert "phishing" in payload[0]["matched_keywords"]


def test_score_command_reads_file_and_returns_combined_output() -> None:
    with runner.isolated_filesystem():
        file_path = "sample.html"
        with open(file_path, "w", encoding="utf-8") as file_handle:
            file_handle.write(
                "<title>Donation page</title><p>Support us by donating to "
                "0x2222222222222222222222222222222222222222 today.</p>"
            )

        result = runner.invoke(
            app,
            [
                "score",
                "--file",
                file_path,
                "--source-url",
                "https://charity.example/donate",
                "--source-type",
                "html",
            ],
        )

    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["total_mentions"] == 1
    assert payload["pipeline_latency_ms"] >= 0
    assert payload["source_type"] == "html"
    assert payload["results"][0]["label"] == "donation"
    assert payload["results"][0]["page_title"] == "Donation page"
    assert payload["results"][0]["domain"] == "charity.example"


def test_cli_requires_exactly_one_input_mode() -> None:
    result = runner.invoke(app, ["extract"])

    assert result.exit_code != 0
    assert "Provide exactly one of --text or --file." in result.stderr


def test_score_command_persists_results_when_database_url_is_configured(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "cli.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    result = runner.invoke(
        app,
        [
            "score",
            "--text",
            "This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            "--source-url",
            "https://stored.example/post",
        ],
        env={"DATABASE_URL": database_url},
    )

    storage_service = StorageService(database_url)
    try:
        summary = storage_service.get_summary()
    finally:
        storage_service.close()

    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["total_mentions"] == 1
    assert payload["pipeline_latency_ms"] >= 0
    assert summary.total_contexts == 1
    assert summary.unique_addresses == 1
    assert summary.labels_distribution["scam"] == 1


def test_crawl_command_scores_fetched_pages_without_real_network(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("https://example.org/post\nhttps://example.org/fail\n", encoding="utf-8")

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/post", "https://example.org/fail"]
        return (
            [
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/post",
                        "status_code": 200,
                        "content_type": "text/html",
                        "source_type": "html",
                        "content": "<title>Threat post</title><p>This phishing scam used wallet "
                        "0xdddddddddddddddddddddddddddddddddddddddd.</p>",
                        "fetched_at": "2026-04-24T00:00:00Z",
                    }
                )
            ],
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

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(app, ["crawl", "--urls-file", str(urls_file)])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["requested_urls"] == 2
    assert payload["accepted_urls"] == 2
    assert payload["rejected_urls"] == 0
    assert payload["fetched_pages"] == 1
    assert payload["failed_urls"] == 1
    assert payload["success_rate"] == 0.5
    assert payload["failure_rate"] == 0.5
    assert payload["rejection_rate"] == 0.0
    assert payload["mention_yield"] == 1.0
    assert payload["results"][0]["results"][0]["label"] == "scam"


def test_crawl_site_command_recursively_scores_discovered_pages(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        cli.main,
        "crawl_site",
        lambda seed_urls,
        max_pages=20,
        max_depth=1,
        allow_domains=None,
        should_skip_url=None: SiteCrawlResult(
            seed_urls=seed_urls,
            allow_domains=allow_domains or ["example.org"],
            max_depth=max_depth,
            max_pages=max_pages,
            discovered_urls=2,
            duplicate_urls_skipped=1,
            skipped_existing_urls=0,
            pages=[
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/start",
                        "status_code": 200,
                        "content_type": "text/html",
                        "source_type": "html",
                        "content": (
                            "<a href='/post'>post</a>"
                            "<p>This phishing scam used wallet "
                            "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.</p>"
                        ),
                        "fetched_at": "2026-04-29T00:00:00Z",
                    }
                ),
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/post",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": "No address here.",
                        "fetched_at": "2026-04-29T00:00:01Z",
                    }
                ),
            ],
            failures=[
                FetchFailure.model_validate(
                    {
                        "url": "https://example.org/missing",
                        "error": "HTTP 404",
                        "status_code": 404,
                    }
                )
            ],
            rejections=[
                CrawlPolicyRejection(
                    url="https://blocked.example/outside",
                    reason="Domain `blocked.example` is not in the crawl allowlist",
                    depth=1,
                    discovered_from="https://example.org/start",
                )
            ],
        ),
    )

    result = runner.invoke(
        app,
        [
            "crawl-site",
            "--seed-url",
            "https://example.org/start",
            "--max-pages",
            "5",
            "--max-depth",
            "1",
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["seed_urls"] == ["https://example.org/start"]
    assert payload["discovered_urls"] == 2
    assert payload["duplicate_urls_skipped"] == 1
    assert payload["requested_urls"] == 4
    assert payload["accepted_urls"] == 3
    assert payload["rejected_urls"] == 1
    assert payload["fetched_pages"] == 2
    assert payload["failed_urls"] == 1
    assert payload["results"][0]["results"][0]["label"] == "scam"
    assert payload["rejections"][0]["depth"] == 1


def test_crawl_site_command_persists_site_crawl_run_when_database_url_is_configured(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_site.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    monkeypatch.setattr(
        cli.main,
        "crawl_site",
        lambda seed_urls,
        max_pages=20,
        max_depth=1,
        allow_domains=None,
        should_skip_url=None: SiteCrawlResult(
            seed_urls=seed_urls,
            allow_domains=allow_domains or ["example.org"],
            max_depth=max_depth,
            max_pages=max_pages,
            discovered_urls=2,
            duplicate_urls_skipped=1,
            skipped_existing_urls=0,
            pages=[
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/start",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": (
                            "This phishing scam used wallet "
                            "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
                        ),
                        "fetched_at": "2026-04-29T00:00:00Z",
                    }
                )
            ],
            failures=[],
            rejections=[],
        ),
    )

    result = runner.invoke(
        app,
        [
            "crawl-site",
            "--seed-url",
            "https://example.org/start",
            "--max-pages",
            "5",
            "--max-depth",
            "1",
        ],
        env={"DATABASE_URL": database_url},
    )

    breakdown_result = runner.invoke(
        app,
        ["storage-breakdown"],
        env={"DATABASE_URL": database_url},
    )

    payload = json.loads(result.stdout)
    breakdown_payload = json.loads(breakdown_result.stdout)

    assert result.exit_code == 0
    assert breakdown_result.exit_code == 0
    assert payload["requested_urls"] == 1
    assert breakdown_payload["breakdown"]["site_crawl_runs_total"] == 1
    assert (
        breakdown_payload["breakdown"]["latest_site_crawl_run"]["seed_urls"]
        == ["https://example.org/start"]
    )
    assert breakdown_payload["breakdown"]["latest_site_crawl_run"]["fetched_pages"] == 1
    assert breakdown_payload["breakdown"]["latest_site_crawl_run"]["pages_with_mentions"] == 1


def test_crawl_site_skips_existing_pages_when_storage_is_configured(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "crawl_site_dedup.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        mentions = build_address_mentions(
            content="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_url="https://example.org/start",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://example.org/start",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
    finally:
        storage_service.close()

    def fake_fetch_open_pages(urls: list[str], **_kwargs):
        raise AssertionError(f"Existing URL should not be fetched again: {urls}")

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(
        app,
        [
            "crawl-site",
            "--seed-url",
            "https://example.org/start",
        ],
        env={"DATABASE_URL": database_url},
    )
    payload = json.loads(result.stdout)

    breakdown_result = runner.invoke(
        app,
        ["storage-breakdown"],
        env={"DATABASE_URL": database_url},
    )
    breakdown_payload = json.loads(breakdown_result.stdout)

    assert result.exit_code == 0
    assert payload["requested_urls"] == 1
    assert payload["accepted_urls"] == 0
    assert payload["fetched_pages"] == 0
    assert payload["failed_urls"] == 0
    assert payload["skipped_existing_urls"] == 1
    assert breakdown_payload["breakdown"]["latest_site_crawl_run"]["skipped_existing_urls"] == 1


def test_crawl_command_enforces_url_limit(tmp_path: Path) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://example.org/1\nhttps://example.org/2\nhttps://example.org/3\n",
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["crawl", "--urls-file", str(urls_file), "--max-urls", "2"],
    )

    assert result.exit_code != 0
    assert "exceeds the limit of 2" in result.stderr


def test_crawl_command_accepts_utf8_bom_url_files(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("\ufeffhttps://example.org/post\n", encoding="utf-8")

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/post"]
        return ([], [])

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(app, ["ingest", "--urls-file", str(urls_file)])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["requested_urls"] == 1
    assert payload["accepted_urls"] == 1
    assert payload["rejected_urls"] == 0


def test_crawl_command_persists_fetch_metadata_when_database_url_is_configured(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("https://example.org/post\n", encoding="utf-8")
    database_path = tmp_path / "crawl.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/post"]
        return (
            [
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/post",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": (
                            "Plain phishing scam wallet "
                            "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
                        ),
                        "fetched_at": "2026-04-25T00:00:00Z",
                    }
                )
            ],
            [],
        )

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(
        app,
        ["crawl", "--urls-file", str(urls_file)],
        env={"DATABASE_URL": database_url},
    )

    storage_service = StorageService(database_url)
    try:
        with storage_service.session_factory() as session:
            page = session.query(Page).filter(Page.url == "https://example.org/post").one()
            fetch_attempt = (
                session.query(FetchAttempt)
                .filter(FetchAttempt.url == "https://example.org/post")
                .one()
            )
            stored_raw_text = page.raw_text
            stored_fetched_at = page.fetched_at
    finally:
        storage_service.close()

    assert result.exit_code == 0
    assert stored_raw_text == (
        "Plain phishing scam wallet 0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
    )
    assert stored_fetched_at is not None
    assert fetch_attempt.is_success is True


def test_crawl_command_persists_fetch_failures_when_database_url_is_configured(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("https://example.org/fail\n", encoding="utf-8")
    database_path = tmp_path / "crawl_failures.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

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

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(
        app,
        ["crawl", "--urls-file", str(urls_file)],
        env={"DATABASE_URL": database_url},
    )

    storage_service = StorageService(database_url)
    try:
        summary = storage_service.get_summary()
    finally:
        storage_service.close()

    assert result.exit_code == 0
    assert summary.total_fetch_attempts == 1
    assert summary.successful_fetches == 0
    assert summary.failed_fetches == 1


def test_crawl_command_rejects_non_http_urls_before_fetch(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("ftp://example.org/file\nhttps://example.org/post\n", encoding="utf-8")

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/post"]
        return ([], [])

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(app, ["crawl", "--urls-file", str(urls_file)])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["requested_urls"] == 2
    assert payload["accepted_urls"] == 1
    assert payload["rejected_urls"] == 1
    assert payload["rejections"][0]["url"] == "ftp://example.org/file"
    assert "Unsupported URL scheme" in payload["rejections"][0]["reason"]


def test_crawl_command_persists_policy_rejections_when_database_url_is_configured(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("ftp://example.org/file\n", encoding="utf-8")
    database_path = tmp_path / "crawl_rejections.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == []
        return ([], [])

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(
        app,
        ["crawl", "--urls-file", str(urls_file)],
        env={"DATABASE_URL": database_url},
    )

    storage_service = StorageService(database_url)
    try:
        summary = storage_service.get_summary()
        rejection_breakdown = storage_service.get_rejection_reason_breakdown()
    finally:
        storage_service.close()

    assert result.exit_code == 0
    assert summary.total_fetch_attempts == 1
    assert summary.failed_fetches == 0
    assert summary.policy_rejections == 1
    assert rejection_breakdown == {"Unsupported URL scheme: ftp": 1}


def test_score_command_requires_migrated_schema_when_database_url_is_configured(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "cli_unmigrated.sqlite3"
    result = runner.invoke(
        app,
        [
            "score",
            "--text",
            "This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            "--source-url",
            "https://stored.example/post",
        ],
        env={"DATABASE_URL": f"sqlite:///{database_path}"},
    )

    assert result.exit_code == 1
    assert "make db-migrate" in result.stderr


def test_crawl_command_reports_derived_metrics_for_rejection_only_run(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text("ftp://example.org/file\n", encoding="utf-8")

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == []
        return ([], [])

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(app, ["crawl", "--urls-file", str(urls_file)])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["requested_urls"] == 1
    assert payload["accepted_urls"] == 0
    assert payload["rejected_urls"] == 1
    assert payload["fetched_pages"] == 0
    assert payload["failed_urls"] == 0
    assert payload["success_rate"] == 0.0
    assert payload["failure_rate"] == 0.0
    assert payload["rejection_rate"] == 1.0
    assert payload["mention_yield"] is None


def test_crawl_command_respects_domain_allowlist(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://allowed.example/post\nhttps://blocked.example/post\n",
        encoding="utf-8",
    )

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://allowed.example/post"]
        return ([], [])

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(
        app,
        [
            "crawl",
            "--urls-file",
            str(urls_file),
            "--allow-domain",
            "allowed.example",
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["accepted_urls"] == 1
    assert payload["rejected_urls"] == 1
    assert payload["rejections"][0]["url"] == "https://blocked.example/post"
    assert "not in the crawl allowlist" in payload["rejections"][0]["reason"]


def test_crawl_summary_command_returns_aggregated_metrics(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://example.org/scam\nhttps://example.org/empty\nhttps://example.org/fail\n",
        encoding="utf-8",
    )

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == [
            "https://example.org/scam",
            "https://example.org/empty",
            "https://example.org/fail",
        ]
        return (
            [
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/scam",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": (
                            "This phishing scam used wallet "
                            "0xffffffffffffffffffffffffffffffffffffffff"
                        ),
                        "fetched_at": "2026-04-25T00:00:00Z",
                    }
                ),
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/empty",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": "No addresses are present on this page.",
                        "fetched_at": "2026-04-25T00:00:01Z",
                    }
                ),
            ],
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

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(app, ["crawl-summary", "--urls-file", str(urls_file)])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["requested_urls"] == 3
    assert payload["accepted_urls"] == 3
    assert payload["rejected_urls"] == 0
    assert payload["fetched_pages"] == 2
    assert payload["failed_urls"] == 1
    assert payload["pages_with_mentions"] == 1
    assert payload["pages_without_mentions"] == 1
    assert payload["total_mentions"] == 1
    assert payload["success_rate"] == 2 / 3
    assert payload["failure_rate"] == 1 / 3
    assert payload["rejection_rate"] == 0.0
    assert payload["mention_yield"] == 0.5
    assert payload["labels_distribution"] == {"scam": 1}
    assert payload["networks_distribution"] == {"ETH": 1}
    assert payload["source_type_distribution"] == {"text": 2}
    assert payload["domains_distribution"] == {"example.org": 2}
    assert payload["domains_with_mentions_distribution"] == {"example.org": 1}
    assert payload["rejection_reasons_distribution"] == {}
    assert payload["failure_reasons_distribution"] == {"HTTP 404": 1}


def test_ingest_command_returns_aggregated_metrics_without_real_network(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "https://example.org/scam\nhttps://example.org/empty\n",
        encoding="utf-8",
    )

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/scam", "https://example.org/empty"]
        return (
            [
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/scam",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": (
                            "Reported phishing scam wallet "
                            "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
                        ),
                        "fetched_at": "2026-04-24T00:00:00Z",
                    }
                ),
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/empty",
                        "status_code": 200,
                        "content_type": "text/plain",
                        "source_type": "text",
                        "content": "No address here.",
                        "fetched_at": "2026-04-24T00:00:00Z",
                    }
                ),
            ],
            [],
        )

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(app, ["ingest", "--urls-file", str(urls_file)])
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["requested_urls"] == 2
    assert payload["accepted_urls"] == 2
    assert payload["fetched_pages"] == 2
    assert payload["pages_with_mentions"] == 1
    assert payload["total_mentions"] == 1
    assert payload["labels_distribution"] == {"scam": 1}
    assert payload["domains_distribution"] == {"example.org": 2}


def test_crawl_summary_reports_rejection_reasons_separately_from_failures(
    monkeypatch,
    tmp_path: Path,
) -> None:
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "ftp://example.org/file\nhttps://allowed.example/post\nhttps://blocked.example/post\n",
        encoding="utf-8",
    )

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://allowed.example/post"]
        return ([], [])

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    result = runner.invoke(
        app,
        [
            "crawl-summary",
            "--urls-file",
            str(urls_file),
            "--allow-domain",
            "allowed.example",
        ],
    )
    payload = json.loads(result.stdout)

    assert result.exit_code == 0
    assert payload["accepted_urls"] == 1
    assert payload["rejected_urls"] == 2
    assert payload["failed_urls"] == 0
    assert payload["success_rate"] == 0.0
    assert payload["failure_rate"] == 0.0
    assert payload["rejection_rate"] == 2 / 3
    assert payload["mention_yield"] is None
    assert payload["rejection_reasons_distribution"] == {
        "Domain `blocked.example` is not in the crawl allowlist": 1,
        "Unsupported URL scheme: ftp": 1,
    }
    assert payload["failure_reasons_distribution"] == {}
