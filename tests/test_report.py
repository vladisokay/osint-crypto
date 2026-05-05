from pathlib import Path

from alembic.config import Config

from alembic import command
from contexts.builder import build_address_mentions
from labeling import label_address_mentions
from report.generate import (
    build_markdown_report,
    build_report_run_payload,
    get_report_runtime_status,
    run_report_generation,
)
from storage import StorageService


def upgrade_database(database_url: str) -> None:
    config = Config("alembic.ini")
    config.set_main_option("script_location", str(Path("alembic").resolve()))
    config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(config, "head")


def test_generate_report_writes_markdown_file(tmp_path: Path) -> None:
    output_path = tmp_path / "generated_report.md"

    summary, exit_code = run_report_generation(output_path=output_path)

    assert exit_code == 0
    assert output_path.exists()
    content = output_path.read_text(encoding="utf-8")
    assert summary["storage_status"] == "disabled"
    assert summary["has_data"] is False
    assert summary["is_empty"] is True
    assert summary["total_fetch_attempts"] == 0
    assert summary["failed_fetches"] == 0
    assert summary["policy_rejections"] == 0
    assert summary["total_pages"] == 18
    assert summary["pages_with_mentions"] == 18
    assert summary["total_contexts"] == 18
    assert summary["unique_addresses"] == 18
    assert "# OSINT Crypto Address Labeling Report" in content
    assert "## Dataset Summary" in content
    assert "- Total fetch attempts: 0" in content
    assert "- Total pages: 18" in content
    assert "## Baseline Model Metrics" in content
    assert "## Ingestion Quality" in content
    assert "- Success rate: n/a" in content
    assert "## Discovery Run Analytics" in content
    assert "- Persisted discovery runs: 0" in content
    assert "- Latest discovery run: none" in content
    assert "## Site Crawl Run Analytics" in content
    assert "- Persisted site crawl runs: 0" in content
    assert "- Latest site crawl run: none" in content
    assert "## Source Breakdown" in content
    assert "### Source Types" in content
    assert "### Top Failure Reasons" in content
    assert "| none | 0 |" in content
    assert "### Top Rejection Reasons" in content
    assert "## Evidence Examples" in content
    assert "## Errors And Limitations" in content


def test_build_markdown_report_contains_high_risk_metrics_table() -> None:
    content = build_markdown_report()

    assert "### High-Risk Metrics" in content
    assert "| scam |" in content
    assert "| sanctions |" in content


def test_build_markdown_report_uses_live_storage_when_available(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "report.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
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
        storage_service.record_fetch_attempt(
            url="https://stored.example/donate",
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
        storage_service.record_discovery_run(
            registry_file="crawler/source_registry.example.json",
            total_sources=2,
            enabled_sources=1,
            discovered_seed_urls=3,
            unique_candidate_urls=2,
            new_seed_urls=1,
            skipped_existing_urls=1,
            requested_urls=1,
            accepted_urls=1,
            rejected_urls=0,
            fetched_pages=1,
            failed_urls=0,
            total_mentions=1,
            refetch_existing=False,
        )
        storage_service.record_site_crawl_run(
            seed_urls=["https://stored.example/start"],
            allow_domains=["stored.example"],
            max_depth=1,
            max_pages=10,
            discovered_urls=2,
            duplicate_urls_skipped=1,
            skipped_existing_urls=1,
            requested_urls=3,
            accepted_urls=2,
            rejected_urls=1,
            fetched_pages=1,
            failed_urls=1,
            pages_with_mentions=1,
            total_mentions=1,
            labels_distribution={"donation": 1},
            networks_distribution={"ETH": 1},
        )
    finally:
        storage_service.close()

    monkeypatch.setenv("DATABASE_URL", database_url)
    content = build_markdown_report()
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert "- Dataset scope: storage" in content
    assert "- Total fetch attempts: 3" in content
    assert "- Failed fetches: 1" in content
    assert "- Policy rejections: 1" in content
    assert "- Success rate: 0.333" in content
    assert "- Failure rate: 0.333" in content
    assert "- Rejection rate: 0.333" in content
    assert "- Mention yield: 1.000" in content
    assert "## Discovery Run Analytics" in content
    assert "- Persisted discovery runs: 1" in content
    assert "- Latest registry file: crawler/source_registry.example.json" in content
    assert "- Candidate URLs: 2" in content
    assert "- New seed URLs: 1" in content
    assert "- Dedup-skipped URLs: 1" in content
    assert "- Requested fetch URLs: 1" in content
    assert "- Fetched pages: 1" in content
    assert "- Total mentions from latest discovery run: 1" in content
    assert "- Latest run refetch-existing: no" in content
    assert "## Site Crawl Run Analytics" in content
    assert "- Persisted site crawl runs: 1" in content
    assert "- Latest site crawl run id:" in content
    assert "- Seed URLs: https://stored.example/start" in content
    assert "- Allow domains: stored.example" in content
    assert "- Max depth: 1" in content
    assert "- Max pages: 10" in content
    assert "- Discovered URLs: 2" in content
    assert "- Duplicate URLs skipped: 1" in content
    assert "- Storage-skipped existing URLs: 1" in content
    assert "- Requested URLs: 3" in content
    assert "- Accepted URLs: 2" in content
    assert "- Rejected URLs: 1" in content
    assert "- Fetched pages: 1" in content
    assert "- Failed URLs: 1" in content
    assert "- Pages with mentions: 1" in content
    assert "- Total mentions from latest site crawl run: 1" in content
    assert '- Label distribution: {"donation": 1}' in content
    assert '- Network distribution: {"ETH": 1}' in content
    assert "- Total pages: 1" in content
    assert "- Pages with mentions: 1" in content
    assert "- Total contexts: 1" in content
    assert "| text | 1 |" in content
    assert "| stored.example | 1 |" in content
    assert "| HTTP 404 | 1 |" in content
    assert "| Domain `blocked.example` is not in the crawl allowlist | 1 |" in content
    assert "Live storage summary does not use fixture matching." in content
    assert "https://stored.example/donate" in content


def test_report_runtime_status_reports_ready_for_migrated_storage(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "report_status.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    status = get_report_runtime_status()

    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert status["status"] == "ready"
    assert status["storage_configured"] is True
    assert status["schema_ready"] is True
    assert status["has_data"] is False
    assert status["is_empty"] is True
    assert status["database_url"] == database_url


def test_report_runtime_status_reports_data_presence_when_storage_is_populated(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "report_status_with_data.sqlite3"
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

    monkeypatch.setenv("DATABASE_URL", database_url)
    status = get_report_runtime_status()
    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert status["status"] == "ready"
    assert status["has_data"] is True
    assert status["is_empty"] is False


def test_build_markdown_report_requires_migrated_schema_when_database_url_is_set(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "report_unmigrated.sqlite3"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database_path}")

    try:
        build_markdown_report()
    except RuntimeError as exc:
        assert "make db-migrate" in str(exc)
    else:
        raise AssertionError("Report generation should fail without an applied schema.")
    finally:
        monkeypatch.delenv("DATABASE_URL", raising=False)


def test_run_report_generation_returns_structured_not_ready_status(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "report_unmigrated_runtime.sqlite3"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database_path}")

    summary, exit_code = run_report_generation()

    monkeypatch.delenv("DATABASE_URL", raising=False)

    assert exit_code == 1
    assert summary["status"] == "not_ready"
    assert summary["storage_configured"] is True
    assert summary["schema_ready"] is False
    assert summary["has_data"] is False
    assert summary["is_empty"] is True
    assert "make db-migrate" in summary["detail"]


def test_build_report_run_payload_merges_runtime_status_into_summary() -> None:
    payload, exit_code = build_report_run_payload(
        runtime_status={
            "status": "ready",
            "storage_configured": True,
            "schema_ready": True,
            "has_data": True,
            "is_empty": False,
            "database_url": "sqlite:///report.sqlite3",
            "detail": "Storage schema is ready.",
        },
        summary={
            "output_path": "report/generated_report.md",
            "scope": "storage",
            "total_fetch_attempts": 1,
            "successful_fetches": 1,
            "failed_fetches": 0,
            "policy_rejections": 0,
            "total_pages": 1,
            "pages_with_mentions": 1,
            "total_contexts": 1,
            "unique_addresses": 1,
            "unique_sources": 1,
            "discovery_runs_total": 0,
            "site_crawl_runs_total": 0,
            "examples_written": 1,
        },
    )

    assert exit_code == 0
    assert payload["storage_status"] == "ready"
    assert payload["has_data"] is True
    assert payload["is_empty"] is False
    assert payload["scope"] == "storage"
