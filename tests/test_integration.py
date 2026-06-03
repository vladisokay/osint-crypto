import json
from pathlib import Path

from alembic.config import Config
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import cli.main
from alembic import command
from api.main import app as api_app
from cli.main import app as cli_app
from crawler import DiscoveredSeed
from crawler.fetcher import FetchedPage, FetchFailure
from report.generate import run_report_generation

runner = CliRunner()


def upgrade_database(database_url: str) -> None:
    config = Config("alembic.ini")
    config.set_main_option("script_location", str(Path("alembic").resolve()))
    config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(config, "head")


def test_end_to_end_crawl_persist_api_summary_and_report(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "integration.sqlite3"
    database_url = f"sqlite:///{database_path}"
    urls_file = tmp_path / "urls.txt"
    report_output = tmp_path / "integration_report.md"

    upgrade_database(database_url)
    urls_file.write_text(
        "https://example.org/post\nhttps://example.org/missing\n",
        encoding="utf-8",
    )

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/post", "https://example.org/missing"]
        return (
            [
                FetchedPage.model_validate(
                    {
                        "url": "https://example.org/post",
                        "status_code": 200,
                        "content_type": "text/html",
                        "source_type": "html",
                        "content": (
                            "<title>Incident report</title><p>This phishing scam used wallet "
                            "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.</p>"
                        ),
                        "fetched_at": "2026-04-28T12:00:00Z",
                    }
                )
            ],
            [
                FetchFailure.model_validate(
                    {
                        "url": "https://example.org/missing",
                        "error": "HTTP 404",
                        "status_code": 404,
                    }
                )
            ],
        )

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)
    monkeypatch.setenv("DATABASE_URL", database_url)

    crawl_result = runner.invoke(
        cli_app,
        ["crawl", "--urls-file", str(urls_file)],
        env={"DATABASE_URL": database_url},
    )
    crawl_payload = json.loads(crawl_result.stdout)

    assert crawl_result.exit_code == 0
    assert crawl_payload["fetched_pages"] == 1
    assert crawl_payload["failed_urls"] == 1
    assert crawl_payload["results"][0]["results"][0]["label"] == "scam"

    with TestClient(api_app) as client:
        storage_health_response = client.get("/health/storage")
        summary_response = client.get("/metrics/summary")

    storage_health_payload = storage_health_response.json()
    summary_payload = summary_response.json()

    assert storage_health_response.status_code == 200
    assert storage_health_payload["status"] == "ready"
    assert storage_health_payload["schema_ready"] is True
    assert storage_health_payload["has_data"] is True
    assert storage_health_payload["is_empty"] is False

    assert summary_response.status_code == 200
    assert summary_payload["scope"] == "storage"
    assert summary_payload["total_fetch_attempts"] == 2
    assert summary_payload["successful_fetches"] == 1
    assert summary_payload["failed_fetches"] == 1
    assert summary_payload["policy_rejections"] == 0
    assert summary_payload["total_pages"] == 1
    assert summary_payload["pages_with_mentions"] == 1
    assert summary_payload["total_contexts"] == 1
    assert summary_payload["labels_distribution"] == {"scam": 1}

    report_summary, exit_code = run_report_generation(output_path=report_output)
    report_content = report_output.read_text(encoding="utf-8")

    assert exit_code == 0
    assert report_summary["scope"] == "storage"
    assert report_summary["storage_status"] == "ready"
    assert report_summary["has_data"] is True
    assert report_summary["is_empty"] is False
    assert report_output.exists()
    assert "- Режим данных: хранилище" in report_content
    assert "- Попыток загрузки страниц: 2" in report_content
    assert "- Ошибок загрузки: 1" in report_content
    assert "https://example.org/post" in report_content

    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_end_to_end_rejections_and_failures_are_visible_in_api_and_report(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "integration_observability.sqlite3"
    database_url = f"sqlite:///{database_path}"
    urls_file = tmp_path / "urls_observability.txt"
    report_output = tmp_path / "integration_observability_report.md"

    upgrade_database(database_url)
    urls_file.write_text(
        "ftp://blocked.example/file\nhttps://example.org/missing\n",
        encoding="utf-8",
    )

    def fake_fetch_open_pages(urls: list[str]):
        assert urls == ["https://example.org/missing"]
        return (
            [],
            [
                FetchFailure.model_validate(
                    {
                        "url": "https://example.org/missing",
                        "error": "HTTP 404",
                        "status_code": 404,
                    }
                )
            ],
        )

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)
    monkeypatch.setenv("DATABASE_URL", database_url)

    crawl_result = runner.invoke(
        cli_app,
        ["crawl-summary", "--urls-file", str(urls_file)],
        env={"DATABASE_URL": database_url},
    )
    crawl_payload = json.loads(crawl_result.stdout)

    assert crawl_result.exit_code == 0
    assert crawl_payload["requested_urls"] == 2
    assert crawl_payload["accepted_urls"] == 1
    assert crawl_payload["rejected_urls"] == 1
    assert crawl_payload["fetched_pages"] == 0
    assert crawl_payload["failed_urls"] == 1
    assert crawl_payload["rejection_reasons_distribution"] == {
        "Unsupported URL scheme: ftp": 1
    }
    assert crawl_payload["failure_reasons_distribution"] == {"HTTP 404": 1}

    with TestClient(api_app) as client:
        storage_health_response = client.get("/health/storage")
        summary_response = client.get("/metrics/summary")

    storage_health_payload = storage_health_response.json()
    summary_payload = summary_response.json()

    assert storage_health_response.status_code == 200
    assert storage_health_payload["status"] == "ready"
    assert storage_health_payload["has_data"] is True
    assert storage_health_payload["is_empty"] is False

    assert summary_response.status_code == 200
    assert summary_payload["scope"] == "storage"
    assert summary_payload["total_fetch_attempts"] == 2
    assert summary_payload["successful_fetches"] == 0
    assert summary_payload["failed_fetches"] == 1
    assert summary_payload["policy_rejections"] == 1
    assert summary_payload["total_pages"] == 0
    assert summary_payload["pages_with_mentions"] == 0
    assert summary_payload["total_contexts"] == 0
    assert summary_payload["labels_distribution"] == {}

    report_summary, exit_code = run_report_generation(output_path=report_output)
    report_content = report_output.read_text(encoding="utf-8")

    assert exit_code == 0
    assert report_summary["scope"] == "storage"
    assert report_summary["storage_status"] == "ready"
    assert report_summary["has_data"] is True
    assert report_summary["is_empty"] is False
    assert report_output.exists()
    assert "| HTTP 404 | 1 |" in report_content
    assert "| Unsupported URL scheme: ftp | 1 |" in report_content
    assert "- Попыток загрузки страниц: 2" in report_content
    assert "- Ошибок загрузки: 1" in report_content
    assert "- Отклонений по политике: 1" in report_content

    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_end_to_end_score_persist_api_summary_and_report(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "integration_score.sqlite3"
    database_url = f"sqlite:///{database_path}"
    report_output = tmp_path / "integration_score_report.md"

    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    score_result = runner.invoke(
        cli_app,
        [
            "score",
            "--text",
            "Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            "--source-url",
            "https://stored.example/donate",
        ],
        env={"DATABASE_URL": database_url},
    )
    score_payload = json.loads(score_result.stdout)

    assert score_result.exit_code == 0
    assert score_payload["total_mentions"] == 1
    assert score_payload["results"][0]["label"] == "donation"

    with TestClient(api_app) as client:
        storage_health_response = client.get("/health/storage")
        summary_response = client.get("/metrics/summary")

    storage_health_payload = storage_health_response.json()
    summary_payload = summary_response.json()

    assert storage_health_response.status_code == 200
    assert storage_health_payload["status"] == "ready"
    assert storage_health_payload["schema_ready"] is True
    assert storage_health_payload["has_data"] is True
    assert storage_health_payload["is_empty"] is False

    assert summary_response.status_code == 200
    assert summary_payload["scope"] == "storage"
    assert summary_payload["total_fetch_attempts"] == 0
    assert summary_payload["successful_fetches"] == 0
    assert summary_payload["failed_fetches"] == 0
    assert summary_payload["policy_rejections"] == 0
    assert summary_payload["total_pages"] == 1
    assert summary_payload["pages_with_mentions"] == 1
    assert summary_payload["total_contexts"] == 1
    assert summary_payload["unique_addresses"] == 1
    assert summary_payload["labels_distribution"] == {"donation": 1}

    report_summary, exit_code = run_report_generation(output_path=report_output)
    report_content = report_output.read_text(encoding="utf-8")

    assert exit_code == 0
    assert report_summary["scope"] == "storage"
    assert report_summary["storage_status"] == "ready"
    assert report_summary["has_data"] is True
    assert report_summary["is_empty"] is False
    assert report_output.exists()
    assert "- Режим данных: хранилище" in report_content
    assert "- Попыток загрузки страниц: 0" in report_content
    assert "- Страниц: 1" in report_content
    assert "| donation | 1 |" in report_content
    assert "https://stored.example/donate" in report_content

    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_end_to_end_storage_workflow_cli_sequence(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "integration_storage_workflow.sqlite3"
    database_url = f"sqlite:///{database_path}"

    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    storage_check_result = runner.invoke(
        cli_app,
        ["storage-check"],
        env={"DATABASE_URL": database_url},
    )
    storage_check_payload = json.loads(storage_check_result.stdout)

    assert storage_check_result.exit_code == 0
    assert storage_check_payload["status"] == "ready"
    assert storage_check_payload["has_data"] is False
    assert storage_check_payload["is_empty"] is True

    storage_smoke_result = runner.invoke(
        cli_app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    storage_smoke_payload = json.loads(storage_smoke_result.stdout)

    assert storage_smoke_result.exit_code == 0
    assert storage_smoke_payload["status"] == "ok"
    assert storage_smoke_payload["before"]["storage"]["status"] == "ready"
    assert storage_smoke_payload["before"]["storage"]["has_data"] is False
    assert storage_smoke_payload["after"]["storage"]["has_data"] is True
    assert storage_smoke_payload["after"]["storage"]["is_empty"] is False
    assert storage_smoke_payload["persisted"]["total_mentions"] == 1
    assert storage_smoke_payload["delta"]["total_pages"] == 1
    assert storage_smoke_payload["delta"]["pages_with_mentions"] == 1
    assert storage_smoke_payload["delta"]["total_contexts"] == 1

    storage_summary_result = runner.invoke(
        cli_app,
        ["storage-summary"],
        env={"DATABASE_URL": database_url},
    )
    storage_summary_payload = json.loads(storage_summary_result.stdout)

    assert storage_summary_result.exit_code == 0
    assert storage_summary_payload["storage"]["status"] == "ready"
    assert storage_summary_payload["storage"]["has_data"] is True
    assert storage_summary_payload["storage"]["is_empty"] is False
    assert storage_summary_payload["summary"]["total_pages"] == 1
    assert storage_summary_payload["summary"]["pages_with_mentions"] == 1
    assert storage_summary_payload["summary"]["total_contexts"] == 1
    assert storage_summary_payload["summary"]["unique_addresses"] == 1
    assert storage_summary_payload["summary"]["labels_distribution"] == {"scam": 1}

    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_end_to_end_api_smoke_cli_sequence(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "integration_api_workflow.sqlite3"
    database_url = f"sqlite:///{database_path}"

    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    storage_smoke_result = runner.invoke(
        cli_app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    storage_smoke_payload = json.loads(storage_smoke_result.stdout)

    assert storage_smoke_result.exit_code == 0
    assert storage_smoke_payload["status"] == "ok"
    assert storage_smoke_payload["after"]["storage"]["has_data"] is True

    api_smoke_result = runner.invoke(
        cli_app,
        ["api-smoke"],
        env={"DATABASE_URL": database_url},
    )
    api_smoke_payload = json.loads(api_smoke_result.stdout)

    assert api_smoke_result.exit_code == 0
    assert api_smoke_payload["status"] == "ok"
    assert api_smoke_payload["endpoints"]["health_storage"]["status_code"] == 200
    assert api_smoke_payload["endpoints"]["health_storage"]["body"]["status"] == "ready"
    assert api_smoke_payload["endpoints"]["metrics_summary"]["status_code"] == 200
    assert (
        api_smoke_payload["endpoints"]["metrics_summary"]["body"]["total_contexts"] == 1
    )
    assert api_smoke_payload["endpoints"]["metrics_storage_breakdown"]["status_code"] == 200
    assert (
        api_smoke_payload["endpoints"]["metrics_storage_breakdown"]["body"]["status"]
        == "ready"
    )

    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_end_to_end_report_smoke_cli_sequence(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "integration_report_workflow.sqlite3"
    database_url = f"sqlite:///{database_path}"
    report_output = tmp_path / "report_workflow.md"

    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    storage_smoke_result = runner.invoke(
        cli_app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    storage_smoke_payload = json.loads(storage_smoke_result.stdout)

    assert storage_smoke_result.exit_code == 0
    assert storage_smoke_payload["status"] == "ok"
    assert storage_smoke_payload["after"]["storage"]["has_data"] is True

    report_smoke_result = runner.invoke(
        cli_app,
        ["report-smoke", "--output", str(report_output)],
        env={"DATABASE_URL": database_url},
    )
    report_smoke_payload = json.loads(report_smoke_result.stdout)

    assert report_smoke_result.exit_code == 0
    assert report_smoke_payload["status"] == "ok"
    assert report_smoke_payload["report"]["scope"] == "storage"
    assert report_smoke_payload["report"]["storage_status"] == "ready"
    assert report_smoke_payload["report"]["has_data"] is True
    assert report_output.exists()
    assert "Отчет по разметке криптоадресов" in report_output.read_text(
        encoding="utf-8"
    )

    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_end_to_end_repeated_storage_smoke_stays_stable(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "integration_repeated_storage_smoke.sqlite3"
    database_url = f"sqlite:///{database_path}"

    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    first_result = runner.invoke(
        cli_app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    first_payload = json.loads(first_result.stdout)

    second_result = runner.invoke(
        cli_app,
        ["storage-smoke"],
        env={"DATABASE_URL": database_url},
    )
    second_payload = json.loads(second_result.stdout)

    assert first_result.exit_code == 0
    assert second_result.exit_code == 0
    assert first_payload["after"]["summary"]["total_pages"] == 1
    assert first_payload["after"]["summary"]["total_contexts"] == 1
    assert second_payload["before"]["summary"]["total_pages"] == 1
    assert second_payload["after"]["summary"]["total_pages"] == 1
    assert second_payload["after"]["summary"]["total_contexts"] == 1
    assert second_payload["delta"]["total_pages"] == 0
    assert second_payload["delta"]["total_contexts"] == 0

    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_end_to_end_discover_ingest_persists_discovery_run_breakdown(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "integration_discovery.sqlite3"
    database_url = f"sqlite:///{database_path}"
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(
        '[{"name":"Approved feed","kind":"rss","url":"https://feeds.example/rss.xml","enabled":true}]',
        encoding="utf-8",
    )

    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(
        cli.main,
        "discover_seed_urls",
        lambda sources, max_urls_per_source=20: (
            [
                DiscoveredSeed(
                    source_name=sources[0].name,
                    source_kind=sources[0].kind,
                    source_url=sources[0].url,
                    discovered_url="https://example.org/post",
                )
            ],
            [],
        ),
    )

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
                            "This phishing scam used wallet "
                            "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
                        ),
                        "fetched_at": "2026-04-29T12:00:00Z",
                    }
                )
            ],
            [],
        )

    monkeypatch.setattr(cli.main, "fetch_open_pages", fake_fetch_open_pages)

    discover_result = runner.invoke(
        cli_app,
        ["discover-ingest", "--registry-file", str(registry_file)],
        env={"DATABASE_URL": database_url},
    )
    discover_payload = json.loads(discover_result.stdout)

    assert discover_result.exit_code == 0
    assert discover_payload["discovered_seed_urls"] == 1
    assert discover_payload["ingest"]["fetched_pages"] == 1

    with TestClient(api_app) as client:
        breakdown_response = client.get("/metrics/storage-breakdown")

    breakdown_payload = breakdown_response.json()

    assert breakdown_response.status_code == 200
    assert breakdown_payload["status"] == "ready"
    assert breakdown_payload["discovery_runs_total"] == 1
    assert breakdown_payload["latest_discovery_run"] is not None
    assert breakdown_payload["latest_discovery_run"]["registry_file"] == str(registry_file)
    assert breakdown_payload["latest_discovery_run"]["discovered_seed_urls"] == 1
    assert breakdown_payload["latest_discovery_run"]["requested_urls"] == 1
    assert breakdown_payload["latest_discovery_run"]["fetched_pages"] == 1
    assert breakdown_payload["latest_discovery_run"]["total_mentions"] == 1

    monkeypatch.delenv("DATABASE_URL", raising=False)
