from pathlib import Path

from alembic.config import Config
from fastapi.testclient import TestClient

import api.main
from alembic import command
from api.main import app
from crawler.fetcher import FetchedPage
from crawler.site import CrawlPolicyRejection, SiteCrawlResult

client = TestClient(app)


def upgrade_database(database_url: str) -> None:
    config = Config("alembic.ini")
    config.set_main_option("script_location", str(Path("alembic").resolve()))
    config.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(config, "head")


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_storage_health_endpoint_reports_disabled_without_database_url(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with TestClient(app) as local_client:
        response = local_client.get("/health/storage")

    payload = response.json()

    assert response.status_code == 200
    assert payload["status"] == "disabled"
    assert payload["storage_configured"] is False
    assert payload["schema_ready"] is False
    assert payload["has_data"] is False
    assert payload["is_empty"] is True


def test_score_endpoint_returns_labeled_results() -> None:
    response = client.post(
        "/score",
        json={
            "text": "This phishing scam used wallet 0x1111111111111111111111111111111111111111.",
            "source_url": "https://example.org/post",
        },
    )

    payload = response.json()

    assert response.status_code == 200
    assert payload["total_mentions"] == 1
    assert payload["pipeline_latency_ms"] >= 0
    assert payload["results"][0]["label"] == "scam"
    assert "phishing" in payload["results"][0]["matched_keywords"]


def test_score_endpoint_supports_html_input() -> None:
    response = client.post(
        "/score",
        json={
            "text": "<title>Donation page</title><p>Support us by donating to "
            "0x2222222222222222222222222222222222222222.</p>",
            "source_url": "https://charity.example/donate",
            "source_type": "html",
        },
    )

    payload = response.json()

    assert response.status_code == 200
    assert payload["source_type"] == "html"
    assert payload["pipeline_latency_ms"] >= 0
    assert payload["results"][0]["page_title"] == "Donation page"
    assert payload["results"][0]["label"] == "donation"


def test_metrics_summary_endpoint_returns_demo_dataset_summary(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with TestClient(app) as local_client:
        response = local_client.get("/metrics/summary")

    payload = response.json()

    assert response.status_code == 200
    assert payload["scope"] == "demo_dataset"
    assert payload["total_fetch_attempts"] == 0
    assert payload["successful_fetches"] == 0
    assert payload["failed_fetches"] == 0
    assert payload["policy_rejections"] == 0
    assert payload["total_pages"] == 18
    assert payload["pages_with_mentions"] == 18
    assert payload["total_contexts"] == 18
    assert payload["unique_addresses"] == 18
    assert payload["unique_sources"] == 18
    assert payload["success_rate"] is None
    assert payload["failure_rate"] is None
    assert payload["rejection_rate"] is None
    assert payload["mention_yield"] is None
    assert payload["labels_distribution"]["scam"] == 2


def test_storage_breakdown_endpoint_reports_disabled_without_database_url() -> None:
    response = client.get("/metrics/storage-breakdown")

    payload = response.json()

    assert response.status_code == 200
    assert payload["status"] == "disabled"
    assert payload["storage_configured"] is False
    assert payload["schema_ready"] is False
    assert payload["dataset_path"] is None
    assert payload["source_type_distribution"] is None
    assert payload["discovery_runs_total"] is None
    assert payload["latest_discovery_run"] is None
    assert payload["site_crawl_runs_total"] is None
    assert payload["latest_site_crawl_run"] is None
    assert payload["evidence_examples"] is None


def test_score_persists_results_and_live_summary_uses_storage(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "api.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    with TestClient(app) as local_client:
        storage_health_before_response = local_client.get("/health/storage")
        score_response = local_client.post(
            "/score",
            json={
                "text": "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
                "source_url": "https://stored.example/post",
            },
        )
        storage_health_after_response = local_client.get("/health/storage")
        metrics_response = local_client.get("/metrics/summary")
        breakdown_response = local_client.get("/metrics/storage-breakdown")

    storage_health_before_payload = storage_health_before_response.json()
    storage_health_after_payload = storage_health_after_response.json()
    score_payload = score_response.json()
    metrics_payload = metrics_response.json()
    breakdown_payload = breakdown_response.json()

    assert storage_health_before_response.status_code == 200
    assert storage_health_before_payload["status"] == "ready"
    assert storage_health_before_payload["schema_ready"] is True
    assert storage_health_before_payload["has_data"] is False
    assert storage_health_before_payload["is_empty"] is True
    assert storage_health_after_response.status_code == 200
    assert storage_health_after_payload["status"] == "ready"
    assert storage_health_after_payload["schema_ready"] is True
    assert storage_health_after_payload["has_data"] is True
    assert storage_health_after_payload["is_empty"] is False
    assert score_response.status_code == 200
    assert score_payload["total_mentions"] == 1
    assert score_payload["pipeline_latency_ms"] >= 0
    assert metrics_response.status_code == 200
    assert metrics_payload["scope"] == "storage"
    assert metrics_payload["total_fetch_attempts"] == 0
    assert metrics_payload["successful_fetches"] == 0
    assert metrics_payload["failed_fetches"] == 0
    assert metrics_payload["policy_rejections"] == 0
    assert metrics_payload["total_pages"] == 1
    assert metrics_payload["pages_with_mentions"] == 1
    assert metrics_payload["total_contexts"] == 1
    assert metrics_payload["unique_addresses"] == 1
    assert metrics_payload["unique_sources"] == 1
    assert metrics_payload["unique_domains"] == 1
    assert metrics_payload["success_rate"] is None
    assert metrics_payload["failure_rate"] is None
    assert metrics_payload["rejection_rate"] is None
    assert metrics_payload["mention_yield"] is None
    assert metrics_payload["labels_distribution"]["scam"] == 1
    assert breakdown_response.status_code == 200
    assert breakdown_payload["status"] == "ready"
    assert breakdown_payload["storage_configured"] is True
    assert breakdown_payload["schema_ready"] is True
    assert breakdown_payload["has_data"] is True
    assert breakdown_payload["is_empty"] is False
    assert breakdown_payload["dataset_path"] == database_url
    assert breakdown_payload["source_type_distribution"] == {"text": 1}
    assert breakdown_payload["top_domains_by_pages"] == {"stored.example": 1}
    assert breakdown_payload["top_domains_with_mentions"] == {"stored.example": 1}
    assert breakdown_payload["failure_reasons_distribution"] == {}
    assert breakdown_payload["rejection_reasons_distribution"] == {}
    assert breakdown_payload["discovery_runs_total"] == 0
    assert breakdown_payload["latest_discovery_run"] is None
    assert breakdown_payload["site_crawl_runs_total"] == 0
    assert breakdown_payload["latest_site_crawl_run"] is None
    assert len(breakdown_payload["evidence_examples"]) == 1
    assert breakdown_payload["evidence_examples"][0]["label"] == "scam"
    assert breakdown_payload["evidence_examples"][0]["source_url"] == "https://stored.example/post"

    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_storage_breakdown_endpoint_reports_latest_site_crawl_run(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "api_site_crawl.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    from storage import StorageService

    storage_service = StorageService(database_url)
    try:
        storage_service.record_site_crawl_run(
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
            networks_distribution={"ETH": 2},
        )
    finally:
        storage_service.close()

    try:
        with TestClient(app) as local_client:
            response = local_client.get("/metrics/storage-breakdown")
    finally:
        monkeypatch.delenv("DATABASE_URL", raising=False)

    payload = response.json()
    assert response.status_code == 200
    assert payload["site_crawl_runs_total"] == 1
    assert payload["latest_site_crawl_run"] is not None
    assert payload["latest_site_crawl_run"]["seed_urls"] == ["https://example.org/start"]
    assert payload["latest_site_crawl_run"]["requested_urls"] == 4
    assert payload["latest_site_crawl_run"]["pages_with_mentions"] == 1
    assert payload["latest_site_crawl_run"]["labels_distribution"] == {"scam": 1, "unknown": 1}
    assert payload["latest_site_crawl_run"]["networks_distribution"] == {"ETH": 2}


def test_storage_health_reports_not_ready_for_unmigrated_schema(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "api_unmigrated.sqlite3"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database_path}")

    try:
        with TestClient(app) as local_client:
            health_response = local_client.get("/health")
            storage_response = local_client.get("/health/storage")
            summary_response = local_client.get("/metrics/summary")
            breakdown_response = local_client.get("/metrics/storage-breakdown")
    finally:
        monkeypatch.delenv("DATABASE_URL", raising=False)

    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok"}
    assert storage_response.status_code == 503
    assert storage_response.json()["detail"]["status"] == "not_ready"
    assert storage_response.json()["detail"]["storage_configured"] is True
    assert storage_response.json()["detail"]["schema_ready"] is False
    assert storage_response.json()["detail"]["has_data"] is False
    assert storage_response.json()["detail"]["is_empty"] is True
    assert "make db-migrate" in storage_response.json()["detail"]["detail"]
    assert summary_response.status_code == 503
    assert "make db-migrate" in summary_response.json()["detail"]
    assert breakdown_response.status_code == 503
    assert breakdown_response.json()["detail"]["status"] == "not_ready"
    assert breakdown_response.json()["detail"]["storage_configured"] is True
    assert breakdown_response.json()["detail"]["schema_ready"] is False
    assert breakdown_response.json()["detail"]["dataset_path"] == f"sqlite:///{database_path}"
    assert breakdown_response.json()["detail"]["source_type_distribution"] is None
    assert breakdown_response.json()["detail"]["discovery_runs_total"] is None
    assert breakdown_response.json()["detail"]["site_crawl_runs_total"] is None
    assert "make db-migrate" in breakdown_response.json()["detail"]["detail"]


def test_crawl_site_endpoint_runs_and_persists_site_crawl_run(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "api_crawl_site.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    monkeypatch.setattr(
        api.main,
        "crawl_site",
        lambda *args, **kwargs: SiteCrawlResult(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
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
                        "fetched_at": "2026-04-30T00:00:00Z",
                    }
                )
            ],
            failures=[],
            rejections=[
                CrawlPolicyRejection(
                    url="https://blocked.example/post",
                    reason="Domain `blocked.example` is not in the crawl allowlist",
                    depth=1,
                    discovered_from="https://example.org/start",
                )
            ],
        ),
    )

    try:
        with TestClient(app) as local_client:
            response = local_client.post(
                "/crawl-site",
                json={
                    "seed_urls": ["https://example.org/start"],
                    "max_pages": 10,
                    "max_depth": 1,
                },
            )
            breakdown_response = local_client.get("/metrics/storage-breakdown")
    finally:
        monkeypatch.delenv("DATABASE_URL", raising=False)

    payload = response.json()
    breakdown_payload = breakdown_response.json()
    assert response.status_code == 200
    assert payload["run_id"] >= 1
    assert payload["requested_urls"] == 2
    assert payload["fetched_pages"] == 1
    assert payload["rejected_urls"] == 1
    assert payload["labels_distribution"] == {"scam": 1}
    assert breakdown_payload["latest_site_crawl_run"]["id"] == payload["run_id"]


def test_crawl_run_artifact_endpoint_returns_persisted_run_bundle(
    monkeypatch,
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "api_crawl_artifact.sqlite3"
    database_url = f"sqlite:///{database_path}"
    upgrade_database(database_url)
    monkeypatch.setenv("DATABASE_URL", database_url)

    from storage import StorageService

    storage_service = StorageService(database_url)
    try:
        mentions = api.main.build_address_mentions(
            content="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_url="https://example.org/start",
            source_type="text",
        )
        labels = api.main.label_address_mentions(mentions)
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
            discovered_urls=2,
            duplicate_urls_skipped=1,
            requested_urls=2,
            accepted_urls=1,
            rejected_urls=1,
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
            issue_summaries=[
                {
                    "issue_type": "rejection",
                    "url": "https://blocked.example/post",
                    "reason": "Domain `blocked.example` is not in the crawl allowlist",
                    "depth": 1,
                    "discovered_from": "https://example.org/start",
                }
            ],
        )
    finally:
        storage_service.close()

    try:
        with TestClient(app) as local_client:
            response = local_client.get(f"/crawl-runs/{run_id}/artifact")
    finally:
        monkeypatch.delenv("DATABASE_URL", raising=False)

    payload = response.json()
    assert response.status_code == 200
    assert payload["run"]["id"] == run_id
    assert payload["trace"]["pages"][0]["url"] == "https://example.org/start"
    assert payload["trace"]["rejections"][0]["url"] == "https://blocked.example/post"
    assert (
        payload["evidence_examples"][0]["address"]
        == "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    )
