from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from contexts.builder import build_address_mentions
from labeling import label_address_mentions
from storage.models import (
    Address,
    FetchAttempt,
    Label,
    Mention,
    Page,
    Prediction,
    Source,
)
from storage.repositories import StorageRepository, init_db
from storage.service import StorageService
from storage.status import (
    inspect_database_target,
    inspect_postgres_connection,
    inspect_storage_breakdown_view,
    inspect_storage_breakdowns,
    inspect_storage_examples,
    inspect_storage_runtime,
    inspect_storage_summary,
    inspect_storage_summary_view,
)


def make_repository() -> tuple[Session, StorageRepository]:
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)
    session = Session(engine)
    return session, StorageRepository(session)


def test_repository_creates_full_entity_chain() -> None:
    session, repository = make_repository()
    try:
        page = repository.get_or_create_page(
            "https://example.org/post/1",
            title="Incident report",
            raw_text="Phishing wallet report",
        )
        address = repository.get_or_create_address(
            value="0x1111111111111111111111111111111111111111",
            normalized_value="0x1111111111111111111111111111111111111111",
            network="ETH",
        )
        mention = repository.create_mention(
            page=page,
            address=address,
            evidence_text="Wallet linked to phishing activity.",
            source_type="text",
            start_offset=10,
            end_offset=52,
        )
        label = repository.create_label(
            mention=mention,
            label="scam",
            confidence=0.88,
            explanation="Matched phishing keyword.",
        )
        prediction = repository.create_prediction(
            mention=mention,
            label="scam",
            confidence=0.71,
            model_name="tfidf-logreg",
            model_version="0.1.0",
            explanation="Baseline model prediction.",
            scores={"scam": 0.71, "unknown": 0.09},
        )
        session.commit()

        assert page.id is not None
        assert address.id is not None
        assert mention.id is not None
        assert label.id is not None
        assert prediction.id is not None
        assert repository.count_all(Source) == 1
        assert repository.count_all(Page) == 1
        assert repository.count_all(Address) == 1
        assert repository.count_all(Mention) == 1
        assert repository.count_all(Label) == 1
        assert repository.count_all(Prediction) == 1
    finally:
        session.close()


def test_repository_reuses_source_page_and_address_records() -> None:
    session, repository = make_repository()
    try:
        first_page = repository.get_or_create_page("https://example.org/post/1")
        second_page = repository.get_or_create_page("https://example.org/post/1")
        first_address = repository.get_or_create_address(
            value="1BoatSLRHtKNngkdXEeobR76b53LETtpyT",
            normalized_value="1BoatSLRHtKNngkdXEeobR76b53LETtpyT",
            network="BTC",
        )
        second_address = repository.get_or_create_address(
            value="1BoatSLRHtKNngkdXEeobR76b53LETtpyT",
            normalized_value="1BoatSLRHtKNngkdXEeobR76b53LETtpyT",
            network="BTC",
        )
        session.commit()

        assert first_page.id == second_page.id
        assert first_address.id == second_address.id
        assert repository.count_all(Source) == 1
        assert repository.count_all(Page) == 1
        assert repository.count_all(Address) == 1
    finally:
        session.close()


def test_repository_lists_mentions_for_normalized_address() -> None:
    session, repository = make_repository()
    try:
        page = repository.get_or_create_page("https://example.org/post/2")
        address = repository.get_or_create_address(
            value="0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            normalized_value="0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            network="ETH",
        )
        repository.create_mention(
            page=page,
            address=address,
            evidence_text="Mention one",
            source_type="text",
            start_offset=1,
            end_offset=43,
        )
        repository.create_mention(
            page=page,
            address=address,
            evidence_text="Mention two",
            source_type="text",
            start_offset=45,
            end_offset=87,
        )
        session.commit()

        mentions = repository.list_mentions_for_address(
            "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        )

        assert len(mentions) == 2
        assert [mention.evidence_text for mention in mentions] == ["Mention one", "Mention two"]
    finally:
        session.close()


def test_postgres_compose_file_exists() -> None:
    assert Path("infra/docker-compose.yml").exists()


def test_repository_creates_fetch_attempt_records() -> None:
    session, repository = make_repository()
    try:
        success = repository.create_fetch_attempt(
            url="https://example.org/post",
            is_success=True,
            status_code=200,
            content_type="text/html",
            source_type="html",
        )
        failure = repository.create_fetch_attempt(
            url="https://example.org/missing",
            is_success=False,
            status_code=404,
            error="HTTP 404",
        )
        session.commit()

        assert success.id is not None
        assert failure.id is not None
        assert repository.count_all(FetchAttempt) == 2
        assert repository.count_all(Source) == 1
    finally:
        session.close()


def test_repository_creates_policy_rejection_fetch_attempt() -> None:
    session, repository = make_repository()
    try:
        rejection = repository.create_fetch_attempt(
            url="https://blocked.example/post",
            is_success=False,
            is_policy_rejection=True,
            source_type="rejected",
            error="Domain `blocked.example` is not in the crawl allowlist",
        )
        session.commit()

        assert rejection.id is not None
        assert rejection.is_success is False
        assert rejection.is_policy_rejection is True
        assert repository.count_all(FetchAttempt) == 1
        assert repository.count_all(Source) == 1
    finally:
        session.close()


def test_persist_score_skips_duplicate_mentions_for_same_page_and_offsets(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_idempotent.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
        mentions = [
            build_address_mentions(
                content=(
                    "This phishing scam used wallet "
                    "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
                ),
                source_url="https://stored.example/post",
                source_type="text",
            )[0]
        ]
        labels = label_address_mentions(mentions)

        storage_service.persist_score(
            source_url="https://stored.example/post",
            raw_text=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
        storage_service.persist_score(
            source_url="https://stored.example/post",
            raw_text=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_type="text",
            mentions=mentions,
            labels=labels,
        )

        summary = storage_service.get_summary()
    finally:
        storage_service.close()

    assert summary.total_pages == 1
    assert summary.pages_with_mentions == 1
    assert summary.total_contexts == 1
    assert summary.unique_addresses == 1
    assert summary.labels_distribution == {"scam": 1}


def test_clear_runtime_data_removes_persisted_rows_but_keeps_schema(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_clear.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
        mentions = build_address_mentions(
            content=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_url="https://stored.example/post",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://stored.example/post",
            raw_text=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_type="text",
            mentions=mentions,
            labels=labels,
        )
        before = storage_service.get_summary()
        after = storage_service.clear_runtime_data()
        presence = storage_service.get_data_presence()
    finally:
        storage_service.close()

    assert before.total_pages == 1
    assert before.total_contexts == 1
    assert after.total_pages == 0
    assert after.total_contexts == 0
    assert after.unique_addresses == 0
    assert after.labels_distribution == {}
    assert presence.has_data is False
    assert presence.is_empty is True


def test_split_new_page_urls_skips_already_persisted_pages(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_registry_dedup.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
        mentions = build_address_mentions(
            content=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_url="https://stored.example/post",
            source_type="text",
        )
        labels = label_address_mentions(mentions)
        storage_service.persist_score(
            source_url="https://stored.example/post",
            raw_text=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_type="text",
            mentions=mentions,
            labels=labels,
        )

        new_urls, skipped_urls = storage_service.split_new_page_urls(
            [
                "https://stored.example/post",
                "https://new.example/post",
                "https://stored.example/post",
            ]
        )
    finally:
        storage_service.close()

    assert new_urls == ["https://new.example/post"]
    assert skipped_urls == ["https://stored.example/post"]


def test_record_discovery_run_is_visible_in_storage_breakdown(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_discovery_runs.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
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
        breakdown = inspect_storage_breakdown_view(database_url)
    finally:
        storage_service.close()

    assert breakdown.status == "ready"
    assert breakdown.discovery_runs_total == 1
    assert breakdown.latest_discovery_run is not None
    assert breakdown.latest_discovery_run["registry_file"] == "crawler/source_registry.example.json"
    assert breakdown.latest_discovery_run["discovered_seed_urls"] == 3
    assert breakdown.latest_discovery_run["unique_candidate_urls"] == 2
    assert breakdown.latest_discovery_run["new_seed_urls"] == 1
    assert breakdown.latest_discovery_run["skipped_existing_urls"] == 1
    assert breakdown.latest_discovery_run["requested_urls"] == 1
    assert breakdown.latest_discovery_run["fetched_pages"] == 1
    assert breakdown.latest_discovery_run["total_mentions"] == 1


def test_record_site_crawl_run_is_visible_in_storage_breakdown(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_site_crawl_runs.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
        storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=4,
            duplicate_urls_skipped=2,
            skipped_existing_urls=1,
            requested_urls=5,
            accepted_urls=4,
            rejected_urls=1,
            fetched_pages=3,
            failed_urls=1,
            pages_with_mentions=2,
            total_mentions=3,
            labels_distribution={"scam": 2, "unknown": 1},
            networks_distribution={"ETH": 2, "BTC": 1},
        )
        breakdown = inspect_storage_breakdown_view(database_url)
    finally:
        storage_service.close()

    assert breakdown.status == "ready"
    assert breakdown.site_crawl_runs_total == 1
    assert breakdown.latest_site_crawl_run is not None
    assert breakdown.latest_site_crawl_run["seed_urls"] == ["https://example.org/start"]
    assert breakdown.latest_site_crawl_run["allow_domains"] == ["example.org"]
    assert breakdown.latest_site_crawl_run["max_depth"] == 1
    assert breakdown.latest_site_crawl_run["max_pages"] == 10
    assert breakdown.latest_site_crawl_run["discovered_urls"] == 4
    assert breakdown.latest_site_crawl_run["duplicate_urls_skipped"] == 2
    assert breakdown.latest_site_crawl_run["skipped_existing_urls"] == 1
    assert breakdown.latest_site_crawl_run["requested_urls"] == 5
    assert breakdown.latest_site_crawl_run["accepted_urls"] == 4
    assert breakdown.latest_site_crawl_run["rejected_urls"] == 1
    assert breakdown.latest_site_crawl_run["fetched_pages"] == 3
    assert breakdown.latest_site_crawl_run["failed_urls"] == 1
    assert breakdown.latest_site_crawl_run["pages_with_mentions"] == 2
    assert breakdown.latest_site_crawl_run["total_mentions"] == 3
    assert breakdown.latest_site_crawl_run["labels_distribution"] == {"scam": 2, "unknown": 1}
    assert breakdown.latest_site_crawl_run["networks_distribution"] == {"BTC": 1, "ETH": 2}


def test_list_recent_site_crawl_runs_returns_latest_first(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_site_crawl_runs_list.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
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
        runs = storage_service.list_recent_site_crawl_runs(limit=5)
    finally:
        storage_service.close()

    assert len(runs) == 2
    assert runs[0].seed_urls == ["https://example.org/second"]
    assert runs[1].seed_urls == ["https://example.org/first"]
    assert runs[0].id > runs[1].id


def test_get_site_crawl_run_by_id_returns_expected_run(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_site_crawl_run_by_id.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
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
        runs = storage_service.list_recent_site_crawl_runs(limit=1)
        run = storage_service.get_site_crawl_run_by_id(runs[0].id)
    finally:
        storage_service.close()

    assert run is not None
    assert run.id == runs[0].id
    assert run.seed_urls == ["https://example.org/one"]
    assert run.labels_distribution == {"scam": 1}
    assert run.networks_distribution == {"ETH": 1}


def test_list_site_crawl_run_pages_returns_page_level_trace(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_site_crawl_run_pages.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
        run_id = storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=2,
            duplicate_urls_skipped=0,
            requested_urls=2,
            accepted_urls=2,
            rejected_urls=0,
            fetched_pages=2,
            failed_urls=0,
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
        pages = storage_service.list_site_crawl_run_pages(run_id=run_id)
    finally:
        storage_service.close()

    assert len(pages) == 2
    assert pages[0].url == "https://example.org/start"
    assert pages[0].total_mentions == 2
    assert pages[0].labels_distribution == {"scam": 1, "unknown": 1}
    assert pages[0].networks_distribution == {"BTC": 1, "ETH": 1}
    assert pages[1].url == "https://example.org/empty"
    assert pages[1].total_mentions == 0


def test_list_site_crawl_run_issues_returns_failed_and_rejected_trace(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_site_crawl_run_issues.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
        run_id = storage_service.record_site_crawl_run(
            seed_urls=["https://example.org/start"],
            allow_domains=["example.org"],
            max_depth=1,
            max_pages=10,
            discovered_urls=3,
            duplicate_urls_skipped=0,
            requested_urls=3,
            accepted_urls=1,
            rejected_urls=1,
            fetched_pages=1,
            failed_urls=1,
            pages_with_mentions=1,
            total_mentions=1,
            labels_distribution={"scam": 1},
            networks_distribution={"ETH": 1},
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
        issues = storage_service.list_site_crawl_run_issues(run_id=run_id)
    finally:
        storage_service.close()

    assert len(issues) == 2
    assert issues[0].issue_type == "failure"
    assert issues[0].url == "https://example.org/fail"
    assert issues[0].status_code == 404
    assert issues[1].issue_type == "rejection"
    assert issues[1].url == "https://blocked.example/post"
    assert issues[1].depth == 1


def test_list_site_crawl_run_examples_returns_run_scoped_evidence(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_site_crawl_run_examples.sqlite3"
    database_url = f"sqlite:///{database_path}"
    storage_service = StorageService(database_url)
    try:
        storage_service.init_db()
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
        examples = storage_service.list_site_crawl_run_examples(run_id=run_id, limit=5)
    finally:
        storage_service.close()

    assert len(examples) == 1
    assert examples[0].label == "scam"
    assert examples[0].source_url == "https://example.org/start"
    assert examples[0].address == "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    assert "phishing scam" in examples[0].evidence_text


def test_inspect_storage_runtime_reports_disabled_without_database_url() -> None:
    status = inspect_storage_runtime(None)

    assert status.status == "disabled"
    assert status.storage_configured is False
    assert status.schema_ready is False
    assert status.has_data is False
    assert status.is_empty is True


def test_inspect_database_target_reports_disabled_without_database_url() -> None:
    status = inspect_database_target(None)

    assert status.status == "disabled"
    assert status.configured is False
    assert status.dialect is None
    assert status.driver is None
    assert status.is_postgres is False


def test_inspect_database_target_reports_postgres_url() -> None:
    status = inspect_database_target(
        "postgresql+psycopg://osint:osint@localhost:5432/osint"
    )

    assert status.status == "postgres"
    assert status.configured is True
    assert status.dialect == "postgresql"
    assert status.driver == "psycopg"
    assert status.is_postgres is True


def test_inspect_database_target_reports_non_postgres_url() -> None:
    status = inspect_database_target("sqlite:///C:/tmp/osint.sqlite3")

    assert status.status == "non_postgres"
    assert status.configured is True
    assert status.dialect == "sqlite"
    assert status.driver is None
    assert status.is_postgres is False


def test_inspect_postgres_connection_reports_disabled_without_database_url() -> None:
    status = inspect_postgres_connection(None)

    assert status.status == "disabled"
    assert status.configured is False
    assert status.can_connect is False
    assert status.server_version is None


def test_inspect_postgres_connection_rejects_non_postgres_url() -> None:
    status = inspect_postgres_connection("sqlite:///C:/tmp/osint.sqlite3")

    assert status.status == "non_postgres"
    assert status.configured is True
    assert status.can_connect is False
    assert status.server_version is None


def test_inspect_postgres_connection_reports_connected_state(monkeypatch) -> None:
    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def scalar(self, statement):
            return "PostgreSQL 16.2 on x86_64-pc-linux-musl"

    class FakeEngine:
        def connect(self):
            return FakeConnection()

        def dispose(self):
            return None

    monkeypatch.setattr(
        "storage.status.create_engine_from_url",
        lambda *_args, **_kwargs: FakeEngine(),
    )

    status = inspect_postgres_connection(
        "postgresql+psycopg://osint:osint@localhost:5432/osint"
    )

    assert status.status == "connected"
    assert status.configured is True
    assert status.can_connect is True
    assert status.is_postgres is True
    assert status.server_version is not None


def test_inspect_storage_runtime_reports_ready_when_storage_has_data(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_status.sqlite3"
    database_url = f"sqlite:///{database_path}"
    engine = create_engine(database_url)
    init_db(engine)
    session = Session(engine)
    try:
        repository = StorageRepository(session)
        page = repository.get_or_create_page(
            "https://example.org/post",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
        )
        address = repository.get_or_create_address(
            value="0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            normalized_value="0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            network="ETH",
        )
        mention = repository.create_mention(
            page=page,
            address=address,
            evidence_text=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_type="text",
            start_offset=0,
            end_offset=42,
        )
        repository.create_label(
            mention=mention,
            label="scam",
            confidence=0.9,
            explanation="Matched phishing keyword.",
        )
        session.commit()
    finally:
        session.close()
        engine.dispose()

    status = inspect_storage_runtime(database_url)

    assert status.status == "ready"
    assert status.storage_configured is True
    assert status.schema_ready is True
    assert status.has_data is True
    assert status.is_empty is False


def test_inspect_storage_summary_returns_labels_distribution_when_data_exists(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_summary.sqlite3"
    database_url = f"sqlite:///{database_path}"
    engine = create_engine(database_url)
    init_db(engine)
    session = Session(engine)
    try:
        repository = StorageRepository(session)
        page = repository.get_or_create_page(
            "https://example.org/post",
            raw_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
        )
        address = repository.get_or_create_address(
            value="0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            normalized_value="0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            network="ETH",
        )
        mention = repository.create_mention(
            page=page,
            address=address,
            evidence_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_type="text",
            start_offset=0,
            end_offset=42,
        )
        repository.create_label(
            mention=mention,
            label="donation",
            confidence=0.95,
            explanation="Matched donation keyword.",
        )
        session.commit()
    finally:
        session.close()
        engine.dispose()

    summary = inspect_storage_summary(database_url)

    assert summary is not None
    assert summary.total_pages == 1
    assert summary.pages_with_mentions == 1
    assert summary.total_contexts == 1
    assert summary.success_rate is None
    assert summary.failure_rate is None
    assert summary.rejection_rate is None
    assert summary.mention_yield is None
    assert summary.labels_distribution == {"donation": 1}


def test_inspect_storage_summary_returns_derived_ingestion_metrics(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_summary_ratios.sqlite3"
    database_url = f"sqlite:///{database_path}"
    engine = create_engine(database_url)
    init_db(engine)
    session = Session(engine)
    try:
        repository = StorageRepository(session)
        page = repository.get_or_create_page(
            "https://stored.example/donate",
            raw_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
        )
        address = repository.get_or_create_address(
            value="0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            normalized_value="0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            network="ETH",
        )
        mention = repository.create_mention(
            page=page,
            address=address,
            evidence_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_type="text",
            start_offset=0,
            end_offset=42,
        )
        repository.create_label(
            mention=mention,
            label="donation",
            confidence=0.95,
            explanation="Matched donation keyword.",
        )
        repository.create_fetch_attempt(
            url="https://stored.example/donate",
            is_success=True,
            status_code=200,
            content_type="text/plain",
            source_type="text",
        )
        repository.create_fetch_attempt(
            url="https://stored.example/missing",
            is_success=False,
            status_code=404,
            error="HTTP 404",
        )
        repository.create_fetch_attempt(
            url="https://blocked.example/post",
            is_success=False,
            is_policy_rejection=True,
            source_type="rejected",
            error="Domain `blocked.example` is not in the crawl allowlist",
        )
        session.commit()
    finally:
        session.close()
        engine.dispose()

    summary = inspect_storage_summary(database_url)

    assert summary is not None
    assert summary.total_fetch_attempts == 3
    assert summary.success_rate == 1 / 3
    assert summary.failure_rate == 1 / 3
    assert summary.rejection_rate == 1 / 3
    assert summary.mention_yield == 1.0


def test_inspect_storage_summary_view_returns_combined_ready_payload(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_summary_view.sqlite3"
    database_url = f"sqlite:///{database_path}"
    engine = create_engine(database_url)
    init_db(engine)
    session = Session(engine)
    try:
        repository = StorageRepository(session)
        page = repository.get_or_create_page(
            "https://stored.example/donate",
            raw_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
        )
        address = repository.get_or_create_address(
            value="0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            normalized_value="0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            network="ETH",
        )
        mention = repository.create_mention(
            page=page,
            address=address,
            evidence_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_type="text",
            start_offset=0,
            end_offset=42,
        )
        repository.create_label(
            mention=mention,
            label="donation",
            confidence=0.95,
            explanation="Matched donation keyword.",
        )
        session.commit()
    finally:
        session.close()
        engine.dispose()

    payload = inspect_storage_summary_view(database_url)

    assert payload.storage.status == "ready"
    assert payload.storage.has_data is True
    assert payload.summary is not None
    assert payload.summary.total_pages == 1
    assert payload.summary.pages_with_mentions == 1
    assert payload.summary.total_contexts == 1
    assert payload.summary.labels_distribution == {"donation": 1}


def test_inspect_storage_breakdowns_returns_live_storage_analytics(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_breakdowns.sqlite3"
    database_url = f"sqlite:///{database_path}"
    engine = create_engine(database_url)
    init_db(engine)
    session = Session(engine)
    try:
        repository = StorageRepository(session)
        page = repository.get_or_create_page(
            "https://stored.example/donate",
            raw_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_type="text",
        )
        address = repository.get_or_create_address(
            value="0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            normalized_value="0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            network="ETH",
        )
        mention = repository.create_mention(
            page=page,
            address=address,
            evidence_text="Support us by donating to 0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.",
            source_type="text",
            start_offset=0,
            end_offset=42,
        )
        repository.create_label(
            mention=mention,
            label="donation",
            confidence=0.95,
            explanation="Matched donation keyword.",
        )
        repository.create_fetch_attempt(
            url="https://stored.example/donate",
            is_success=True,
            status_code=200,
            content_type="text/plain",
            source_type="text",
        )
        repository.create_fetch_attempt(
            url="https://stored.example/missing",
            is_success=False,
            status_code=404,
            error="HTTP 404",
        )
        repository.create_fetch_attempt(
            url="https://blocked.example/post",
            is_success=False,
            is_policy_rejection=True,
            source_type="rejected",
            error="Domain `blocked.example` is not in the crawl allowlist",
        )
        session.commit()
    finally:
        session.close()
        engine.dispose()

    breakdowns = inspect_storage_breakdowns(database_url)

    assert breakdowns is not None
    assert breakdowns.source_type_distribution == {"text": 1}
    assert breakdowns.top_domains_by_pages == {"stored.example": 1}
    assert breakdowns.top_domains_with_mentions == {"stored.example": 1}
    assert breakdowns.failure_reasons_distribution == {"HTTP 404": 1}
    assert breakdowns.rejection_reasons_distribution == {
        "Domain `blocked.example` is not in the crawl allowlist": 1
    }
    assert breakdowns.site_crawl_runs_total == 0
    assert breakdowns.latest_site_crawl_run is None


def test_inspect_storage_examples_returns_read_only_evidence_preview(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_examples.sqlite3"
    database_url = f"sqlite:///{database_path}"
    engine = create_engine(database_url)
    init_db(engine)
    session = Session(engine)
    try:
        repository = StorageRepository(session)
        page = repository.get_or_create_page(
            "https://stored.example/post",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
        )
        address = repository.get_or_create_address(
            value="0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            normalized_value="0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            network="ETH",
        )
        mention = repository.create_mention(
            page=page,
            address=address,
            evidence_text=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_type="text",
            start_offset=0,
            end_offset=42,
        )
        repository.create_label(
            mention=mention,
            label="scam",
            confidence=0.9,
            explanation="Matched phishing keyword.",
        )
        session.commit()
    finally:
        session.close()
        engine.dispose()

    examples = inspect_storage_examples(database_url, limit=5)

    assert examples is not None
    assert len(examples) == 1
    assert examples[0].label == "scam"
    assert examples[0].source_url == "https://stored.example/post"
    assert examples[0].address == "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    assert "phishing scam" in examples[0].evidence_text


def test_inspect_storage_breakdown_view_returns_combined_ready_payload(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "storage_breakdown_view.sqlite3"
    database_url = f"sqlite:///{database_path}"
    engine = create_engine(database_url)
    init_db(engine)
    session = Session(engine)
    try:
        repository = StorageRepository(session)
        page = repository.get_or_create_page(
            "https://stored.example/post",
            raw_text="This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            source_type="text",
        )
        address = repository.get_or_create_address(
            value="0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            normalized_value="0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            network="ETH",
        )
        mention = repository.create_mention(
            page=page,
            address=address,
            evidence_text=(
                "This phishing scam used wallet "
                "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
            ),
            source_type="text",
            start_offset=0,
            end_offset=42,
        )
        repository.create_label(
            mention=mention,
            label="scam",
            confidence=0.9,
            explanation="Matched phishing keyword.",
        )
        repository.create_fetch_attempt(
            url="https://stored.example/post",
            is_success=True,
            status_code=200,
            content_type="text/plain",
            source_type="text",
        )
        session.commit()
    finally:
        session.close()
        engine.dispose()

    payload = inspect_storage_breakdown_view(database_url)

    assert payload.status == "ready"
    assert payload.storage_configured is True
    assert payload.schema_ready is True
    assert payload.has_data is True
    assert payload.is_empty is False
    assert payload.dataset_path == database_url
    assert payload.source_type_distribution == {"text": 1}
    assert payload.top_domains_by_pages == {"stored.example": 1}
    assert payload.top_domains_with_mentions == {"stored.example": 1}
    assert payload.failure_reasons_distribution == {}
    assert payload.rejection_reasons_distribution == {}
    assert payload.site_crawl_runs_total == 0
    assert payload.latest_site_crawl_run is None
    assert payload.evidence_examples is not None
    assert len(payload.evidence_examples) == 1
    assert payload.evidence_examples[0].label == "scam"
