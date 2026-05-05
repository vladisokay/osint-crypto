"""Shared runtime status helpers for storage-backed entrypoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from storage.repositories import create_engine_from_url
from storage.service import StorageService


@dataclass(frozen=True)
class StorageRuntimeStatus:
    """Normalized runtime status for storage-backed workflows."""

    status: str
    storage_configured: bool
    schema_ready: bool
    has_data: bool
    is_empty: bool
    database_url: str | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict representation."""

        return asdict(self)


@dataclass(frozen=True)
class DatabaseTargetStatus:
    """Normalized runtime view of the configured database target."""

    status: str
    database_url: str | None
    configured: bool
    dialect: str | None
    driver: str | None
    is_postgres: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict representation."""

        return asdict(self)


@dataclass(frozen=True)
class DatabaseConnectionStatus:
    """Normalized runtime view of a PostgreSQL connectivity check."""

    status: str
    database_url: str | None
    configured: bool
    dialect: str | None
    driver: str | None
    is_postgres: bool
    can_connect: bool
    server_version: str | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict representation."""

        return asdict(self)


@dataclass(frozen=True)
class StorageSummaryPayload:
    """Compact JSON-friendly storage summary payload."""

    total_fetch_attempts: int
    successful_fetches: int
    failed_fetches: int
    policy_rejections: int
    total_pages: int
    pages_with_mentions: int
    total_contexts: int
    unique_addresses: int
    unique_sources: int
    unique_domains: int
    success_rate: float | None
    failure_rate: float | None
    rejection_rate: float | None
    mention_yield: float | None
    labels_distribution: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict representation."""

        return asdict(self)


@dataclass(frozen=True)
class StorageSummaryViewPayload:
    """Combined storage summary view shared by CLI read-only flows."""

    storage: StorageRuntimeStatus
    summary: StorageSummaryPayload | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict representation."""

        payload = asdict(self)
        storage = payload.get("storage")
        if storage is not None and not isinstance(storage, dict):
            payload["storage"] = asdict(storage)
        summary = payload.get("summary")
        if summary is not None and not isinstance(summary, dict):
            payload["summary"] = asdict(summary)
        return payload


@dataclass(frozen=True)
class StorageBreakdownPayload:
    """Compact JSON-friendly storage analytics breakdown payload."""

    source_type_distribution: dict[str, int]
    top_domains_by_pages: dict[str, int]
    top_domains_with_mentions: dict[str, int]
    rejection_reasons_distribution: dict[str, int]
    failure_reasons_distribution: dict[str, int]
    discovery_runs_total: int
    latest_discovery_run: dict[str, object] | None
    site_crawl_runs_total: int
    latest_site_crawl_run: dict[str, object] | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict representation."""

        return asdict(self)


@dataclass(frozen=True)
class StorageEvidenceExamplePayload:
    """Compact JSON-friendly stored evidence example payload."""

    label: str
    source_url: str
    address: str
    evidence_text: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict representation."""

        return asdict(self)


@dataclass(frozen=True)
class StorageBreakdownViewPayload:
    """Combined storage breakdown view shared by CLI and API."""

    status: str
    storage_configured: bool
    schema_ready: bool
    has_data: bool
    is_empty: bool
    dataset_path: str | None
    source_type_distribution: dict[str, int] | None
    top_domains_by_pages: dict[str, int] | None
    top_domains_with_mentions: dict[str, int] | None
    rejection_reasons_distribution: dict[str, int] | None
    failure_reasons_distribution: dict[str, int] | None
    discovery_runs_total: int | None
    latest_discovery_run: dict[str, object] | None
    site_crawl_runs_total: int | None
    latest_site_crawl_run: dict[str, object] | None
    evidence_examples: list[StorageEvidenceExamplePayload] | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict representation."""

        payload = asdict(self)
        examples = payload.get("evidence_examples")
        if examples is None:
            return payload
        payload["evidence_examples"] = [
            example if isinstance(example, dict) else asdict(example)
            for example in examples
        ]
        return payload


def inspect_database_target(database_url: str | None) -> DatabaseTargetStatus:
    """Inspect the configured database target without opening a connection."""

    if not database_url:
        return DatabaseTargetStatus(
            status="disabled",
            database_url=None,
            configured=False,
            dialect=None,
            driver=None,
            is_postgres=False,
            detail="DATABASE_URL is not configured.",
        )

    try:
        parsed_url = make_url(database_url)
    except Exception as exc:  # pragma: no cover - defensive parse guard
        return DatabaseTargetStatus(
            status="invalid",
            database_url=database_url,
            configured=True,
            dialect=None,
            driver=None,
            is_postgres=False,
            detail=f"Failed to parse DATABASE_URL: {exc}",
        )

    drivername = parsed_url.drivername
    dialect = drivername.split("+", maxsplit=1)[0]
    driver = drivername.split("+", maxsplit=1)[1] if "+" in drivername else None
    is_postgres = dialect == "postgresql"

    return DatabaseTargetStatus(
        status="postgres" if is_postgres else "non_postgres",
        database_url=database_url,
        configured=True,
        dialect=dialect,
        driver=driver,
        is_postgres=is_postgres,
        detail=(
            "DATABASE_URL points to PostgreSQL."
            if is_postgres
            else "DATABASE_URL does not point to PostgreSQL."
        ),
    )


def inspect_postgres_connection(database_url: str | None) -> DatabaseConnectionStatus:
    """Inspect whether the configured PostgreSQL target is actually reachable."""

    target = inspect_database_target(database_url)
    if target.status == "disabled":
        return DatabaseConnectionStatus(
            status="disabled",
            database_url=target.database_url,
            configured=target.configured,
            dialect=target.dialect,
            driver=target.driver,
            is_postgres=target.is_postgres,
            can_connect=False,
            server_version=None,
            detail=target.detail,
        )
    if target.status == "invalid":
        return DatabaseConnectionStatus(
            status="invalid",
            database_url=target.database_url,
            configured=target.configured,
            dialect=target.dialect,
            driver=target.driver,
            is_postgres=target.is_postgres,
            can_connect=False,
            server_version=None,
            detail=target.detail,
        )
    if not target.is_postgres:
        return DatabaseConnectionStatus(
            status="non_postgres",
            database_url=target.database_url,
            configured=target.configured,
            dialect=target.dialect,
            driver=target.driver,
            is_postgres=False,
            can_connect=False,
            server_version=None,
            detail=target.detail,
        )

    engine = create_engine_from_url(target.database_url)
    try:
        with engine.connect() as connection:
            version = connection.scalar(text("SELECT version()"))
    except SQLAlchemyError as exc:
        return DatabaseConnectionStatus(
            status="connection_failed",
            database_url=target.database_url,
            configured=target.configured,
            dialect=target.dialect,
            driver=target.driver,
            is_postgres=target.is_postgres,
            can_connect=False,
            server_version=None,
            detail=f"Failed to connect to PostgreSQL: {exc}",
        )
    finally:
        engine.dispose()

    return DatabaseConnectionStatus(
        status="connected",
        database_url=target.database_url,
        configured=target.configured,
        dialect=target.dialect,
        driver=target.driver,
        is_postgres=target.is_postgres,
        can_connect=True,
        server_version=str(version) if version is not None else None,
        detail="Connected to PostgreSQL successfully.",
    )


def inspect_storage_runtime(database_url: str | None) -> StorageRuntimeStatus:
    """Inspect whether storage is disabled, ready, or not ready."""

    if not database_url:
        return StorageRuntimeStatus(
            status="disabled",
            storage_configured=False,
            schema_ready=False,
            has_data=False,
            is_empty=True,
            database_url=None,
            detail="Storage is disabled because DATABASE_URL is not configured.",
        )

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
        presence = storage_service.get_data_presence()
    except RuntimeError as exc:
        return StorageRuntimeStatus(
            status="not_ready",
            storage_configured=True,
            schema_ready=False,
            has_data=False,
            is_empty=True,
            database_url=database_url,
            detail=str(exc),
        )
    finally:
        storage_service.close()

    return StorageRuntimeStatus(
        status="ready",
        storage_configured=True,
        schema_ready=True,
        has_data=presence.has_data,
        is_empty=presence.is_empty,
        database_url=database_url,
        detail="Storage schema is ready.",
    )


def inspect_storage_summary(database_url: str | None) -> StorageSummaryPayload | None:
    """Return a live storage summary payload when storage is ready."""

    if not database_url:
        return None

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
        summary = storage_service.get_summary()
    except RuntimeError:
        return None
    finally:
        storage_service.close()

    return StorageSummaryPayload(
        total_fetch_attempts=summary.total_fetch_attempts,
        successful_fetches=summary.successful_fetches,
        failed_fetches=summary.failed_fetches,
        policy_rejections=summary.policy_rejections,
        total_pages=summary.total_pages,
        pages_with_mentions=summary.pages_with_mentions,
        total_contexts=summary.total_contexts,
        unique_addresses=summary.unique_addresses,
        unique_sources=summary.unique_sources,
        unique_domains=summary.unique_domains,
        success_rate=_safe_ratio(summary.successful_fetches, summary.total_fetch_attempts),
        failure_rate=_safe_ratio(summary.failed_fetches, summary.total_fetch_attempts),
        rejection_rate=_safe_ratio(summary.policy_rejections, summary.total_fetch_attempts),
        mention_yield=_safe_ratio(summary.pages_with_mentions, summary.successful_fetches),
        labels_distribution=summary.labels_distribution,
    )


def inspect_storage_breakdowns(
    database_url: str | None,
    *,
    limit: int = 5,
) -> StorageBreakdownPayload | None:
    """Return live storage analytics breakdowns when storage is ready."""

    if not database_url:
        return None

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
        payload = StorageBreakdownPayload(
            source_type_distribution=storage_service.get_source_type_breakdown(),
            top_domains_by_pages=storage_service.get_domain_breakdown(limit=limit),
            top_domains_with_mentions=storage_service.get_domains_with_mentions_breakdown(
                limit=limit
            ),
            rejection_reasons_distribution=storage_service.get_rejection_reason_breakdown(
                limit=limit
            ),
            failure_reasons_distribution=storage_service.get_failure_reason_breakdown(
                limit=limit
            ),
            discovery_runs_total=storage_service.get_discovery_runs_count(),
            latest_discovery_run=_latest_discovery_run_to_dict(
                storage_service.get_latest_discovery_run()
            ),
            site_crawl_runs_total=storage_service.get_site_crawl_runs_count(),
            latest_site_crawl_run=_latest_site_crawl_run_to_dict(
                storage_service.get_latest_site_crawl_run()
            ),
        )
    except RuntimeError:
        return None
    finally:
        storage_service.close()

    return payload


def inspect_storage_examples(
    database_url: str | None,
    *,
    limit: int = 5,
) -> list[StorageEvidenceExamplePayload] | None:
    """Return stored evidence examples when storage is ready."""

    if not database_url:
        return None

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
        examples = storage_service.list_stored_examples(limit=limit)
    except RuntimeError:
        return None
    finally:
        storage_service.close()

    return [
        StorageEvidenceExamplePayload(
            label=example.label,
            source_url=example.source_url,
            address=example.address,
            evidence_text=example.evidence_text,
        )
        for example in examples
    ]


def inspect_storage_breakdown_view(
    database_url: str | None,
    *,
    limit: int = 5,
) -> StorageBreakdownViewPayload:
    """Return a unified read-only storage breakdown payload."""

    status = inspect_storage_runtime(database_url)
    if status.status != "ready":
        return StorageBreakdownViewPayload(
            status=status.status,
            storage_configured=status.storage_configured,
            schema_ready=status.schema_ready,
            has_data=status.has_data,
            is_empty=status.is_empty,
            dataset_path=status.database_url,
            source_type_distribution=None,
            top_domains_by_pages=None,
            top_domains_with_mentions=None,
            rejection_reasons_distribution=None,
            failure_reasons_distribution=None,
            discovery_runs_total=None,
            latest_discovery_run=None,
            site_crawl_runs_total=None,
            latest_site_crawl_run=None,
            evidence_examples=None,
            detail=status.detail,
        )

    breakdowns = inspect_storage_breakdowns(database_url, limit=limit)
    examples = inspect_storage_examples(database_url, limit=limit)
    if breakdowns is None or examples is None:
        return StorageBreakdownViewPayload(
            status="not_ready",
            storage_configured=True,
            schema_ready=False,
            has_data=False,
            is_empty=True,
            dataset_path=database_url,
            source_type_distribution=None,
            top_domains_by_pages=None,
            top_domains_with_mentions=None,
            rejection_reasons_distribution=None,
            failure_reasons_distribution=None,
            discovery_runs_total=None,
            latest_discovery_run=None,
            site_crawl_runs_total=None,
            latest_site_crawl_run=None,
            evidence_examples=None,
            detail=(
                "Database schema is not ready. Run `make db-migrate` before "
                "using storage-backed features."
            ),
        )

    return StorageBreakdownViewPayload(
        status=status.status,
        storage_configured=status.storage_configured,
        schema_ready=status.schema_ready,
        has_data=status.has_data,
        is_empty=status.is_empty,
        dataset_path=status.database_url,
        source_type_distribution=breakdowns.source_type_distribution,
        top_domains_by_pages=breakdowns.top_domains_by_pages,
        top_domains_with_mentions=breakdowns.top_domains_with_mentions,
        rejection_reasons_distribution=breakdowns.rejection_reasons_distribution,
        failure_reasons_distribution=breakdowns.failure_reasons_distribution,
        discovery_runs_total=breakdowns.discovery_runs_total,
        latest_discovery_run=breakdowns.latest_discovery_run,
        site_crawl_runs_total=breakdowns.site_crawl_runs_total,
        latest_site_crawl_run=breakdowns.latest_site_crawl_run,
        evidence_examples=examples,
        detail=status.detail,
    )


def inspect_storage_summary_view(database_url: str | None) -> StorageSummaryViewPayload:
    """Return a unified read-only storage summary payload."""

    status = inspect_storage_runtime(database_url)
    if status.status != "ready":
        return StorageSummaryViewPayload(storage=status, summary=None)

    summary = inspect_storage_summary(database_url)
    if summary is None:
        fallback_status = StorageRuntimeStatus(
            status="not_ready",
            storage_configured=True,
            schema_ready=False,
            has_data=False,
            is_empty=True,
            database_url=database_url,
            detail=(
                "Database schema is not ready. Run `make db-migrate` before "
                "using storage-backed features."
            ),
        )
        return StorageSummaryViewPayload(storage=fallback_status, summary=None)

    return StorageSummaryViewPayload(storage=status, summary=summary)


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _latest_discovery_run_to_dict(latest_run: object | None) -> dict[str, object] | None:
    if latest_run is None:
        return None
    return {
        "registry_file": latest_run.registry_file,
        "total_sources": latest_run.total_sources,
        "enabled_sources": latest_run.enabled_sources,
        "discovered_seed_urls": latest_run.discovered_seed_urls,
        "unique_candidate_urls": latest_run.unique_candidate_urls,
        "new_seed_urls": latest_run.new_seed_urls,
        "skipped_existing_urls": latest_run.skipped_existing_urls,
        "requested_urls": latest_run.requested_urls,
        "accepted_urls": latest_run.accepted_urls,
        "rejected_urls": latest_run.rejected_urls,
        "fetched_pages": latest_run.fetched_pages,
        "failed_urls": latest_run.failed_urls,
        "total_mentions": latest_run.total_mentions,
        "refetch_existing": latest_run.refetch_existing,
        "created_at": latest_run.created_at.isoformat(),
    }


def _latest_site_crawl_run_to_dict(latest_run: object | None) -> dict[str, object] | None:
    if latest_run is None:
        return None
    return {
        "id": latest_run.id,
        "seed_urls": list(latest_run.seed_urls),
        "allow_domains": list(latest_run.allow_domains),
        "max_depth": latest_run.max_depth,
        "max_pages": latest_run.max_pages,
        "discovered_urls": latest_run.discovered_urls,
        "duplicate_urls_skipped": latest_run.duplicate_urls_skipped,
        "skipped_existing_urls": latest_run.skipped_existing_urls,
        "requested_urls": latest_run.requested_urls,
        "accepted_urls": latest_run.accepted_urls,
        "rejected_urls": latest_run.rejected_urls,
        "fetched_pages": latest_run.fetched_pages,
        "failed_urls": latest_run.failed_urls,
        "pages_with_mentions": latest_run.pages_with_mentions,
        "total_mentions": latest_run.total_mentions,
        "labels_distribution": dict(latest_run.labels_distribution),
        "networks_distribution": dict(latest_run.networks_distribution),
        "created_at": latest_run.created_at.isoformat(),
    }
