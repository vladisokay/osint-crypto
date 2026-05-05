"""Higher-level storage services for scoring and summary metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, distinct, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from contexts.builder import AddressMention
from crawler.fetcher import FetchedPage, FetchFailure
from labeling import WeakLabelResult
from storage.models import (
    Address,
    DiscoveryRun,
    FetchAttempt,
    Label,
    Mention,
    Page,
    Prediction,
    SiteCrawlRun,
    SiteCrawlRunIssue,
    SiteCrawlRunPage,
    Source,
)
from storage.repositories import (
    StorageRepository,
    create_engine_from_url,
    create_session_factory,
    init_db,
)


@dataclass(frozen=True)
class StorageSummary:
    """Compact summary derived from persisted entities."""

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
    labels_distribution: dict[str, int]


@dataclass(frozen=True)
class StoredExample:
    """One stored labeled evidence example."""

    label: str
    source_url: str
    address: str
    evidence_text: str


@dataclass(frozen=True)
class StoredDiscoveryRun:
    """One persisted discovery/ingestion run summary."""

    registry_file: str
    total_sources: int
    enabled_sources: int
    discovered_seed_urls: int
    unique_candidate_urls: int
    new_seed_urls: int
    skipped_existing_urls: int
    requested_urls: int
    accepted_urls: int
    rejected_urls: int
    fetched_pages: int
    failed_urls: int
    total_mentions: int
    refetch_existing: bool
    created_at: datetime


@dataclass(frozen=True)
class StoredSiteCrawlRun:
    """One persisted recursive site crawl run summary."""

    id: int
    seed_urls: list[str]
    allow_domains: list[str]
    max_depth: int
    max_pages: int
    discovered_urls: int
    duplicate_urls_skipped: int
    skipped_existing_urls: int
    requested_urls: int
    accepted_urls: int
    rejected_urls: int
    fetched_pages: int
    failed_urls: int
    pages_with_mentions: int
    total_mentions: int
    labels_distribution: dict[str, int]
    networks_distribution: dict[str, int]
    created_at: datetime


@dataclass(frozen=True)
class StoredSiteCrawlRunPage:
    """One persisted page-level summary for a recursive crawl run."""

    id: int
    site_crawl_run_id: int
    url: str
    status_code: int | None
    source_type: str | None
    total_mentions: int
    labels_distribution: dict[str, int]
    networks_distribution: dict[str, int]
    created_at: datetime


@dataclass(frozen=True)
class StoredSiteCrawlRunIssue:
    """One persisted failed or rejected URL trace row for a recursive crawl run."""

    id: int
    site_crawl_run_id: int
    issue_type: str
    url: str
    status_code: int | None
    reason: str | None
    depth: int | None
    discovered_from: str | None
    created_at: datetime


@dataclass(frozen=True)
class StoredSiteCrawlRunEvidence:
    """One persisted evidence example associated with a recursive crawl run."""

    label: str
    confidence: float
    source_url: str
    address: str
    evidence_text: str


@dataclass(frozen=True)
class StorageDataPresence:
    """Whether the configured storage already contains persisted data."""

    has_data: bool
    is_empty: bool


class StorageService:
    """Persist score results and compute live storage-backed summaries."""

    def __init__(self, database_url: str):
        self.engine = create_engine_from_url(database_url)
        self.session_factory = create_session_factory(self.engine)

    def init_db(self) -> None:
        """Create tables for the configured database.

        This remains useful for isolated tests, but runtime environments should
        prepare the schema through Alembic migrations instead.
        """

        init_db(self.engine)

    def ensure_schema_ready(self) -> None:
        """Verify that the configured database schema is already available."""

        try:
            with self.session_factory() as session:
                session.scalar(select(func.count(Source.id)))
        except SQLAlchemyError as exc:
            msg = (
                "Database schema is not ready. Run `make db-migrate` before using "
                "storage-backed features."
            )
            raise RuntimeError(msg) from exc

    def close(self) -> None:
        """Dispose the underlying engine."""

        self.engine.dispose()

    def persist_score(
        self,
        *,
        source_url: str,
        raw_text: str,
        source_type: str,
        fetched_at: datetime | None = None,
        mentions: list[AddressMention],
        labels: list[WeakLabelResult],
    ) -> None:
        """Persist one score request into storage."""

        with self.session_factory() as session:
            repository = StorageRepository(session)
            page_title = mentions[0].page_title if mentions else None
            page = repository.get_or_create_page(
                source_url,
                title=page_title,
                fetched_at=fetched_at,
                raw_text=raw_text,
                source_type=source_type,
            )

            for mention, label_result in zip(mentions, labels, strict=False):
                address = repository.get_or_create_address(
                    value=mention.address,
                    normalized_value=mention.normalized_address,
                    network=mention.network,
                )
                existing_mention = repository.get_existing_mention(
                    page=page,
                    address=address,
                    start_offset=mention.start,
                    end_offset=mention.end,
                )
                if existing_mention is not None:
                    continue
                stored_mention = repository.create_mention(
                    page=page,
                    address=address,
                    evidence_text=mention.evidence_text,
                    source_type=mention.source_type,
                    start_offset=mention.start,
                    end_offset=mention.end,
                )
                repository.create_label(
                    mention=stored_mention,
                    label=label_result.label,
                    confidence=label_result.confidence,
                    explanation=label_result.explanation,
                    method="weak_rules",
                )
                repository.create_prediction(
                    mention=stored_mention,
                    label=label_result.label,
                    confidence=label_result.confidence,
                    model_name="weak_rules_api",
                    model_version="0.1.0",
                    explanation=label_result.explanation,
                    scores={label_result.label: label_result.confidence},
                )

            session.commit()

    def record_fetch_attempt(
        self,
        *,
        url: str,
        is_success: bool,
        is_policy_rejection: bool = False,
        status_code: int | None = None,
        content_type: str | None = None,
        source_type: str | None = None,
        error: str | None = None,
        fetched_at: datetime | None = None,
    ) -> None:
        """Persist one crawler fetch attempt."""

        with self.session_factory() as session:
            repository = StorageRepository(session)
            repository.create_fetch_attempt(
                url=url,
                is_success=is_success,
                is_policy_rejection=is_policy_rejection,
                status_code=status_code,
                content_type=content_type,
                source_type=source_type,
                error=error,
                fetched_at=fetched_at or datetime.now(UTC),
            )
            session.commit()

    def record_policy_rejection(
        self,
        *,
        url: str,
        reason: str,
    ) -> None:
        """Persist one CLI-side crawl rejection before any fetch request."""

        self.record_fetch_attempt(
            url=url,
            is_success=False,
            is_policy_rejection=True,
            source_type="rejected",
            error=reason,
        )

    def record_fetch_result(
        self,
        result: FetchedPage | FetchFailure,
    ) -> None:
        """Persist a fetch result from the crawler layer."""

        if isinstance(result, FetchedPage):
            self.record_fetch_attempt(
                url=result.url,
                is_success=True,
                status_code=result.status_code,
                content_type=result.content_type,
                source_type=result.source_type,
                fetched_at=result.fetched_at,
            )
            return

        self.record_fetch_attempt(
            url=result.url,
            is_success=False,
            status_code=result.status_code,
            error=result.error,
        )

    def get_summary(self) -> StorageSummary:
        """Return live summary metrics from persisted entities."""

        with self.session_factory() as session:
            total_fetch_attempts = self._scalar_count(
                session,
                select(func.count(FetchAttempt.id)),
            )
            successful_fetches = self._scalar_count(
                session,
                select(func.count(FetchAttempt.id)).where(FetchAttempt.is_success.is_(True)),
            )
            failed_fetches = self._scalar_count(
                session,
                select(func.count(FetchAttempt.id)).where(
                    FetchAttempt.is_success.is_(False),
                    FetchAttempt.is_policy_rejection.is_(False),
                ),
            )
            policy_rejections = self._scalar_count(
                session,
                select(func.count(FetchAttempt.id)).where(
                    FetchAttempt.is_policy_rejection.is_(True)
                ),
            )
            total_pages = self._scalar_count(session, select(func.count(Page.id)))
            pages_with_mentions = self._scalar_count(
                session,
                select(func.count(distinct(Mention.page_id))),
            )
            total_contexts = self._scalar_count(session, select(func.count(Mention.id)))
            unique_addresses = self._scalar_count(
                session,
                select(func.count(distinct(Address.normalized_value))),
            )
            unique_sources = self._scalar_count(session, select(func.count(distinct(Page.url))))
            unique_domains = self._scalar_count(
                session,
                select(func.count(distinct(Source.domain))),
            )
            label_rows = session.execute(
                select(Label.label, func.count(Label.id))
                .group_by(Label.label)
                .order_by(Label.label)
            ).all()
            return StorageSummary(
                total_fetch_attempts=total_fetch_attempts,
                successful_fetches=successful_fetches,
                failed_fetches=failed_fetches,
                policy_rejections=policy_rejections,
                total_pages=total_pages,
                pages_with_mentions=pages_with_mentions,
                total_contexts=total_contexts,
                unique_addresses=unique_addresses,
                unique_sources=unique_sources,
                unique_domains=unique_domains,
                labels_distribution={label: count for label, count in label_rows},
            )

    def get_data_presence(self) -> StorageDataPresence:
        """Return whether the configured storage currently contains any data."""

        summary = self.get_summary()
        has_data = any(
            (
                summary.total_fetch_attempts > 0,
                summary.total_pages > 0,
                summary.total_contexts > 0,
            )
        )
        return StorageDataPresence(has_data=has_data, is_empty=not has_data)

    def clear_runtime_data(self) -> StorageSummary:
        """Remove persisted runtime data while keeping the migrated schema."""

        with self.session_factory() as session:
            for model in (
                SiteCrawlRunIssue,
                SiteCrawlRunPage,
                SiteCrawlRun,
                DiscoveryRun,
                Prediction,
                Label,
                Mention,
                Address,
                FetchAttempt,
                Page,
                Source,
            ):
                session.execute(delete(model))
            session.commit()
        return self.get_summary()

    def record_discovery_run(
        self,
        *,
        registry_file: str,
        total_sources: int,
        enabled_sources: int,
        discovered_seed_urls: int,
        unique_candidate_urls: int,
        new_seed_urls: int,
        skipped_existing_urls: int,
        requested_urls: int,
        accepted_urls: int,
        rejected_urls: int,
        fetched_pages: int,
        failed_urls: int,
        total_mentions: int,
        refetch_existing: bool,
    ) -> None:
        """Persist one registry-driven discovery/ingestion run summary."""

        with self.session_factory() as session:
            repository = StorageRepository(session)
            repository.create_discovery_run(
                registry_file=registry_file,
                total_sources=total_sources,
                enabled_sources=enabled_sources,
                discovered_seed_urls=discovered_seed_urls,
                unique_candidate_urls=unique_candidate_urls,
                new_seed_urls=new_seed_urls,
                skipped_existing_urls=skipped_existing_urls,
                requested_urls=requested_urls,
                accepted_urls=accepted_urls,
                rejected_urls=rejected_urls,
                fetched_pages=fetched_pages,
                failed_urls=failed_urls,
                total_mentions=total_mentions,
                refetch_existing=refetch_existing,
            )
            session.commit()

    def split_new_page_urls(self, urls: list[str]) -> tuple[list[str], list[str]]:
        """Split candidate URLs into new and already persisted page URLs."""

        unique_urls = _deduplicate_preserving_order(urls)
        with self.session_factory() as session:
            repository = StorageRepository(session)
            existing_urls = repository.list_existing_page_urls(unique_urls)

        new_urls = [url for url in unique_urls if url not in existing_urls]
        skipped_urls = [url for url in unique_urls if url in existing_urls]
        return new_urls, skipped_urls

    def record_site_crawl_run(
        self,
        *,
        seed_urls: list[str],
        allow_domains: list[str],
        max_depth: int,
        max_pages: int,
        discovered_urls: int,
        duplicate_urls_skipped: int,
        requested_urls: int,
        accepted_urls: int,
        rejected_urls: int,
        fetched_pages: int,
        failed_urls: int,
        pages_with_mentions: int,
        total_mentions: int,
        labels_distribution: dict[str, int] | None = None,
        networks_distribution: dict[str, int] | None = None,
        page_summaries: list[dict[str, object]] | None = None,
        issue_summaries: list[dict[str, object]] | None = None,
        skipped_existing_urls: int = 0,
    ) -> int:
        """Persist one recursive site crawl run summary."""

        with self.session_factory() as session:
            repository = StorageRepository(session)
            site_crawl_run = repository.create_site_crawl_run(
                seed_urls=seed_urls,
                allow_domains=allow_domains,
                max_depth=max_depth,
                max_pages=max_pages,
                discovered_urls=discovered_urls,
                duplicate_urls_skipped=duplicate_urls_skipped,
                skipped_existing_urls=skipped_existing_urls,
                requested_urls=requested_urls,
                accepted_urls=accepted_urls,
                rejected_urls=rejected_urls,
                fetched_pages=fetched_pages,
                failed_urls=failed_urls,
                pages_with_mentions=pages_with_mentions,
                total_mentions=total_mentions,
                labels_distribution=labels_distribution,
                networks_distribution=networks_distribution,
            )
            for page_summary in page_summaries or []:
                repository.create_site_crawl_run_page(
                    site_crawl_run=site_crawl_run,
                    url=str(page_summary["url"]),
                    status_code=_coerce_optional_int(page_summary.get("status_code")),
                    source_type=_coerce_optional_str(page_summary.get("source_type")),
                    total_mentions=int(page_summary.get("total_mentions", 0)),
                    labels_distribution=_coerce_distribution(
                        page_summary.get("labels_distribution")
                    ),
                    networks_distribution=_coerce_distribution(
                        page_summary.get("networks_distribution")
                    ),
                )
            for issue_summary in issue_summaries or []:
                repository.create_site_crawl_run_issue(
                    site_crawl_run=site_crawl_run,
                    issue_type=str(issue_summary["issue_type"]),
                    url=str(issue_summary["url"]),
                    status_code=_coerce_optional_int(issue_summary.get("status_code")),
                    reason=_coerce_optional_str(issue_summary.get("reason")),
                    depth=_coerce_optional_int(issue_summary.get("depth")),
                    discovered_from=_coerce_optional_str(issue_summary.get("discovered_from")),
                )
            session.commit()
            return int(site_crawl_run.id)

    def get_source_type_breakdown(self) -> dict[str, int]:
        """Return page-level or fetch-level source type counts."""

        with self.session_factory() as session:
            fetch_rows = session.execute(
                select(FetchAttempt.source_type, func.count(FetchAttempt.id))
                .where(
                    FetchAttempt.is_success.is_(True),
                    FetchAttempt.source_type.is_not(None),
                )
                .group_by(FetchAttempt.source_type)
            ).all()
            if fetch_rows:
                return _sorted_pairs_to_dict(fetch_rows)

            mention_rows = session.execute(
                select(Mention.source_type, func.count(distinct(Mention.page_id)))
                .group_by(Mention.source_type)
            ).all()
            return _sorted_pairs_to_dict(mention_rows)

    def get_domain_breakdown(self, limit: int = 5) -> dict[str, int]:
        """Return top domains by stored pages."""

        with self.session_factory() as session:
            rows = session.execute(
                select(Source.domain, func.count(Page.id))
                .join(Page, Page.source_id == Source.id)
                .group_by(Source.domain)
            ).all()
            return _sorted_pairs_to_dict(rows, limit=limit)

    def get_domains_with_mentions_breakdown(self, limit: int = 5) -> dict[str, int]:
        """Return top domains by pages that contain mentions."""

        with self.session_factory() as session:
            rows = session.execute(
                select(Source.domain, func.count(distinct(Page.id)))
                .join(Page, Page.source_id == Source.id)
                .join(Mention, Mention.page_id == Page.id)
                .group_by(Source.domain)
            ).all()
            return _sorted_pairs_to_dict(rows, limit=limit)

    def get_failure_reason_breakdown(self, limit: int = 5) -> dict[str, int]:
        """Return top failed fetch reasons."""

        with self.session_factory() as session:
            rows = session.execute(
                select(FetchAttempt.error, func.count(FetchAttempt.id))
                .where(
                    FetchAttempt.is_success.is_(False),
                    FetchAttempt.is_policy_rejection.is_(False),
                    FetchAttempt.error.is_not(None),
                )
                .group_by(FetchAttempt.error)
            ).all()
            return _sorted_pairs_to_dict(rows, limit=limit)

    def get_rejection_reason_breakdown(self, limit: int = 5) -> dict[str, int]:
        """Return top policy rejection reasons."""

        with self.session_factory() as session:
            rows = session.execute(
                select(FetchAttempt.error, func.count(FetchAttempt.id))
                .where(
                    FetchAttempt.is_policy_rejection.is_(True),
                    FetchAttempt.error.is_not(None),
                )
                .group_by(FetchAttempt.error)
            ).all()
            return _sorted_pairs_to_dict(rows, limit=limit)

    def list_stored_examples(self, limit: int = 5) -> list[StoredExample]:
        """Return a few recent stored labeled evidence examples."""

        with self.session_factory() as session:
            rows = session.execute(
                select(Label.label, Page.url, Address.normalized_value, Mention.evidence_text)
                .join(Mention, Label.mention_id == Mention.id)
                .join(Page, Mention.page_id == Page.id)
                .join(Address, Mention.address_id == Address.id)
                .order_by(Label.id.desc())
                .limit(limit)
            ).all()
            return [
                StoredExample(
                    label=label,
                    source_url=source_url,
                    address=address,
                    evidence_text=evidence_text,
                )
                for label, source_url, address, evidence_text in rows
            ]

    def get_discovery_runs_count(self) -> int:
        """Return how many registry-driven discovery runs were persisted."""

        with self.session_factory() as session:
            return self._scalar_count(session, select(func.count(DiscoveryRun.id)))

    def get_latest_discovery_run(self) -> StoredDiscoveryRun | None:
        """Return the most recent registry-driven discovery run summary."""

        with self.session_factory() as session:
            row = session.execute(
                select(DiscoveryRun).order_by(DiscoveryRun.id.desc()).limit(1)
            ).scalar_one_or_none()
            if row is None:
                return None
            return StoredDiscoveryRun(
                registry_file=row.registry_file,
                total_sources=row.total_sources,
                enabled_sources=row.enabled_sources,
                discovered_seed_urls=row.discovered_seed_urls,
                unique_candidate_urls=row.unique_candidate_urls,
                new_seed_urls=row.new_seed_urls,
                skipped_existing_urls=row.skipped_existing_urls,
                requested_urls=row.requested_urls,
                accepted_urls=row.accepted_urls,
                rejected_urls=row.rejected_urls,
                fetched_pages=row.fetched_pages,
                failed_urls=row.failed_urls,
                total_mentions=row.total_mentions,
                refetch_existing=row.refetch_existing,
                created_at=row.created_at,
            )

    def get_site_crawl_runs_count(self) -> int:
        """Return how many recursive site crawl runs were persisted."""

        with self.session_factory() as session:
            return self._scalar_count(session, select(func.count(SiteCrawlRun.id)))

    def get_latest_site_crawl_run(self) -> StoredSiteCrawlRun | None:
        """Return the most recent recursive site crawl run summary."""

        with self.session_factory() as session:
            row = session.execute(
                select(SiteCrawlRun).order_by(SiteCrawlRun.id.desc()).limit(1)
            ).scalar_one_or_none()
            if row is None:
                return None
            return StoredSiteCrawlRun(
                id=row.id,
                seed_urls=list(row.seed_urls),
                allow_domains=list(row.allow_domains),
                max_depth=row.max_depth,
                max_pages=row.max_pages,
                discovered_urls=row.discovered_urls,
                duplicate_urls_skipped=row.duplicate_urls_skipped,
                skipped_existing_urls=row.skipped_existing_urls,
                requested_urls=row.requested_urls,
                accepted_urls=row.accepted_urls,
                rejected_urls=row.rejected_urls,
                fetched_pages=row.fetched_pages,
                failed_urls=row.failed_urls,
                pages_with_mentions=row.pages_with_mentions,
                total_mentions=row.total_mentions,
                labels_distribution=dict(row.labels_distribution),
                networks_distribution=dict(row.networks_distribution),
                created_at=row.created_at,
            )

    def list_recent_site_crawl_runs(self, limit: int = 5) -> list[StoredSiteCrawlRun]:
        """Return the most recent recursive site crawl run summaries."""

        with self.session_factory() as session:
            rows = session.execute(
                select(SiteCrawlRun)
                .order_by(SiteCrawlRun.id.desc())
                .limit(limit)
            ).scalars().all()
            return [
                StoredSiteCrawlRun(
                    id=row.id,
                    seed_urls=list(row.seed_urls),
                    allow_domains=list(row.allow_domains),
                    max_depth=row.max_depth,
                    max_pages=row.max_pages,
                    discovered_urls=row.discovered_urls,
                    duplicate_urls_skipped=row.duplicate_urls_skipped,
                    skipped_existing_urls=row.skipped_existing_urls,
                    requested_urls=row.requested_urls,
                    accepted_urls=row.accepted_urls,
                    rejected_urls=row.rejected_urls,
                    fetched_pages=row.fetched_pages,
                    failed_urls=row.failed_urls,
                    pages_with_mentions=row.pages_with_mentions,
                    total_mentions=row.total_mentions,
                    labels_distribution=dict(row.labels_distribution),
                    networks_distribution=dict(row.networks_distribution),
                    created_at=row.created_at,
                )
                for row in rows
            ]

    def get_site_crawl_run_by_id(self, run_id: int) -> StoredSiteCrawlRun | None:
        """Return one persisted recursive site crawl run by identifier."""

        with self.session_factory() as session:
            row = session.execute(
                select(SiteCrawlRun).where(SiteCrawlRun.id == run_id)
            ).scalar_one_or_none()
            if row is None:
                return None
            return StoredSiteCrawlRun(
                id=row.id,
                seed_urls=list(row.seed_urls),
                allow_domains=list(row.allow_domains),
                max_depth=row.max_depth,
                max_pages=row.max_pages,
                discovered_urls=row.discovered_urls,
                duplicate_urls_skipped=row.duplicate_urls_skipped,
                skipped_existing_urls=row.skipped_existing_urls,
                requested_urls=row.requested_urls,
                accepted_urls=row.accepted_urls,
                rejected_urls=row.rejected_urls,
                fetched_pages=row.fetched_pages,
                failed_urls=row.failed_urls,
                pages_with_mentions=row.pages_with_mentions,
                total_mentions=row.total_mentions,
                labels_distribution=dict(row.labels_distribution),
                networks_distribution=dict(row.networks_distribution),
                created_at=row.created_at,
            )

    def list_site_crawl_run_pages(
        self,
        *,
        run_id: int,
        limit: int = 100,
    ) -> list[StoredSiteCrawlRunPage]:
        """Return page-level summaries for one persisted recursive crawl run."""

        with self.session_factory() as session:
            rows = session.execute(
                select(SiteCrawlRunPage)
                .where(SiteCrawlRunPage.site_crawl_run_id == run_id)
                .order_by(SiteCrawlRunPage.total_mentions.desc(), SiteCrawlRunPage.id.asc())
                .limit(limit)
            ).scalars().all()
            return [
                StoredSiteCrawlRunPage(
                    id=row.id,
                    site_crawl_run_id=row.site_crawl_run_id,
                    url=row.url,
                    status_code=row.status_code,
                    source_type=row.source_type,
                    total_mentions=row.total_mentions,
                    labels_distribution=dict(row.labels_distribution),
                    networks_distribution=dict(row.networks_distribution),
                    created_at=row.created_at,
                )
                for row in rows
            ]

    def list_site_crawl_run_issues(
        self,
        *,
        run_id: int,
        limit: int = 200,
    ) -> list[StoredSiteCrawlRunIssue]:
        """Return failed and rejected URL trace rows for one recursive crawl run."""

        with self.session_factory() as session:
            rows = session.execute(
                select(SiteCrawlRunIssue)
                .where(SiteCrawlRunIssue.site_crawl_run_id == run_id)
                .order_by(SiteCrawlRunIssue.issue_type.asc(), SiteCrawlRunIssue.id.asc())
                .limit(limit)
            ).scalars().all()
            return [
                StoredSiteCrawlRunIssue(
                    id=row.id,
                    site_crawl_run_id=row.site_crawl_run_id,
                    issue_type=row.issue_type,
                    url=row.url,
                    status_code=row.status_code,
                    reason=row.reason,
                    depth=row.depth,
                    discovered_from=row.discovered_from,
                    created_at=row.created_at,
                )
                for row in rows
            ]

    def list_site_crawl_run_examples(
        self,
        *,
        run_id: int,
        limit: int = 5,
    ) -> list[StoredSiteCrawlRunEvidence]:
        """Return recent evidence examples for one persisted recursive crawl run."""

        with self.session_factory() as session:
            rows = session.execute(
                select(
                    Label.label,
                    Label.confidence,
                    Page.url,
                    Address.normalized_value,
                    Mention.evidence_text,
                )
                .join(Mention, Label.mention_id == Mention.id)
                .join(Page, Mention.page_id == Page.id)
                .join(Address, Mention.address_id == Address.id)
                .join(SiteCrawlRunPage, SiteCrawlRunPage.url == Page.url)
                .where(SiteCrawlRunPage.site_crawl_run_id == run_id)
                .order_by(Label.id.desc())
                .limit(limit)
            ).all()
            return [
                StoredSiteCrawlRunEvidence(
                    label=label,
                    confidence=float(confidence),
                    source_url=source_url,
                    address=address,
                    evidence_text=evidence_text,
                )
                for label, confidence, source_url, address, evidence_text in rows
            ]

    @staticmethod
    def _scalar_count(session: Session, statement: object) -> int:
        value = session.scalar(statement)
        return int(value or 0)


def _sorted_pairs_to_dict(
    pairs: list[tuple[str | None, int]],
    *,
    limit: int | None = None,
) -> dict[str, int]:
    filtered = [
        (str(key), int(value))
        for key, value in pairs
        if key is not None
    ]
    filtered.sort(key=lambda item: (-item[1], item[0]))
    if limit is not None:
        filtered = filtered[:limit]
    return dict(filtered)


def _deduplicate_preserving_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduplicated: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduplicated.append(value)
    return deduplicated


def _coerce_distribution(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {str(key): int(count) for key, count in value.items()}


def _coerce_optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _coerce_optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)
