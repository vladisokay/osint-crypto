"""Repository helpers for the storage layer."""

from __future__ import annotations

from datetime import datetime
from urllib.parse import urlparse

from sqlalchemy import Engine, Select, create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from storage.models import (
    Address,
    Base,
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


def create_engine_from_url(database_url: str, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine from a database URL."""

    return create_engine(database_url, echo=echo)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a configured SQLAlchemy session factory."""

    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all known database tables."""

    Base.metadata.create_all(engine)


class StorageRepository:
    """Small repository layer for MVP persistence operations."""

    def __init__(self, session: Session):
        self.session = session

    def get_or_create_source(self, domain: str, source_type: str = "web") -> Source:
        source = self.session.scalar(select(Source).where(Source.domain == domain))
        if source is not None:
            return source

        source = Source(domain=domain, source_type=source_type)
        self.session.add(source)
        self.session.flush()
        return source

    def get_or_create_page(
        self,
        url: str,
        *,
        title: str | None = None,
        fetched_at: datetime | None = None,
        raw_text: str | None = None,
        source_type: str = "web",
    ) -> Page:
        page = self.session.scalar(select(Page).where(Page.url == url))
        if page is not None:
            return page

        domain = _extract_domain(url)
        source = self.get_or_create_source(domain=domain, source_type=source_type)
        page = Page(
            source_id=source.id,
            url=url,
            title=title,
            fetched_at=fetched_at,
            raw_text=raw_text,
        )
        self.session.add(page)
        self.session.flush()
        return page

    def get_or_create_address(
        self,
        *,
        value: str,
        normalized_value: str,
        network: str,
    ) -> Address:
        address = self.session.scalar(
            select(Address).where(Address.normalized_value == normalized_value)
        )
        if address is not None:
            return address

        address = Address(
            value=value,
            normalized_value=normalized_value,
            network=network,
        )
        self.session.add(address)
        self.session.flush()
        return address

    def create_mention(
        self,
        *,
        page: Page,
        address: Address,
        evidence_text: str,
        source_type: str,
        start_offset: int,
        end_offset: int,
    ) -> Mention:
        mention = Mention(
            page_id=page.id,
            address_id=address.id,
            evidence_text=evidence_text,
            source_type=source_type,
            start_offset=start_offset,
            end_offset=end_offset,
        )
        self.session.add(mention)
        self.session.flush()
        return mention

    def get_existing_mention(
        self,
        *,
        page: Page,
        address: Address,
        start_offset: int,
        end_offset: int,
    ) -> Mention | None:
        return self.session.scalar(
            select(Mention).where(
                Mention.page_id == page.id,
                Mention.address_id == address.id,
                Mention.start_offset == start_offset,
                Mention.end_offset == end_offset,
            )
        )

    def create_label(
        self,
        *,
        mention: Mention,
        label: str,
        confidence: float,
        explanation: str,
        method: str = "weak_rules",
    ) -> Label:
        label_row = Label(
            mention_id=mention.id,
            label=label,
            confidence=confidence,
            explanation=explanation,
            method=method,
        )
        self.session.add(label_row)
        self.session.flush()
        return label_row

    def create_prediction(
        self,
        *,
        mention: Mention,
        label: str,
        confidence: float,
        model_name: str,
        model_version: str | None = None,
        explanation: str | None = None,
        scores: dict[str, float] | None = None,
    ) -> Prediction:
        prediction = Prediction(
            mention_id=mention.id,
            label=label,
            confidence=confidence,
            model_name=model_name,
            model_version=model_version,
            explanation=explanation,
            scores=scores,
        )
        self.session.add(prediction)
        self.session.flush()
        return prediction

    def create_fetch_attempt(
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
    ) -> FetchAttempt:
        domain = _extract_domain(url, raise_on_missing=False)
        source = None
        if domain is not None:
            source = self.get_or_create_source(
                domain=domain,
                source_type=source_type or "web",
            )

        fetch_attempt = FetchAttempt(
            source_id=source.id if source is not None else None,
            url=url,
            status_code=status_code,
            content_type=content_type,
            source_type=source_type,
            error=error,
            is_success=is_success,
            is_policy_rejection=is_policy_rejection,
            fetched_at=fetched_at,
        )
        self.session.add(fetch_attempt)
        self.session.flush()
        return fetch_attempt

    def create_discovery_run(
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
    ) -> DiscoveryRun:
        discovery_run = DiscoveryRun(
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
        self.session.add(discovery_run)
        self.session.flush()
        return discovery_run

    def create_site_crawl_run(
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
        skipped_existing_urls: int = 0,
    ) -> SiteCrawlRun:
        site_crawl_run = SiteCrawlRun(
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
            labels_distribution=dict(labels_distribution or {}),
            networks_distribution=dict(networks_distribution or {}),
        )
        self.session.add(site_crawl_run)
        self.session.flush()
        return site_crawl_run

    def create_site_crawl_run_page(
        self,
        *,
        site_crawl_run: SiteCrawlRun,
        url: str,
        status_code: int | None,
        source_type: str | None,
        total_mentions: int,
        labels_distribution: dict[str, int] | None = None,
        networks_distribution: dict[str, int] | None = None,
    ) -> SiteCrawlRunPage:
        site_crawl_run_page = SiteCrawlRunPage(
            site_crawl_run_id=site_crawl_run.id,
            url=url,
            status_code=status_code,
            source_type=source_type,
            total_mentions=total_mentions,
            labels_distribution=dict(labels_distribution or {}),
            networks_distribution=dict(networks_distribution or {}),
        )
        self.session.add(site_crawl_run_page)
        self.session.flush()
        return site_crawl_run_page

    def create_site_crawl_run_issue(
        self,
        *,
        site_crawl_run: SiteCrawlRun,
        issue_type: str,
        url: str,
        status_code: int | None = None,
        reason: str | None = None,
        depth: int | None = None,
        discovered_from: str | None = None,
    ) -> SiteCrawlRunIssue:
        site_crawl_run_issue = SiteCrawlRunIssue(
            site_crawl_run_id=site_crawl_run.id,
            issue_type=issue_type,
            url=url,
            status_code=status_code,
            reason=reason,
            depth=depth,
            discovered_from=discovered_from,
        )
        self.session.add(site_crawl_run_issue)
        self.session.flush()
        return site_crawl_run_issue

    def list_mentions_for_address(self, normalized_value: str) -> list[Mention]:
        statement = (
            select(Mention)
            .join(Address, Mention.address_id == Address.id)
            .where(Address.normalized_value == normalized_value)
            .order_by(Mention.id)
        )
        return list(self.session.scalars(statement))

    def get_page_by_url(self, url: str) -> Page | None:
        return self.session.scalar(select(Page).where(Page.url == url))

    def list_existing_page_urls(self, urls: list[str]) -> set[str]:
        if not urls:
            return set()
        rows = self.session.scalars(select(Page.url).where(Page.url.in_(urls))).all()
        return set(rows)

    def count_all(self, model: type[Base]) -> int:
        statement: Select[tuple[Base]] = select(model)
        return len(list(self.session.scalars(statement)))


def _extract_domain(url: str, *, raise_on_missing: bool = True) -> str | None:
    domain = urlparse(url).hostname
    if not domain:
        if raise_on_missing:
            msg = f"Could not extract domain from URL: {url}"
            raise ValueError(msg)
        return None
    return domain.lower()
