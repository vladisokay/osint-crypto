"""SQLAlchemy ORM models for the thesis storage layer."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all ORM models."""


class TimestampMixin:
    """Common timestamp columns."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )


class Source(TimestampMixin, Base):
    """A logical source domain or origin."""

    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    domain: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    source_type: Mapped[str] = mapped_column(String(50), default="web", nullable=False)

    pages: Mapped[list[Page]] = relationship(back_populates="source")
    fetch_attempts: Mapped[list[FetchAttempt]] = relationship(back_populates="source")


class Page(TimestampMixin, Base):
    """One fetched or processed page/document."""

    __tablename__ = "pages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"), nullable=False, index=True)
    url: Mapped[str] = mapped_column(String(2048), unique=True, nullable=False)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    fetched_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    raw_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    source: Mapped[Source] = relationship(back_populates="pages")
    mentions: Mapped[list[Mention]] = relationship(back_populates="page")


class FetchAttempt(TimestampMixin, Base):
    """One crawler fetch attempt, including failures."""

    __tablename__ = "fetch_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int | None] = mapped_column(
        ForeignKey("sources.id"),
        nullable=True,
        index=True,
    )
    url: Mapped[str] = mapped_column(String(2048), nullable=False, index=True)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(255), nullable=True)
    source_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_success: Mapped[bool] = mapped_column(nullable=False, default=False)
    is_policy_rejection: Mapped[bool] = mapped_column(nullable=False, default=False)
    fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    source: Mapped[Source | None] = relationship(back_populates="fetch_attempts")


class DiscoveryRun(TimestampMixin, Base):
    """One persisted registry-driven discovery/ingestion run summary."""

    __tablename__ = "discovery_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    registry_file: Mapped[str] = mapped_column(String(2048), nullable=False)
    total_sources: Mapped[int] = mapped_column(Integer, nullable=False)
    enabled_sources: Mapped[int] = mapped_column(Integer, nullable=False)
    discovered_seed_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    unique_candidate_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    new_seed_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    skipped_existing_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    requested_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    accepted_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    rejected_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    fetched_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    failed_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    total_mentions: Mapped[int] = mapped_column(Integer, nullable=False)
    refetch_existing: Mapped[bool] = mapped_column(nullable=False, default=False)


class SiteCrawlRun(TimestampMixin, Base):
    """One persisted recursive site crawl run summary."""

    __tablename__ = "site_crawl_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    seed_urls: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    allow_domains: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    max_depth: Mapped[int] = mapped_column(Integer, nullable=False)
    max_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    discovered_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_urls_skipped: Mapped[int] = mapped_column(Integer, nullable=False)
    skipped_existing_urls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    requested_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    accepted_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    rejected_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    fetched_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    failed_urls: Mapped[int] = mapped_column(Integer, nullable=False)
    pages_with_mentions: Mapped[int] = mapped_column(Integer, nullable=False)
    total_mentions: Mapped[int] = mapped_column(Integer, nullable=False)
    labels_distribution: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    networks_distribution: Mapped[dict[str, int]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    pages: Mapped[list[SiteCrawlRunPage]] = relationship(back_populates="site_crawl_run")
    issues: Mapped[list[SiteCrawlRunIssue]] = relationship(back_populates="site_crawl_run")


class SiteCrawlRunPage(TimestampMixin, Base):
    """One persisted page-level summary belonging to a recursive crawl run."""

    __tablename__ = "site_crawl_run_pages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    site_crawl_run_id: Mapped[int] = mapped_column(
        ForeignKey("site_crawl_runs.id"),
        nullable=False,
        index=True,
    )
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    total_mentions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    labels_distribution: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    networks_distribution: Mapped[dict[str, int]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )

    site_crawl_run: Mapped[SiteCrawlRun] = relationship(back_populates="pages")


class SiteCrawlRunIssue(TimestampMixin, Base):
    """One persisted failed or rejected URL summary for a recursive crawl run."""

    __tablename__ = "site_crawl_run_issues"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    site_crawl_run_id: Mapped[int] = mapped_column(
        ForeignKey("site_crawl_runs.id"),
        nullable=False,
        index=True,
    )
    issue_type: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    depth: Mapped[int | None] = mapped_column(Integer, nullable=True)
    discovered_from: Mapped[str | None] = mapped_column(String(2048), nullable=True)

    site_crawl_run: Mapped[SiteCrawlRun] = relationship(back_populates="issues")


class Address(TimestampMixin, Base):
    """A normalized cryptocurrency address."""

    __tablename__ = "addresses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    value: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_value: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )
    network: Mapped[str] = mapped_column(String(20), nullable=False, index=True)

    mentions: Mapped[list[Mention]] = relationship(back_populates="address")


class Mention(TimestampMixin, Base):
    """One address mention inside a page."""

    __tablename__ = "mentions"
    __table_args__ = (
        UniqueConstraint(
            "page_id",
            "address_id",
            "start_offset",
            "end_offset",
            name="uq_mentions_page_address_offsets",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    page_id: Mapped[int] = mapped_column(ForeignKey("pages.id"), nullable=False, index=True)
    address_id: Mapped[int] = mapped_column(ForeignKey("addresses.id"), nullable=False, index=True)
    evidence_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[str] = mapped_column(String(50), nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)

    page: Mapped[Page] = relationship(back_populates="mentions")
    address: Mapped[Address] = relationship(back_populates="mentions")
    labels: Mapped[list[Label]] = relationship(back_populates="mention")
    predictions: Mapped[list[Prediction]] = relationship(back_populates="mention")


class Label(TimestampMixin, Base):
    """A weak or manual label attached to a mention."""

    __tablename__ = "labels"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mention_id: Mapped[int] = mapped_column(ForeignKey("mentions.id"), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    method: Mapped[str] = mapped_column(String(50), default="weak_rules", nullable=False)

    mention: Mapped[Mention] = relationship(back_populates="labels")


class Prediction(TimestampMixin, Base):
    """A model prediction attached to a mention."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mention_id: Mapped[int] = mapped_column(ForeignKey("mentions.id"), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    scores: Mapped[dict[str, float] | None] = mapped_column(JSON, nullable=True)

    mention: Mapped[Mention] = relationship(back_populates="predictions")
