"""FastAPI app for the MVP crypto-address labeling service."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from contexts.builder import AddressMention, SourceType, build_address_mentions
from crawler import crawl_site
from crawler.fetcher import FetchedPage, FetchFailure
from labeling import WeakLabelResult, label_address_mentions
from storage import (
    StorageRuntimeStatus,
    StorageService,
    inspect_storage_breakdown_view,
    inspect_storage_runtime,
    inspect_storage_summary,
)

DEFAULT_DEMO_DATASET = Path("datasets/demo/sample_contexts.jsonl")


class DemoDatasetRecord(BaseModel):
    """One synthetic fixture dataset item."""

    model_config = ConfigDict(frozen=True)

    id: str
    content: str
    source_url: str
    source_type: SourceType
    expected_label: str


class ScoreRequest(BaseModel):
    """Incoming score request."""

    text: str = Field(min_length=1)
    source_url: str
    source_type: SourceType | None = None


class ScoreResult(BaseModel):
    """One scored mention result."""

    address: str
    normalized_address: str
    network: str
    source_url: str
    domain: str | None
    page_title: str | None
    source_type: str
    evidence_text: str
    start: int
    end: int
    label: str
    confidence: float
    explanation: str
    matched_keywords: list[str]


class ScoreResponse(BaseModel):
    """Full score response."""

    source_url: str
    source_type: str | None
    total_mentions: int
    pipeline_latency_ms: float
    results: list[ScoreResult]


class MetricsSummaryResponse(BaseModel):
    """Small system summary based on storage or synthetic fixture data."""

    scope: str
    dataset_path: str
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
    model_artifact_exists: bool


class StorageHealthResponse(BaseModel):
    """Storage readiness state for the API process."""

    status: str
    storage_configured: bool
    schema_ready: bool
    has_data: bool
    is_empty: bool
    detail: str


class StorageEvidenceExampleResponse(BaseModel):
    """One read-only stored evidence preview item."""

    label: str
    source_url: str
    address: str
    evidence_text: str


class StorageBreakdownResponse(BaseModel):
    """Detailed storage-backed analytics payload for read-only API use."""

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
    evidence_examples: list[StorageEvidenceExampleResponse] | None
    detail: str


class CrawlSiteRequest(BaseModel):
    """Incoming recursive crawl request."""

    seed_urls: list[str] = Field(min_length=1)
    max_pages: int = Field(default=20, ge=1)
    max_depth: int = Field(default=1, ge=0)
    allow_domains: list[str] = Field(default_factory=list)
    refetch_existing: bool = False


class CrawlRunSummaryResponse(BaseModel):
    """Compact persisted run summary returned by crawl endpoints."""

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
    created_at: str


class CrawlSiteResponse(BaseModel):
    """API response for one recursive crawl execution."""

    run_id: int
    requested_urls: int
    accepted_urls: int
    rejected_urls: int
    fetched_pages: int
    failed_urls: int
    pages_with_mentions: int
    total_mentions: int
    success_rate: float | None
    failure_rate: float | None
    rejection_rate: float | None
    mention_yield: float | None
    labels_distribution: dict[str, int]
    networks_distribution: dict[str, int]


class CrawlRunPageTraceResponse(BaseModel):
    """One persisted page trace row for a crawl run."""

    id: int
    url: str
    status_code: int | None
    source_type: str | None
    total_mentions: int
    labels_distribution: dict[str, int]
    networks_distribution: dict[str, int]
    created_at: str


class CrawlRunIssueTraceResponse(BaseModel):
    """One persisted failure or rejection trace row for a crawl run."""

    id: int
    url: str
    status_code: int | None = None
    reason: str | None = None
    depth: int | None = None
    discovered_from: str | None = None
    created_at: str


class CrawlRunEvidenceResponse(BaseModel):
    """One persisted evidence example for a crawl run."""

    label: str
    confidence: float
    source_url: str
    address: str
    evidence_text: str


class CrawlRunArtifactTraceResponse(BaseModel):
    """Full persisted trace payload for one crawl run."""

    pages: list[CrawlRunPageTraceResponse]
    failures: list[CrawlRunIssueTraceResponse]
    rejections: list[CrawlRunIssueTraceResponse]


class CrawlRunArtifactResponse(BaseModel):
    """Defense-ready JSON artifact for one persisted crawl run."""

    run: CrawlRunSummaryResponse
    trace: CrawlRunArtifactTraceResponse
    evidence_examples: list[CrawlRunEvidenceResponse]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize optional storage backing for the API."""

    database_url = os.getenv("DATABASE_URL")
    storage_status = inspect_storage_runtime(database_url)
    storage_service = None
    if storage_status.status == "ready" and database_url:
        storage_service = StorageService(database_url)
    app.state.storage_service = storage_service
    app.state.storage_status = storage_status
    try:
        yield
    finally:
        if storage_service is not None:
            storage_service.close()


app = FastAPI(
    title="OSINT Crypto Address Labeling API",
    version="0.1.0",
    description="Minimal FastAPI service for crypto-address mention scoring.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Simple health check endpoint."""

    return {"status": "ok"}


@app.get("/health/storage", response_model=StorageHealthResponse)
def storage_health() -> StorageHealthResponse:
    """Report storage readiness and migration state."""

    configured = _storage_configured()
    ready = _storage_ready()
    if not configured:
        return StorageHealthResponse(
            status="disabled",
            storage_configured=False,
            schema_ready=False,
            has_data=False,
            is_empty=True,
            detail=_storage_detail(),
        )

    if ready:
        status = _storage_status()
        return StorageHealthResponse(
            status=status.status,
            storage_configured=status.storage_configured,
            schema_ready=status.schema_ready,
            has_data=status.has_data,
            is_empty=status.is_empty,
            detail=status.detail,
        )

    raise HTTPException(
        status_code=503,
        detail=StorageHealthResponse.model_validate(_storage_status().to_dict()).model_dump(mode="json"),
    )


@app.post("/score", response_model=ScoreResponse)
def score(payload: ScoreRequest) -> ScoreResponse:
    """Run the current MVP scoring pipeline over one text payload."""

    started_at = perf_counter()
    mentions = build_address_mentions(
        content=payload.text,
        source_url=payload.source_url,
        source_type=payload.source_type,
    )
    label_results = label_address_mentions(mentions)
    results = [
        ScoreResult.model_validate(_merge_mention_and_label(mention, label_result))
        for mention, label_result in zip(mentions, label_results, strict=False)
    ]
    storage_service = getattr(app.state, "storage_service", None)
    if storage_service is not None and _storage_ready():
        storage_service.persist_score(
            source_url=payload.source_url,
            raw_text=payload.text,
            source_type=payload.source_type or _infer_output_source_type(mentions) or "text",
            mentions=mentions,
            labels=label_results,
        )
    return ScoreResponse(
        source_url=payload.source_url,
        source_type=payload.source_type or _infer_output_source_type(mentions),
        total_mentions=len(results),
        pipeline_latency_ms=round((perf_counter() - started_at) * 1000, 3),
        results=results,
    )


@app.get("/metrics/summary", response_model=MetricsSummaryResponse)
def metrics_summary() -> MetricsSummaryResponse:
    """Return a compact summary over storage when configured, else fixture data."""

    if _storage_configured() and not _storage_ready():
        raise HTTPException(
            status_code=503,
            detail=_storage_detail(),
        )

    if _storage_ready():
        summary = inspect_storage_summary(os.getenv("DATABASE_URL"))
        if summary is None:
            raise HTTPException(
                status_code=503,
                detail=_storage_detail(),
            )
        return MetricsSummaryResponse(
            scope="storage",
            dataset_path=os.getenv("DATABASE_URL", ""),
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
            success_rate=summary.success_rate,
            failure_rate=summary.failure_rate,
            rejection_rate=summary.rejection_rate,
            mention_yield=summary.mention_yield,
            labels_distribution=summary.labels_distribution,
            model_artifact_exists=Path("artifacts/model.joblib").exists(),
        )

    records = _load_demo_dataset(DEFAULT_DEMO_DATASET)
    mentions: list[AddressMention] = []
    for record in records:
        mentions.extend(
            build_address_mentions(
                content=record.content,
                source_url=record.source_url,
                source_type=record.source_type,
            )
        )

    unique_domains = {mention.domain for mention in mentions if mention.domain}
    labels_distribution: dict[str, int] = {}
    for record in records:
        labels_distribution[record.expected_label] = (
            labels_distribution.get(record.expected_label, 0) + 1
        )

    return MetricsSummaryResponse(
        scope="demo_dataset",
        dataset_path=str(DEFAULT_DEMO_DATASET),
        total_fetch_attempts=0,
        successful_fetches=0,
        failed_fetches=0,
        policy_rejections=0,
        total_pages=len(records),
        pages_with_mentions=sum(1 for record in records if record.content),
        total_contexts=len(records),
        unique_addresses=len({mention.normalized_address for mention in mentions}),
        unique_sources=len({record.source_url for record in records}),
        unique_domains=len(unique_domains),
        success_rate=None,
        failure_rate=None,
        rejection_rate=None,
        mention_yield=None,
        labels_distribution=dict(sorted(labels_distribution.items())),
        model_artifact_exists=Path("artifacts/model.joblib").exists(),
    )


@app.get("/metrics/storage-breakdown", response_model=StorageBreakdownResponse)
def storage_breakdown() -> StorageBreakdownResponse:
    """Return detailed storage-backed analytics and evidence previews."""

    payload = inspect_storage_breakdown_view(os.getenv("DATABASE_URL"))
    if payload.status == "not_ready":
        raise HTTPException(
            status_code=503,
            detail=payload.to_dict(),
        )
    return StorageBreakdownResponse.model_validate(payload.to_dict())


@app.post("/crawl-site", response_model=CrawlSiteResponse)
def crawl_site_endpoint(payload: CrawlSiteRequest) -> CrawlSiteResponse:
    """Run recursive same-domain crawl and persist one site crawl run."""

    storage_service = _require_ready_storage_service()
    should_skip_url = _build_api_existing_page_skipper(
        storage_service=storage_service,
        refetch_existing=payload.refetch_existing,
    )
    site_result = crawl_site(
        payload.seed_urls,
        max_pages=payload.max_pages,
        max_depth=payload.max_depth,
        allow_domains=payload.allow_domains,
        should_skip_url=should_skip_url,
    )
    processed = _process_api_site_crawl_result(site_result)
    run_id = storage_service.record_site_crawl_run(
        seed_urls=site_result.seed_urls,
        allow_domains=site_result.allow_domains,
        max_depth=site_result.max_depth,
        max_pages=site_result.max_pages,
        discovered_urls=site_result.discovered_urls,
        duplicate_urls_skipped=site_result.duplicate_urls_skipped,
        skipped_existing_urls=site_result.skipped_existing_urls,
        requested_urls=int(processed["requested_urls"]),
        accepted_urls=int(processed["accepted_urls"]),
        rejected_urls=int(processed["rejected_urls"]),
        fetched_pages=int(processed["fetched_pages"]),
        failed_urls=int(processed["failed_urls"]),
        pages_with_mentions=int(processed["pages_with_mentions"]),
        total_mentions=int(processed["total_mentions"]),
        labels_distribution=dict(processed["labels_distribution"]),
        networks_distribution=dict(processed["networks_distribution"]),
        page_summaries=list(processed["page_summaries"]),
        issue_summaries=list(processed["failure_summaries"])
        + list(processed["rejection_summaries"]),
    )
    return CrawlSiteResponse(
        run_id=run_id,
        requested_urls=int(processed["requested_urls"]),
        accepted_urls=int(processed["accepted_urls"]),
        rejected_urls=int(processed["rejected_urls"]),
        fetched_pages=int(processed["fetched_pages"]),
        failed_urls=int(processed["failed_urls"]),
        pages_with_mentions=int(processed["pages_with_mentions"]),
        total_mentions=int(processed["total_mentions"]),
        success_rate=processed["success_rate"],
        failure_rate=processed["failure_rate"],
        rejection_rate=processed["rejection_rate"],
        mention_yield=processed["mention_yield"],
        labels_distribution=dict(processed["labels_distribution"]),
        networks_distribution=dict(processed["networks_distribution"]),
    )


@app.get("/crawl-runs/{run_id}/artifact", response_model=CrawlRunArtifactResponse)
def crawl_run_artifact(run_id: int) -> CrawlRunArtifactResponse:
    """Return full persisted JSON artifact for one recursive crawl run."""

    storage_service = _require_ready_storage_service()
    run = storage_service.get_site_crawl_run_by_id(run_id)
    if run is None:
        raise HTTPException(
            status_code=404,
            detail=f"Site crawl run with id={run_id} was not found.",
        )
    pages = storage_service.list_site_crawl_run_pages(run_id=run_id)
    issues = storage_service.list_site_crawl_run_issues(run_id=run_id)
    examples = storage_service.list_site_crawl_run_examples(run_id=run_id, limit=5)
    failures = [issue for issue in issues if issue.issue_type == "failure"]
    rejections = [issue for issue in issues if issue.issue_type == "rejection"]
    return CrawlRunArtifactResponse(
        run=_build_api_run_summary(run),
        trace=CrawlRunArtifactTraceResponse(
            pages=[
                CrawlRunPageTraceResponse(
                    id=page.id,
                    url=page.url,
                    status_code=page.status_code,
                    source_type=page.source_type,
                    total_mentions=page.total_mentions,
                    labels_distribution=page.labels_distribution,
                    networks_distribution=page.networks_distribution,
                    created_at=page.created_at.isoformat(),
                )
                for page in pages
            ],
            failures=[
                CrawlRunIssueTraceResponse(
                    id=issue.id,
                    url=issue.url,
                    status_code=issue.status_code,
                    reason=issue.reason,
                    created_at=issue.created_at.isoformat(),
                )
                for issue in failures
            ],
            rejections=[
                CrawlRunIssueTraceResponse(
                    id=issue.id,
                    url=issue.url,
                    reason=issue.reason,
                    depth=issue.depth,
                    discovered_from=issue.discovered_from,
                    created_at=issue.created_at.isoformat(),
                )
                for issue in rejections
            ],
        ),
        evidence_examples=[
            CrawlRunEvidenceResponse(
                label=example.label,
                confidence=example.confidence,
                source_url=example.source_url,
                address=example.address,
                evidence_text=example.evidence_text,
            )
            for example in examples
        ],
    )


def _storage_configured() -> bool:
    return _storage_status().storage_configured


def _storage_ready() -> bool:
    return _storage_status().schema_ready


def _storage_detail() -> str:
    return _storage_status().detail


def _storage_status() -> StorageRuntimeStatus:
    status = getattr(
        app.state,
        "storage_status",
        StorageRuntimeStatus(
            status="disabled",
            storage_configured=False,
            schema_ready=False,
            has_data=False,
            is_empty=True,
            database_url=None,
            detail="Storage status is unknown.",
        ),
    )
    storage_service = getattr(app.state, "storage_service", None)
    if status.schema_ready and storage_service is not None:
        presence = storage_service.get_data_presence()
        return replace(
            status,
            has_data=presence.has_data,
            is_empty=presence.is_empty,
        )
    return status


def _merge_mention_and_label(
    mention: AddressMention,
    label_result: WeakLabelResult,
) -> dict[str, object]:
    merged = mention.model_dump(mode="json")
    merged.update(
        {
            "label": label_result.label,
            "confidence": label_result.confidence,
            "explanation": label_result.explanation,
            "matched_keywords": label_result.matched_keywords,
        }
    )
    return merged


def _infer_output_source_type(mentions: list[AddressMention]) -> str | None:
    if not mentions:
        return None
    return mentions[0].source_type


def _load_demo_dataset(dataset: Path) -> list[DemoDatasetRecord]:
    records: list[DemoDatasetRecord] = []
    for line in dataset.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(DemoDatasetRecord.model_validate_json(stripped))
    return records


def _require_ready_storage_service() -> StorageService:
    if not _storage_configured() or not _storage_ready():
        raise HTTPException(status_code=503, detail=_storage_detail())
    storage_service = getattr(app.state, "storage_service", None)
    if storage_service is None:
        raise HTTPException(status_code=503, detail=_storage_detail())
    return storage_service


def _build_api_existing_page_skipper(
    *,
    storage_service: StorageService,
    refetch_existing: bool,
) -> callable | None:
    if refetch_existing:
        return None

    cache: dict[str, bool] = {}

    def should_skip(url: str) -> bool:
        if url not in cache:
            new_urls, _skipped_urls = storage_service.split_new_page_urls([url])
            cache[url] = not new_urls
        return cache[url]

    return should_skip


def _process_api_site_crawl_result(site_result: object) -> dict[str, object]:
    labels_distribution: dict[str, int] = {}
    networks_distribution: dict[str, int] = {}
    pages_with_mentions = 0
    total_mentions = 0
    page_summaries: list[dict[str, object]] = []
    failure_summaries: list[dict[str, object]] = []
    rejection_summaries: list[dict[str, object]] = []
    storage_service = _require_ready_storage_service()

    for page in site_result.pages:
        assert isinstance(page, FetchedPage)
        mentions = build_address_mentions(
            content=page.content,
            source_url=page.url,
            source_type=page.source_type,
        )
        label_results = label_address_mentions(mentions)
        if mentions:
            pages_with_mentions += 1
        total_mentions += len(mentions)
        page_labels_distribution: dict[str, int] = {}
        page_networks_distribution: dict[str, int] = {}
        for mention, label_result in zip(mentions, label_results, strict=False):
            labels_distribution[label_result.label] = (
                labels_distribution.get(label_result.label, 0) + 1
            )
            networks_distribution[mention.network] = (
                networks_distribution.get(mention.network, 0) + 1
            )
            page_labels_distribution[label_result.label] = (
                page_labels_distribution.get(label_result.label, 0) + 1
            )
            page_networks_distribution[mention.network] = (
                page_networks_distribution.get(mention.network, 0) + 1
            )
        storage_service.record_fetch_result(page)
        storage_service.persist_score(
            source_url=page.url,
            raw_text=page.content,
            source_type=page.source_type,
            fetched_at=page.fetched_at,
            mentions=mentions,
            labels=label_results,
        )
        page_summaries.append(
            {
                "url": page.url,
                "status_code": page.status_code,
                "source_type": page.source_type,
                "total_mentions": len(mentions),
                "labels_distribution": dict(sorted(page_labels_distribution.items())),
                "networks_distribution": dict(sorted(page_networks_distribution.items())),
            }
        )

    for failure in site_result.failures:
        assert isinstance(failure, FetchFailure)
        storage_service.record_fetch_result(failure)
        failure_summaries.append(
            {
                "issue_type": "failure",
                "url": failure.url,
                "status_code": failure.status_code,
                "reason": failure.error,
            }
        )

    for rejection in site_result.rejections:
        storage_service.record_policy_rejection(
            url=rejection.url,
            reason=rejection.reason,
        )
        rejection_summaries.append(
            {
                "issue_type": "rejection",
                "url": rejection.url,
                "reason": rejection.reason,
                "depth": rejection.depth,
                "discovered_from": rejection.discovered_from,
            }
        )

    requested_urls = (
        len(site_result.pages)
        + len(site_result.failures)
        + len(site_result.rejections)
        + site_result.skipped_existing_urls
    )
    return {
        "requested_urls": requested_urls,
        "accepted_urls": len(site_result.pages) + len(site_result.failures),
        "rejected_urls": len(site_result.rejections),
        "fetched_pages": len(site_result.pages),
        "failed_urls": len(site_result.failures),
        "pages_with_mentions": pages_with_mentions,
        "total_mentions": total_mentions,
        "success_rate": _safe_ratio(len(site_result.pages), requested_urls),
        "failure_rate": _safe_ratio(len(site_result.failures), requested_urls),
        "rejection_rate": _safe_ratio(len(site_result.rejections), requested_urls),
        "mention_yield": _safe_ratio(pages_with_mentions, len(site_result.pages)),
        "labels_distribution": dict(sorted(labels_distribution.items())),
        "networks_distribution": dict(sorted(networks_distribution.items())),
        "page_summaries": page_summaries,
        "failure_summaries": failure_summaries,
        "rejection_summaries": rejection_summaries,
    }


def _build_api_run_summary(run: object) -> CrawlRunSummaryResponse:
    return CrawlRunSummaryResponse(
        id=run.id,
        seed_urls=list(run.seed_urls),
        allow_domains=list(run.allow_domains),
        max_depth=run.max_depth,
        max_pages=run.max_pages,
        discovered_urls=run.discovered_urls,
        duplicate_urls_skipped=run.duplicate_urls_skipped,
        skipped_existing_urls=run.skipped_existing_urls,
        requested_urls=run.requested_urls,
        accepted_urls=run.accepted_urls,
        rejected_urls=run.rejected_urls,
        fetched_pages=run.fetched_pages,
        failed_urls=run.failed_urls,
        pages_with_mentions=run.pages_with_mentions,
        total_mentions=run.total_mentions,
        labels_distribution=dict(run.labels_distribution),
        networks_distribution=dict(run.networks_distribution),
        created_at=run.created_at.isoformat(),
    )


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator
