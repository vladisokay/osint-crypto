"""Typer CLI for the MVP crypto-address labeling pipeline."""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Annotated
from urllib.parse import urlparse

import typer
from fastapi.testclient import TestClient
from httpx import Response
from pydantic import BaseModel, ConfigDict

from api.main import app as api_app
from classifier.train import DEFAULT_DATASET_PATH
from contexts.builder import AddressMention, SourceType, build_address_mentions
from crawler import (
    crawl_site,
    discover_seed_urls,
    fetch_open_pages,
    load_source_registry,
    validate_source_registry,
)
from crawler.fetcher import FetchedPage, FetchFailure
from datasets.crawl_fixture import (
    DEFAULT_CRAWL_FIXTURE_OUTPUT_DIR,
    DEFAULT_CRAWL_FIXTURE_PAGE_COUNT,
    generate_large_crawl_fixture,
)
from datasets.generate import (
    DEFAULT_CLASSIFIER_PER_LABEL,
    DEFAULT_EDGE_CASE_RECORDS,
    DEFAULT_VALIDATION_PER_LABEL,
    generate_large_datasets,
)
from datasets.generate import DEFAULT_OUTPUT_DIR as DEFAULT_GENERATED_DATASETS_DIR
from extractors import ExtractedAddress, extract_addresses
from labeling import WeakLabelResult, label_address_mentions
from report.benchmark import (
    DEFAULT_BENCHMARK_JSON_PATH,
    DEFAULT_BENCHMARK_MARKDOWN_PATH,
    DEFAULT_CRAWL_ITERATIONS,
    DEFAULT_DEFENSE_METRICS_PATH,
    DEFAULT_METRICS_ITERATIONS,
    DEFAULT_PREDICTION_REPETITIONS,
    DEFAULT_SCORE_ITERATIONS,
    DEFAULT_STORAGE_RECORDS,
    DEFAULT_THESIS_METRICS_PATH,
    generate_benchmark_reports,
)
from report.generate import DEFAULT_OUTPUT_PATH, generate_report, run_report_generation
from report.open_web_validation import (
    DEFAULT_OPEN_WEB_VALIDATION_JSON_PATH,
    DEFAULT_OPEN_WEB_VALIDATION_MANIFEST_PATH,
    DEFAULT_OPEN_WEB_VALIDATION_MARKDOWN_PATH,
    generate_open_web_validation_report,
)
from report.validation import (
    DEFAULT_VALIDATION_DATASETS,
    DEFAULT_VALIDATION_SUMMARY_JSON_PATH,
    DEFAULT_VALIDATION_SUMMARY_MARKDOWN_PATH,
    generate_validation_summary,
)
from report.validation_pack import (
    DEFAULT_VALIDATION_PACK_JSON_PATH,
    DEFAULT_VALIDATION_PACK_MARKDOWN_PATH,
    generate_validation_pack,
)
from storage import (
    StorageService,
    inspect_database_target,
    inspect_postgres_connection,
    inspect_storage_breakdown_view,
    inspect_storage_runtime,
    inspect_storage_summary_view,
)

DEFAULT_SOURCE_URL = "https://local.input/"
DEFAULT_DEMO_DATASET = Path("datasets/demo/sample_contexts.jsonl")
DEFAULT_LARGE_OPEN_WEB_VALIDATION_MANIFEST_PATH = Path(
    "datasets/demo/open_web_validation_urls_large.json"
)
DEFAULT_LARGE_OPEN_WEB_VALIDATION_MARKDOWN_PATH = Path("report/open_web_validation_large.md")
DEFAULT_LARGE_OPEN_WEB_VALIDATION_JSON_PATH = Path("report/open_web_validation_large.json")
DEFAULT_MAX_CRAWL_URLS = 20
DEFAULT_STORAGE_SMOKE_TEXT = (
    "This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa."
)
DEFAULT_STORAGE_SMOKE_URL = "https://storage-smoke.local/check"
TextOption = Annotated[
    str | None,
    typer.Option(help="Raw text or HTML content."),
]
FileOption = Annotated[
    Path | None,
    typer.Option(exists=True, dir_okay=False, readable=True),
]
SourceUrlOption = Annotated[
    str,
    typer.Option(help="Source URL for the content."),
]
SourceTypeOption = Annotated[
    SourceType | None,
    typer.Option(help="Optional input type override."),
]
DatasetOption = Annotated[
    Path,
    typer.Option(
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to a synthetic JSONL fixture dataset.",
    ),
]
UrlsFileOption = Annotated[
    Path,
    typer.Option(
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to a text file with one URL per line.",
    ),
]
RegistryFileOption = Annotated[
    Path,
    typer.Option(
        exists=True,
        dir_okay=False,
        readable=True,
        help="Path to a JSON source registry file.",
    ),
]
MaxUrlsOption = Annotated[
    int,
    typer.Option(min=1, help="Maximum number of URLs allowed in the input file."),
]
MaxDepthOption = Annotated[
    int,
    typer.Option(min=0, help="Maximum recursive crawl depth from the seed URL."),
]
AllowDomainsOption = Annotated[
    list[str] | None,
    typer.Option(
        "--allow-domain",
        help="Optional domain allowlist for crawl input. Can be passed multiple times.",
    ),
]
SeedUrlOption = Annotated[
    list[str],
    typer.Option(
        "--seed-url",
        help="Seed URL for recursive site crawling. Can be passed multiple times.",
    ),
]
MaxDiscoveredUrlsOption = Annotated[
    int,
    typer.Option(min=1, help="Maximum number of discovered seed URLs per source."),
]
RefetchExistingOption = Annotated[
    bool,
    typer.Option(
        "--refetch-existing",
        help="Disable storage-backed dedup and refetch already persisted discovered URLs.",
    ),
]

app = typer.Typer(help="OSINT crypto-address labeling CLI.")


class DemoDatasetRecord(BaseModel):
    """One synthetic fixture dataset item."""

    model_config = ConfigDict(frozen=True)

    id: str
    content: str
    source_url: str
    source_type: SourceType
    expected_label: str | None = None
    expected_mention_count: int | None = None
    expected_match: bool = True


@app.command("storage-check")
def storage_check() -> None:
    """Report whether storage is configured and ready for runtime use."""

    payload = _get_storage_status_payload()
    _emit_json(payload)
    if payload["status"] == "not_ready":
        raise typer.Exit(code=1)


@app.command("postgres-check")
def postgres_check() -> None:
    """Report whether DATABASE_URL points to a PostgreSQL target."""

    payload = inspect_database_target(os.getenv("DATABASE_URL")).to_dict()
    _emit_json(payload)
    if not payload["is_postgres"]:
        raise typer.Exit(code=1)


@app.command("postgres-live-check")
def postgres_live_check() -> None:
    """Verify that the configured PostgreSQL target is reachable."""

    payload = inspect_postgres_connection(os.getenv("DATABASE_URL")).to_dict()
    _emit_json(payload)
    if not payload["can_connect"]:
        raise typer.Exit(code=1)


@app.command("storage-summary")
def storage_summary() -> None:
    """Return the current live storage summary for a configured database."""

    payload = _get_storage_summary_view_payload()
    _emit_json(payload)
    if payload["storage"]["status"] == "not_ready":
        raise typer.Exit(code=1)


@app.command("storage-clear")
def storage_clear(
    confirm_local_dev: Annotated[
        bool,
        typer.Option(
            "--confirm-local-dev",
            help="Required confirmation for clearing local development storage data.",
        ),
    ] = False,
) -> None:
    """Clear persisted runtime data from configured local development storage."""

    status = _get_storage_status_payload()
    if status["status"] != "ready":
        _emit_json({"status": "not_ready", "storage": status, "summary": None})
        raise typer.Exit(code=1)
    if not confirm_local_dev:
        _emit_json(
            {
                "status": "confirmation_required",
                "storage": status,
                "summary": None,
                "detail": "Pass --confirm-local-dev to clear local development storage data.",
            }
        )
        raise typer.Exit(code=1)

    storage_service = StorageService(str(status["database_url"]))
    try:
        before = storage_service.get_summary()
        after = storage_service.clear_runtime_data()
    finally:
        storage_service.close()

    _emit_json(
        {
            "status": "ok",
            "storage": _get_storage_status_payload(),
            "before": _storage_summary_to_dict(before),
            "after": _storage_summary_to_dict(after),
        }
    )


@app.command("storage-breakdown")
def storage_breakdown() -> None:
    """Return detailed read-only storage analytics and evidence previews."""

    status = _get_storage_status_payload()
    payload = {
        "storage": status,
        "breakdown": _get_storage_breakdown_payload() if status["status"] == "ready" else None,
    }
    _emit_json(payload)
    if status["status"] == "not_ready":
        raise typer.Exit(code=1)


@app.command("crawl-runs")
def crawl_runs(
    limit: Annotated[
        int,
        typer.Option(min=1, max=20, help="Maximum number of recent crawl runs to return."),
    ] = 5,
) -> None:
    """Return recent persisted recursive site crawl runs."""

    status = _get_storage_status_payload()
    if status["status"] != "ready":
        _emit_json({"storage": status, "runs": None})
        raise typer.Exit(code=1 if status["status"] == "not_ready" else 0)

    storage_service = StorageService(str(status["database_url"]))
    try:
        runs = storage_service.list_recent_site_crawl_runs(limit=limit)
    finally:
        storage_service.close()

    _emit_json(
        {
            "storage": status,
            "total_runs": len(runs),
            "runs": [
                {
                    "id": run.id,
                    "seed_urls": run.seed_urls,
                    "allow_domains": run.allow_domains,
                    "max_depth": run.max_depth,
                    "max_pages": run.max_pages,
                    "discovered_urls": run.discovered_urls,
                    "duplicate_urls_skipped": run.duplicate_urls_skipped,
                    "skipped_existing_urls": run.skipped_existing_urls,
                    "requested_urls": run.requested_urls,
                    "accepted_urls": run.accepted_urls,
                    "rejected_urls": run.rejected_urls,
                    "fetched_pages": run.fetched_pages,
                    "failed_urls": run.failed_urls,
                    "pages_with_mentions": run.pages_with_mentions,
                    "total_mentions": run.total_mentions,
                    "labels_distribution": run.labels_distribution,
                    "networks_distribution": run.networks_distribution,
                    "created_at": run.created_at.isoformat(),
                }
                for run in runs
            ],
        }
    )


@app.command("crawl-run-show")
def crawl_run_show(
    run_id: Annotated[
        int,
        typer.Option(min=1, help="Persisted crawl run identifier."),
    ],
) -> None:
    """Return one persisted recursive site crawl run by id."""

    status = _get_storage_status_payload()
    if status["status"] != "ready":
        _emit_json({"storage": status, "run": None})
        raise typer.Exit(code=1 if status["status"] == "not_ready" else 0)

    storage_service = StorageService(str(status["database_url"]))
    try:
        run = storage_service.get_site_crawl_run_by_id(run_id)
    finally:
        storage_service.close()

    if run is None:
        _emit_json(
            {
                "storage": status,
                "run": None,
                "detail": f"Site crawl run with id={run_id} was not found.",
            }
        )
        raise typer.Exit(code=1)

    _emit_json(
        {
            "storage": status,
            "run": {
                "id": run.id,
                "seed_urls": run.seed_urls,
                "allow_domains": run.allow_domains,
                "max_depth": run.max_depth,
                "max_pages": run.max_pages,
                "discovered_urls": run.discovered_urls,
                "duplicate_urls_skipped": run.duplicate_urls_skipped,
                "skipped_existing_urls": run.skipped_existing_urls,
                "requested_urls": run.requested_urls,
                "accepted_urls": run.accepted_urls,
                "rejected_urls": run.rejected_urls,
                "fetched_pages": run.fetched_pages,
                "failed_urls": run.failed_urls,
                "pages_with_mentions": run.pages_with_mentions,
                "total_mentions": run.total_mentions,
                "labels_distribution": run.labels_distribution,
                "networks_distribution": run.networks_distribution,
                "created_at": run.created_at.isoformat(),
            },
        }
    )


@app.command("crawl-run-pages")
def crawl_run_pages(
    run_id: Annotated[
        int,
        typer.Option(min=1, help="Persisted crawl run identifier."),
    ],
    limit: Annotated[
        int,
        typer.Option(min=1, max=200, help="Maximum number of persisted page summaries."),
    ] = 100,
) -> None:
    """Return persisted page-level summaries for one recursive crawl run."""

    status = _get_storage_status_payload()
    if status["status"] != "ready":
        _emit_json({"storage": status, "pages": None})
        raise typer.Exit(code=1 if status["status"] == "not_ready" else 0)

    storage_service = StorageService(str(status["database_url"]))
    try:
        run = storage_service.get_site_crawl_run_by_id(run_id)
        pages = storage_service.list_site_crawl_run_pages(run_id=run_id, limit=limit)
    finally:
        storage_service.close()

    if run is None:
        _emit_json(
            {
                "storage": status,
                "pages": None,
                "detail": f"Site crawl run with id={run_id} was not found.",
            }
        )
        raise typer.Exit(code=1)

    _emit_json(
        {
            "storage": status,
            "run": {
                "id": run.id,
                "seed_urls": run.seed_urls,
                "created_at": run.created_at.isoformat(),
            },
            "total_pages": len(pages),
            "pages": [
                {
                    "id": page.id,
                    "site_crawl_run_id": page.site_crawl_run_id,
                    "url": page.url,
                    "status_code": page.status_code,
                    "source_type": page.source_type,
                    "total_mentions": page.total_mentions,
                    "labels_distribution": page.labels_distribution,
                    "networks_distribution": page.networks_distribution,
                    "created_at": page.created_at.isoformat(),
                }
                for page in pages
            ],
        }
    )


@app.command("crawl-run-trace")
def crawl_run_trace(
    run_id: Annotated[
        int,
        typer.Option(min=1, help="Persisted crawl run identifier."),
    ],
    limit: Annotated[
        int,
        typer.Option(min=1, max=400, help="Maximum number of persisted trace rows per type."),
    ] = 200,
) -> None:
    """Return persisted page, failure, and rejection trace for one crawl run."""

    status = _get_storage_status_payload()
    if status["status"] != "ready":
        _emit_json({"storage": status, "trace": None})
        raise typer.Exit(code=1 if status["status"] == "not_ready" else 0)

    storage_service = StorageService(str(status["database_url"]))
    try:
        run = storage_service.get_site_crawl_run_by_id(run_id)
        pages = storage_service.list_site_crawl_run_pages(run_id=run_id, limit=limit)
        issues = storage_service.list_site_crawl_run_issues(run_id=run_id, limit=limit)
    finally:
        storage_service.close()

    if run is None:
        _emit_json(
            {
                "storage": status,
                "trace": None,
                "detail": f"Site crawl run with id={run_id} was not found.",
            }
        )
        raise typer.Exit(code=1)

    failures = [issue for issue in issues if issue.issue_type == "failure"]
    rejections = [issue for issue in issues if issue.issue_type == "rejection"]
    _emit_json(
        {
            "storage": status,
            "run": {
                "id": run.id,
                "seed_urls": run.seed_urls,
                "created_at": run.created_at.isoformat(),
            },
            "trace": {
                "pages": [
                    {
                        "id": page.id,
                        "url": page.url,
                        "status_code": page.status_code,
                        "source_type": page.source_type,
                        "total_mentions": page.total_mentions,
                        "labels_distribution": page.labels_distribution,
                        "networks_distribution": page.networks_distribution,
                    }
                    for page in pages
                ],
                "failures": [
                    {
                        "id": issue.id,
                        "url": issue.url,
                        "status_code": issue.status_code,
                        "reason": issue.reason,
                    }
                    for issue in failures
                ],
                "rejections": [
                    {
                        "id": issue.id,
                        "url": issue.url,
                        "reason": issue.reason,
                        "depth": issue.depth,
                        "discovered_from": issue.discovered_from,
                    }
                    for issue in rejections
                ],
            },
        }
    )


@app.command("crawl-run-evidence")
def crawl_run_evidence(
    run_id: Annotated[
        int,
        typer.Option(min=1, help="Persisted crawl run identifier."),
    ],
    limit: Annotated[
        int,
        typer.Option(min=1, max=20, help="Maximum number of evidence examples."),
    ] = 5,
) -> None:
    """Return persisted evidence examples for one recursive crawl run."""

    status = _get_storage_status_payload()
    if status["status"] != "ready":
        _emit_json({"storage": status, "examples": None})
        raise typer.Exit(code=1 if status["status"] == "not_ready" else 0)

    storage_service = StorageService(str(status["database_url"]))
    try:
        run = storage_service.get_site_crawl_run_by_id(run_id)
        examples = storage_service.list_site_crawl_run_examples(run_id=run_id, limit=limit)
    finally:
        storage_service.close()

    if run is None:
        _emit_json(
            {
                "storage": status,
                "examples": None,
                "detail": f"Site crawl run with id={run_id} was not found.",
            }
        )
        raise typer.Exit(code=1)

    _emit_json(
        {
            "storage": status,
            "run": {
                "id": run.id,
                "seed_urls": run.seed_urls,
                "created_at": run.created_at.isoformat(),
            },
            "total_examples": len(examples),
            "examples": [
                {
                    "label": example.label,
                    "confidence": example.confidence,
                    "source_url": example.source_url,
                    "address": example.address,
                    "evidence_text": example.evidence_text,
                }
                for example in examples
            ],
        }
    )


@app.command("crawl-run-export")
def crawl_run_export(
    run_id: Annotated[
        int,
        typer.Option(min=1, help="Persisted crawl run identifier."),
    ],
    output: Annotated[
        Path,
        typer.Option(help="Path to the markdown summary file."),
    ],
) -> None:
    """Export one persisted recursive crawl run as a markdown summary."""

    status = _get_storage_status_payload()
    if status["status"] != "ready":
        _emit_json({"storage": status, "run": None, "output_path": str(output)})
        raise typer.Exit(code=1 if status["status"] == "not_ready" else 0)

    storage_service = StorageService(str(status["database_url"]))
    try:
        run = storage_service.get_site_crawl_run_by_id(run_id)
        pages = storage_service.list_site_crawl_run_pages(run_id=run_id)
        issues = storage_service.list_site_crawl_run_issues(run_id=run_id)
        examples = storage_service.list_site_crawl_run_examples(run_id=run_id, limit=5)
    finally:
        storage_service.close()

    if run is None:
        _emit_json(
            {
                "storage": status,
                "run": None,
                "output_path": str(output),
                "detail": f"Site crawl run with id={run_id} was not found.",
            }
        )
        raise typer.Exit(code=1)

    markdown = _build_crawl_run_markdown(
        run,
        pages=pages,
        issues=issues,
        examples=examples,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")
    _emit_json(
        {
            "storage": status,
            "output_path": str(output),
            "run": {
                "id": run.id,
                "seed_urls": run.seed_urls,
                "allow_domains": run.allow_domains,
                "max_depth": run.max_depth,
                "max_pages": run.max_pages,
                "requested_urls": run.requested_urls,
                "accepted_urls": run.accepted_urls,
                "rejected_urls": run.rejected_urls,
                "fetched_pages": run.fetched_pages,
                "failed_urls": run.failed_urls,
                "pages_with_mentions": run.pages_with_mentions,
                "total_mentions": run.total_mentions,
                "labels_distribution": run.labels_distribution,
                "networks_distribution": run.networks_distribution,
                "created_at": run.created_at.isoformat(),
            },
        }
    )


@app.command("crawl-run-artifact")
def crawl_run_artifact(
    run_id: Annotated[
        int,
        typer.Option(min=1, help="Persisted crawl run identifier."),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory where markdown and JSON artifacts will be written."),
    ],
) -> None:
    """Export one persisted recursive crawl run as markdown and JSON artifacts."""

    status = _get_storage_status_payload()
    if status["status"] != "ready":
        _emit_json({"storage": status, "artifact": None, "output_dir": str(output_dir)})
        raise typer.Exit(code=1 if status["status"] == "not_ready" else 0)

    storage_service = StorageService(str(status["database_url"]))
    try:
        run = storage_service.get_site_crawl_run_by_id(run_id)
        pages = storage_service.list_site_crawl_run_pages(run_id=run_id)
        issues = storage_service.list_site_crawl_run_issues(run_id=run_id)
        examples = storage_service.list_site_crawl_run_examples(run_id=run_id, limit=5)
    finally:
        storage_service.close()

    if run is None:
        _emit_json(
            {
                "storage": status,
                "artifact": None,
                "output_dir": str(output_dir),
                "detail": f"Site crawl run with id={run_id} was not found.",
            }
        )
        raise typer.Exit(code=1)

    artifact_payload = _build_crawl_run_artifact_payload(
        run,
        pages=pages,
        issues=issues,
        examples=examples,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / f"crawl_run_{run_id}.md"
    json_path = output_dir / f"crawl_run_{run_id}.json"
    markdown_path.write_text(
        _build_crawl_run_markdown(
            run,
            pages=pages,
            issues=issues,
            examples=examples,
        ),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps(artifact_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _emit_json(
        {
            "storage": status,
            "artifact": {
                "run_id": run.id,
                "markdown_path": str(markdown_path),
                "json_path": str(json_path),
                "pages": len(pages),
                "issues": len(issues),
                "examples": len(examples),
            },
        }
    )


@app.command("storage-smoke")
def storage_smoke(
    text: TextOption = None,
    file: FileOption = None,
    source_url: SourceUrlOption = DEFAULT_STORAGE_SMOKE_URL,
    source_type: SourceTypeOption = None,
) -> None:
    """Run a small end-to-end persistence smoke check against configured storage."""

    before_status = _get_storage_status_payload()
    if before_status["status"] != "ready":
        _emit_json(before_status)
        raise typer.Exit(code=1)

    content = (
        _resolve_input(text=text, file=file)
        if text is not None or file is not None
        else DEFAULT_STORAGE_SMOKE_TEXT
    )
    mentions = build_address_mentions(
        content=content,
        source_url=source_url,
        source_type=source_type,
    )
    label_results = label_address_mentions(mentions)
    before_view = _get_storage_summary_view_payload()
    before_summary = before_view["summary"]

    _persist_if_configured(
        source_url=source_url,
        raw_text=content,
        source_type=source_type or _infer_output_source_type(mentions) or "text",
        mentions=mentions,
        labels=label_results,
    )

    after_view = _get_storage_summary_view_payload()
    after_status = after_view["storage"]
    after_summary = after_view["summary"]
    _emit_json(
        {
            "status": "ok",
            "database_url": before_status["database_url"],
            "before": {
                "storage": before_view["storage"],
                "summary": before_summary,
            },
            "persisted": {
                "source_url": source_url,
                "source_type": source_type or _infer_output_source_type(mentions),
                "total_mentions": len(mentions),
                "labels": [label.label for label in label_results],
            },
            "after": {
                "storage": after_status,
                "summary": after_summary,
            },
            "delta": _compute_summary_delta(before_summary, after_summary),
        }
    )


@app.command("api-smoke")
def api_smoke() -> None:
    """Run an in-process smoke check over the main API storage endpoints."""

    with TestClient(api_app) as client:
        health_response = client.get("/health/storage")
        summary_response = client.get("/metrics/summary")
        breakdown_response = client.get("/metrics/storage-breakdown")

    payload = {
        "status": "ok" if all(
            response.status_code < 400
            for response in (health_response, summary_response, breakdown_response)
        ) else "not_ready",
        "endpoints": {
            "health_storage": _build_api_smoke_response(health_response),
            "metrics_summary": _build_api_smoke_response(summary_response),
            "metrics_storage_breakdown": _build_api_smoke_response(breakdown_response),
        },
    }
    _emit_json(payload)
    if payload["status"] != "ok":
        raise typer.Exit(code=1)


@app.command("report-smoke")
def report_smoke(
    output: Annotated[
        Path,
        typer.Option(help="Path to the generated markdown report."),
    ] = DEFAULT_OUTPUT_PATH,
) -> None:
    """Run a storage-aware smoke check for markdown report generation."""

    summary, exit_code = run_report_generation(output_path=output)
    payload = {
        "status": "ok" if exit_code == 0 else "not_ready",
        "report": summary,
    }
    _emit_json(payload)
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@app.command("benchmark")
def benchmark(
    output_json: Annotated[
        Path,
        typer.Option(help="Path to the generated benchmark JSON artifact."),
    ] = DEFAULT_BENCHMARK_JSON_PATH,
    output_markdown: Annotated[
        Path,
        typer.Option(help="Path to the generated benchmark markdown artifact."),
    ] = DEFAULT_BENCHMARK_MARKDOWN_PATH,
    output_thesis_metrics: Annotated[
        Path,
        typer.Option(help="Path to the compact thesis-facing metrics markdown artifact."),
    ] = DEFAULT_THESIS_METRICS_PATH,
    output_defense_metrics: Annotated[
        Path,
        typer.Option(help="Path to the concise defense-facing metrics markdown artifact."),
    ] = DEFAULT_DEFENSE_METRICS_PATH,
    baseline_dataset: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to the processed baseline JSONL dataset.",
        ),
    ] = DEFAULT_DATASET_PATH,
    demo_dataset: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to the synthetic demo JSONL dataset used for pipeline timing.",
        ),
    ] = DEFAULT_DEMO_DATASET,
    score_iterations: Annotated[
        int,
        typer.Option(min=1, help="Number of in-process API /score latency iterations."),
    ] = DEFAULT_SCORE_ITERATIONS,
    metrics_iterations: Annotated[
        int,
        typer.Option(min=1, help="Number of in-process API metrics latency iterations."),
    ] = DEFAULT_METRICS_ITERATIONS,
    prediction_repetitions: Annotated[
        int,
        typer.Option(min=1, help="Number of repeated baseline prediction timing runs."),
    ] = DEFAULT_PREDICTION_REPETITIONS,
    storage_records: Annotated[
        int,
        typer.Option(min=1, help="Number of demo records to persist in storage benchmark."),
    ] = DEFAULT_STORAGE_RECORDS,
    crawl_iterations: Annotated[
        int,
        typer.Option(min=1, help="Number of controlled crawl benchmark iterations."),
    ] = DEFAULT_CRAWL_ITERATIONS,
) -> None:
    """Generate thesis-ready benchmark artifacts for the current project state."""

    payload = generate_benchmark_reports(
        output_json_path=output_json,
        output_markdown_path=output_markdown,
        output_thesis_metrics_path=output_thesis_metrics,
        output_defense_metrics_path=output_defense_metrics,
        baseline_dataset_path=baseline_dataset,
        demo_dataset_path=demo_dataset,
        score_iterations=score_iterations,
        metrics_iterations=metrics_iterations,
        prediction_repetitions=prediction_repetitions,
        storage_records=storage_records,
        crawl_iterations=crawl_iterations,
    )
    _emit_json(payload)


@app.command("validation-summary")
def validation_summary(
    dataset: Annotated[
        list[Path] | None,
        typer.Option(
            "--dataset",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Validation dataset JSONL file. Can be passed multiple times.",
        ),
    ] = None,
    output_markdown: Annotated[
        Path,
        typer.Option(help="Path to the generated validation summary markdown artifact."),
    ] = DEFAULT_VALIDATION_SUMMARY_MARKDOWN_PATH,
    output_json: Annotated[
        Path,
        typer.Option(help="Path to the generated validation summary JSON artifact."),
    ] = DEFAULT_VALIDATION_SUMMARY_JSON_PATH,
) -> None:
    """Generate a reproducible summary over controlled validation datasets."""

    payload = generate_validation_summary(
        dataset_paths=dataset or DEFAULT_VALIDATION_DATASETS,
        output_markdown_path=output_markdown,
        output_json_path=output_json,
    )
    _emit_json(payload)


@app.command("validation-pack")
def validation_pack(
    output_markdown: Annotated[
        Path,
        typer.Option(help="Path to the generated unified validation pack markdown artifact."),
    ] = DEFAULT_VALIDATION_PACK_MARKDOWN_PATH,
    output_json: Annotated[
        Path,
        typer.Option(help="Path to the generated unified validation pack JSON artifact."),
    ] = DEFAULT_VALIDATION_PACK_JSON_PATH,
) -> None:
    """Generate one unified validation pack over datasets, crawl fixtures, and benchmarks."""

    payload = generate_validation_pack(
        output_markdown_path=output_markdown,
        output_json_path=output_json,
    )
    _emit_json(payload)


@app.command("validation-workflow")
def validation_workflow(
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory where the validation workflow bundle will be written."),
    ] = Path("report/validation_workflow"),
) -> None:
    """Run the full local validation workflow and write one bundle of artifacts."""

    output_dir.mkdir(parents=True, exist_ok=True)
    validation_summary_payload = generate_validation_summary(
        output_markdown_path=output_dir / "validation_dataset_summary.md",
        output_json_path=output_dir / "validation_dataset_summary.json",
    )
    benchmark_payload = generate_benchmark_reports(
        output_json_path=output_dir / "benchmark_report.json",
        output_markdown_path=output_dir / "benchmark_report.md",
        output_thesis_metrics_path=output_dir / "thesis_metrics.md",
        output_defense_metrics_path=output_dir / "defense_metrics.md",
    )
    validation_pack_payload = generate_validation_pack(
        output_markdown_path=output_dir / "validation_pack.md",
        output_json_path=output_dir / "validation_pack.json",
        benchmark_json_path=output_dir / "benchmark_report.json",
    )

    _emit_json(
        {
            "output_dir": str(output_dir),
            "artifacts": {
                "validation_summary": validation_summary_payload,
                "benchmark": benchmark_payload,
                "validation_pack": validation_pack_payload,
            },
        }
    )


@app.command("generate-large-datasets")
def generate_large_datasets_command(
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory where generated datasets will be written."),
    ] = DEFAULT_GENERATED_DATASETS_DIR,
    validation_per_label: Annotated[
        int,
        typer.Option(min=1, help="Number of generated validation records per label."),
    ] = DEFAULT_VALIDATION_PER_LABEL,
    classifier_per_label: Annotated[
        int,
        typer.Option(min=1, help="Number of generated classifier records per label."),
    ] = DEFAULT_CLASSIFIER_PER_LABEL,
    edge_case_records: Annotated[
        int,
        typer.Option(min=8, help="Total number of generated edge-case records."),
    ] = DEFAULT_EDGE_CASE_RECORDS,
) -> None:
    """Generate large reproducible datasets for validation and classifier evaluation."""

    payload = generate_large_datasets(
        output_dir=output_dir,
        validation_per_label=validation_per_label,
        classifier_per_label=classifier_per_label,
        edge_case_records=edge_case_records,
    )
    _emit_json(payload)


@app.command("generate-large-crawl-fixture")
def generate_large_crawl_fixture_command(
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory where the large crawl fixture site will be written."),
    ] = DEFAULT_CRAWL_FIXTURE_OUTPUT_DIR,
    page_count: Annotated[
        int,
        typer.Option(min=3, help="Number of generated HTML content pages."),
    ] = DEFAULT_CRAWL_FIXTURE_PAGE_COUNT,
) -> None:
    """Generate a large local site fixture for recursive crawl validation."""

    payload = generate_large_crawl_fixture(
        output_dir=output_dir,
        page_count=page_count,
    )
    _emit_json(payload)


@app.command("open-web-validate")
def open_web_validate(
    manifest: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to the JSON file with approved public URLs for live validation.",
        ),
    ] = DEFAULT_OPEN_WEB_VALIDATION_MANIFEST_PATH,
    output_markdown: Annotated[
        Path,
        typer.Option(help="Path to the generated markdown report for live open-web validation."),
    ] = DEFAULT_OPEN_WEB_VALIDATION_MARKDOWN_PATH,
    output_json: Annotated[
        Path,
        typer.Option(help="Path to the generated JSON report for live open-web validation."),
    ] = DEFAULT_OPEN_WEB_VALIDATION_JSON_PATH,
    timeout: Annotated[
        float,
        typer.Option(min=1.0, help="HTTP timeout for each page request in seconds."),
    ] = 10.0,
) -> None:
    """Run live validation against a curated list of approved public URLs."""

    payload = generate_open_web_validation_report(
        manifest_path=manifest,
        output_markdown_path=output_markdown,
        output_json_path=output_json,
        timeout=timeout,
    )
    _emit_json(payload)


@app.command("open-web-validate-large")
def open_web_validate_large(
    manifest: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            help=(
                "Path to the JSON file with the extended approved public URL list "
                "for live validation."
            ),
        ),
    ] = DEFAULT_LARGE_OPEN_WEB_VALIDATION_MANIFEST_PATH,
    output_markdown: Annotated[
        Path,
        typer.Option(
            help="Path to the generated markdown report for the extended live open-web validation."
        ),
    ] = DEFAULT_LARGE_OPEN_WEB_VALIDATION_MARKDOWN_PATH,
    output_json: Annotated[
        Path,
        typer.Option(
            help="Path to the generated JSON report for the extended live open-web validation."
        ),
    ] = DEFAULT_LARGE_OPEN_WEB_VALIDATION_JSON_PATH,
    timeout: Annotated[
        float,
        typer.Option(min=1.0, help="HTTP timeout for each page request in seconds."),
    ] = 10.0,
) -> None:
    """Run live validation against an extended curated list of approved public URLs."""

    payload = generate_open_web_validation_report(
        manifest_path=manifest,
        output_markdown_path=output_markdown,
        output_json_path=output_json,
        timeout=timeout,
    )
    _emit_json(payload)


@app.command()
def extract(
    text: TextOption = None,
    file: FileOption = None,
) -> None:
    """Extract cryptocurrency addresses from raw input."""

    content = _resolve_input(text=text, file=file)
    matches = extract_addresses(content)
    _emit_json([_model_to_dict(match) for match in matches])


@app.command()
def label(
    text: TextOption = None,
    file: FileOption = None,
    source_url: SourceUrlOption = DEFAULT_SOURCE_URL,
    source_type: SourceTypeOption = None,
) -> None:
    """Build mentions and assign weak labels."""

    content = _resolve_input(text=text, file=file)
    mentions = build_address_mentions(
        content=content,
        source_url=source_url,
        source_type=source_type,
    )
    labels = label_address_mentions(mentions)
    _emit_json([_model_to_dict(label_result) for label_result in labels])


@app.command()
def score(
    text: TextOption = None,
    file: FileOption = None,
    source_url: SourceUrlOption = DEFAULT_SOURCE_URL,
    source_type: SourceTypeOption = None,
) -> None:
    """Run the full MVP pipeline and return structured scoring output."""

    started_at = perf_counter()
    content = _resolve_input(text=text, file=file)
    mentions = build_address_mentions(
        content=content,
        source_url=source_url,
        source_type=source_type,
    )
    label_results = label_address_mentions(mentions)

    payload = {
        "source_url": source_url,
        "source_type": source_type or _infer_output_source_type(mentions),
        "total_mentions": len(mentions),
        "pipeline_latency_ms": None,
        "results": [
            _merge_mention_and_label(mention=mention, label_result=label_result)
            for mention, label_result in zip(mentions, label_results, strict=False)
        ],
    }
    _persist_if_configured(
        source_url=source_url,
        raw_text=content,
        source_type=payload["source_type"] or "text",
        mentions=mentions,
        labels=label_results,
    )
    payload["pipeline_latency_ms"] = round((perf_counter() - started_at) * 1000, 3)
    _emit_json(payload)


@app.command()
def fixture_score(
    dataset: DatasetOption = DEFAULT_DEMO_DATASET,
) -> None:
    """Run the MVP pipeline on a synthetic JSONL fixture dataset."""

    _emit_json(_evaluate_demo_dataset(dataset))


@app.command()
def demo(
    dataset: DatasetOption = DEFAULT_DEMO_DATASET,
) -> None:
    """Compatibility alias for fixture-score."""

    _emit_json(_evaluate_demo_dataset(dataset))


def _run_pipeline_check(
    *,
    dataset: Path,
    urls_file: Path,
    max_urls: int,
    allow_domain: list[str] | None,
    report_output: Path,
    fixture_key: str,
) -> None:
    crawl_payload = _execute_crawl(
        urls_file=urls_file,
        max_urls=max_urls,
        allow_domains=allow_domain or [],
    )
    report_summary = generate_report(
        output_path=report_output,
        demo_dataset_path=dataset,
    )
    _emit_json(
        {
            fixture_key: _evaluate_demo_dataset(dataset),
            "crawl_summary": {
                "requested_urls": crawl_payload["requested_urls"],
                "accepted_urls": crawl_payload["accepted_urls"],
                "rejected_urls": crawl_payload["rejected_urls"],
                "fetched_pages": crawl_payload["fetched_pages"],
                "failed_urls": crawl_payload["failed_urls"],
                "pages_with_mentions": crawl_payload["pages_with_mentions"],
                "pages_without_mentions": crawl_payload["pages_without_mentions"],
                "total_mentions": crawl_payload["total_mentions"],
                "success_rate": crawl_payload["success_rate"],
                "failure_rate": crawl_payload["failure_rate"],
                "rejection_rate": crawl_payload["rejection_rate"],
                "mention_yield": crawl_payload["mention_yield"],
            },
            "report": report_summary,
        }
    )


@app.command()
def pipeline_check(
    dataset: DatasetOption = DEFAULT_DEMO_DATASET,
    urls_file: UrlsFileOption = Path("datasets/demo/crawl_urls.txt"),
    max_urls: MaxUrlsOption = DEFAULT_MAX_CRAWL_URLS,
    allow_domain: AllowDomainsOption = None,
    report_output: Annotated[
        Path,
        typer.Option(help="Path to the generated markdown report."),
    ] = DEFAULT_OUTPUT_PATH,
) -> None:
    """Run the main fixture-based validation scenarios in one command."""

    _run_pipeline_check(
        dataset=dataset,
        urls_file=urls_file,
        max_urls=max_urls,
        allow_domain=allow_domain,
        report_output=report_output,
        fixture_key="fixture_score",
    )


@app.command("demo-pipeline")
def demo_pipeline(
    dataset: DatasetOption = DEFAULT_DEMO_DATASET,
    urls_file: UrlsFileOption = Path("datasets/demo/crawl_urls.txt"),
    max_urls: MaxUrlsOption = DEFAULT_MAX_CRAWL_URLS,
    allow_domain: AllowDomainsOption = None,
    report_output: Annotated[
        Path,
        typer.Option(help="Path to the generated markdown report."),
    ] = DEFAULT_OUTPUT_PATH,
) -> None:
    """Compatibility alias for pipeline-check."""

    _run_pipeline_check(
        dataset=dataset,
        urls_file=urls_file,
        max_urls=max_urls,
        allow_domain=allow_domain,
        report_output=report_output,
        fixture_key="demo",
    )


@app.command()
def crawl(
    urls_file: UrlsFileOption,
    max_urls: MaxUrlsOption = DEFAULT_MAX_CRAWL_URLS,
    allow_domain: AllowDomainsOption = None,
) -> None:
    """Fetch a list of open URLs and score the fetched pages."""

    payload = _execute_crawl(
        urls_file=urls_file,
        max_urls=max_urls,
        allow_domains=allow_domain or [],
    )
    _emit_json(
        {
            "requested_urls": payload["requested_urls"],
            "accepted_urls": payload["accepted_urls"],
            "rejected_urls": payload["rejected_urls"],
            "fetched_pages": payload["fetched_pages"],
            "failed_urls": payload["failed_urls"],
            "success_rate": payload["success_rate"],
            "failure_rate": payload["failure_rate"],
            "rejection_rate": payload["rejection_rate"],
            "mention_yield": payload["mention_yield"],
            "results": payload["results"],
            "rejections": payload["rejections"],
            "failures": payload["failures"],
        }
    )


@app.command("crawl-site")
def crawl_site_command(
    seed_url: SeedUrlOption,
    max_pages: MaxUrlsOption = DEFAULT_MAX_CRAWL_URLS,
    max_depth: MaxDepthOption = 1,
    allow_domain: AllowDomainsOption = None,
    refetch_existing: RefetchExistingOption = False,
) -> None:
    """Recursively crawl one or more open sites within an allowed domain scope."""

    if not seed_url:
        raise typer.BadParameter("Provide at least one --seed-url value.")

    payload = _execute_site_crawl(
        seed_urls=seed_url,
        max_pages=max_pages,
        max_depth=max_depth,
        allow_domains=allow_domain or [],
        refetch_existing=refetch_existing,
    )
    _persist_site_crawl_run_if_configured(payload)
    _emit_json(
        {
            "seed_urls": payload["seed_urls"],
            "allow_domains": payload["allow_domains"],
            "max_pages": payload["max_pages"],
            "max_depth": payload["max_depth"],
            "discovered_urls": payload["discovered_urls"],
            "duplicate_urls_skipped": payload["duplicate_urls_skipped"],
            "skipped_existing_urls": payload["skipped_existing_urls"],
            "requested_urls": payload["requested_urls"],
            "accepted_urls": payload["accepted_urls"],
            "rejected_urls": payload["rejected_urls"],
            "fetched_pages": payload["fetched_pages"],
            "failed_urls": payload["failed_urls"],
            "success_rate": payload["success_rate"],
            "failure_rate": payload["failure_rate"],
            "rejection_rate": payload["rejection_rate"],
            "mention_yield": payload["mention_yield"],
            "results": payload["results"],
            "rejections": payload["rejections"],
            "failures": payload["failures"],
        }
    )


@app.command("crawl-summary")
def crawl_summary(
    urls_file: UrlsFileOption,
    max_urls: MaxUrlsOption = DEFAULT_MAX_CRAWL_URLS,
    allow_domain: AllowDomainsOption = None,
) -> None:
    """Fetch a list of open URLs and return an aggregated crawl summary."""

    payload = _execute_crawl(
        urls_file=urls_file,
        max_urls=max_urls,
        allow_domains=allow_domain or [],
    )
    _emit_crawl_summary(payload)


@app.command()
def ingest(
    urls_file: UrlsFileOption,
    max_urls: MaxUrlsOption = DEFAULT_MAX_CRAWL_URLS,
    allow_domain: AllowDomainsOption = None,
) -> None:
    """Ingest explicit open URLs and return aggregate OSINT labeling metrics."""

    payload = _execute_crawl(
        urls_file=urls_file,
        max_urls=max_urls,
        allow_domains=allow_domain or [],
    )
    _emit_crawl_summary(payload)


@app.command("discover-seeds")
def discover_seeds(
    registry_file: RegistryFileOption,
    max_urls_per_source: MaxDiscoveredUrlsOption = DEFAULT_MAX_CRAWL_URLS,
) -> None:
    """Discover candidate seed URLs from an approved source registry."""

    sources = load_source_registry(registry_file)
    seeds, failures = discover_seed_urls(
        sources,
        max_urls_per_source=max_urls_per_source,
    )
    _emit_json(
        {
            "registry_file": str(registry_file),
            "total_sources": len(sources),
            "enabled_sources": sum(1 for source in sources if source.enabled),
            "discovered_seed_urls": len(seeds),
            "results": [seed.model_dump(mode="json") for seed in seeds],
            "failures": [failure.model_dump(mode="json") for failure in failures],
        }
    )


@app.command("registry-validate")
def registry_validate(
    registry_file: RegistryFileOption,
) -> None:
    """Validate an approved source registry without performing network access."""

    try:
        sources = load_source_registry(registry_file)
    except ValueError as exc:
        _emit_json(
            {
                "registry_file": str(registry_file),
                "valid": False,
                "errors": [
                    {
                        "level": "error",
                        "source_name": None,
                        "field": "registry_file",
                        "message": str(exc),
                    }
                ],
                "warnings": [],
            }
        )
        raise typer.Exit(code=1) from exc

    validation = validate_source_registry(sources)
    _emit_json(
        {
            "registry_file": str(registry_file),
            **validation.model_dump(mode="json"),
        }
    )
    if not validation.valid:
        raise typer.Exit(code=1)


@app.command("discover-ingest")
def discover_ingest(
    registry_file: RegistryFileOption,
    max_urls_per_source: MaxDiscoveredUrlsOption = DEFAULT_MAX_CRAWL_URLS,
    allow_domain: AllowDomainsOption = None,
    refetch_existing: RefetchExistingOption = False,
) -> None:
    """Discover seed URLs from an approved registry and ingest them in one run."""

    sources = load_source_registry(registry_file)
    seeds, discovery_failures = discover_seed_urls(
        sources,
        max_urls_per_source=max_urls_per_source,
    )
    candidate_urls = [seed.discovered_url for seed in seeds]
    new_urls, skipped_urls, dedup_payload = _split_new_registry_urls(
        candidate_urls,
        refetch_existing=refetch_existing,
    )
    ingest_payload = _execute_crawl_urls(
        new_urls,
        allow_domains=allow_domain or [],
    )
    _persist_discovery_run_if_configured(
        registry_file=str(registry_file),
        total_sources=len(sources),
        enabled_sources=sum(1 for source in sources if source.enabled),
        discovered_seed_urls=len(seeds),
        unique_candidate_urls=len(set(candidate_urls)),
        new_seed_urls=int(dedup_payload["new_seed_urls"]),
        skipped_existing_urls=int(dedup_payload["skipped_existing_urls"]),
        requested_urls=int(ingest_payload["requested_urls"]),
        accepted_urls=int(ingest_payload["accepted_urls"]),
        rejected_urls=int(ingest_payload["rejected_urls"]),
        fetched_pages=int(ingest_payload["fetched_pages"]),
        failed_urls=int(ingest_payload["failed_urls"]),
        total_mentions=int(ingest_payload["total_mentions"]),
        refetch_existing=refetch_existing,
    )
    _emit_json(
        {
            "registry_file": str(registry_file),
            "total_sources": len(sources),
            "enabled_sources": sum(1 for source in sources if source.enabled),
            "discovered_seed_urls": len(seeds),
            "unique_candidate_urls": len(set(candidate_urls)),
            "discovery_results": [seed.model_dump(mode="json") for seed in seeds],
            "discovery_failures": [
                failure.model_dump(mode="json") for failure in discovery_failures
            ],
            "dedup": dedup_payload | {"skipped_urls": skipped_urls},
            "ingest": _build_crawl_results_payload(ingest_payload),
        }
    )


def _emit_crawl_summary(payload: dict[str, object]) -> None:
    _emit_json(_build_crawl_summary_payload(payload))


def _resolve_input(text: str | None, file: Path | None) -> str:
    if (text is None) == (file is None):
        raise typer.BadParameter("Provide exactly one of --text or --file.")
    if text is not None:
        return text
    assert file is not None
    return file.read_text(encoding="utf-8")


def _load_urls_file(urls_file: Path, *, max_urls: int = DEFAULT_MAX_CRAWL_URLS) -> list[str]:
    urls = [
        line.strip()
        for line in urls_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(urls) > max_urls:
        msg = f"URL list contains {len(urls)} entries, which exceeds the limit of {max_urls}."
        raise typer.BadParameter(msg)
    return urls


def _filter_crawl_urls(
    urls: list[str],
    *,
    allow_domains: list[str],
) -> tuple[list[str], list[dict[str, str]]]:
    normalized_allow_domains = [
        domain.strip().lower()
        for domain in allow_domains
        if domain.strip()
    ]
    accepted: list[str] = []
    rejected: list[dict[str, str]] = []

    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            rejected.append(
                {
                    "url": url,
                    "reason": f"Unsupported URL scheme: {parsed.scheme or 'missing'}",
                }
            )
            continue

        hostname = parsed.hostname.lower() if parsed.hostname else None
        if hostname is None:
            rejected.append({"url": url, "reason": "URL does not contain a valid hostname"})
            continue

        if normalized_allow_domains and not _hostname_allowed(
            hostname,
            normalized_allow_domains,
        ):
            rejected.append(
                {
                    "url": url,
                    "reason": f"Domain `{hostname}` is not in the crawl allowlist",
                }
            )
            continue

        accepted.append(url)

    return accepted, rejected


def _hostname_allowed(hostname: str, allow_domains: list[str]) -> bool:
    return any(
        hostname == allowed_domain or hostname.endswith(f".{allowed_domain}")
        for allowed_domain in allow_domains
    )


def _execute_crawl(
    *,
    urls_file: Path,
    max_urls: int,
    allow_domains: list[str],
) -> dict[str, object]:
    urls = _load_urls_file(urls_file, max_urls=max_urls)
    return _execute_crawl_urls(urls, allow_domains=allow_domains)


def _execute_site_crawl(
    *,
    seed_urls: list[str],
    max_pages: int,
    max_depth: int,
    allow_domains: list[str],
    refetch_existing: bool,
) -> dict[str, object]:
    should_skip_url, cleanup_skipper = _build_existing_page_skipper(
        refetch_existing=refetch_existing
    )
    try:
        site_result = crawl_site(
            seed_urls,
            max_pages=max_pages,
            max_depth=max_depth,
            allow_domains=allow_domains,
            should_skip_url=should_skip_url,
        )
    finally:
        if cleanup_skipper is not None:
            cleanup_skipper()
    payload = _process_crawl_results(
        requested_urls=(
            len(site_result.pages)
            + len(site_result.failures)
            + len(site_result.rejections)
            + site_result.skipped_existing_urls
        ),
        accepted_urls=len(site_result.pages) + len(site_result.failures),
        rejected_urls=[
            {
                "url": rejection.url,
                "reason": rejection.reason,
                "depth": rejection.depth,
                "discovered_from": rejection.discovered_from,
            }
            for rejection in site_result.rejections
        ],
        pages=site_result.pages,
        failures=site_result.failures,
    )
    payload.update(
        {
            "seed_urls": site_result.seed_urls,
            "allow_domains": site_result.allow_domains,
            "max_pages": site_result.max_pages,
            "max_depth": site_result.max_depth,
            "discovered_urls": site_result.discovered_urls,
            "duplicate_urls_skipped": site_result.duplicate_urls_skipped,
            "skipped_existing_urls": site_result.skipped_existing_urls,
            "refetch_existing": refetch_existing,
        }
    )
    return payload


def _execute_crawl_urls(
    urls: list[str],
    *,
    allow_domains: list[str],
) -> dict[str, object]:
    allowed_urls, rejected_urls = _filter_crawl_urls(urls, allow_domains=allow_domains)
    pages, failures = fetch_open_pages(allowed_urls)
    return _process_crawl_results(
        requested_urls=len(urls),
        accepted_urls=len(allowed_urls),
        rejected_urls=rejected_urls,
        pages=pages,
        failures=failures,
    )


def _process_crawl_results(
    *,
    requested_urls: int,
    accepted_urls: int,
    rejected_urls: list[dict[str, object]],
    pages: list[object],
    failures: list[FetchFailure],
) -> dict[str, object]:
    crawled_results: list[dict[str, object]] = []
    page_summaries: list[dict[str, object]] = []
    labels_distribution: Counter[str] = Counter()
    networks_distribution: Counter[str] = Counter()
    source_type_distribution: Counter[str] = Counter()
    domains_distribution: Counter[str] = Counter()
    domains_with_mentions_distribution: Counter[str] = Counter()
    rejection_reasons_distribution: Counter[str] = Counter()
    failure_reasons_distribution: Counter[str] = Counter()
    pages_with_mentions = 0
    total_mentions = 0
    try:
        storage_service = _create_storage_service_from_env()
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    try:
        for rejection in rejected_urls:
            rejection_reasons_distribution[str(rejection["reason"])] += 1
            if storage_service is not None:
                storage_service.record_policy_rejection(
                    url=str(rejection["url"]),
                    reason=str(rejection["reason"]),
                )

        for page in pages:
            assert isinstance(page, FetchedPage)
            source_type_distribution[page.source_type] += 1
            page_domain = urlparse(page.url).hostname
            if page_domain:
                domains_distribution[page_domain.lower()] += 1
            page_labels_distribution: Counter[str] = Counter()
            page_networks_distribution: Counter[str] = Counter()
            mentions = build_address_mentions(
                content=page.content,
                source_url=page.url,
                source_type=page.source_type,
            )
            label_results = label_address_mentions(mentions)
            if mentions:
                pages_with_mentions += 1
                if page_domain:
                    domains_with_mentions_distribution[page_domain.lower()] += 1
            total_mentions += len(mentions)
            for mention, label_result in zip(mentions, label_results, strict=False):
                labels_distribution[label_result.label] += 1
                networks_distribution[mention.network] += 1
                page_labels_distribution[label_result.label] += 1
                page_networks_distribution[mention.network] += 1

            crawled_results.append(
                {
                    "url": page.url,
                    "status_code": page.status_code,
                    "source_type": page.source_type,
                    "total_mentions": len(mentions),
                    "results": [
                        _merge_mention_and_label(mention=mention, label_result=label_result)
                        for mention, label_result in zip(mentions, label_results, strict=False)
                    ],
                }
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
            if storage_service is not None:
                storage_service.record_fetch_result(page)
                storage_service.persist_score(
                    source_url=page.url,
                    raw_text=page.content,
                    source_type=page.source_type,
                    fetched_at=page.fetched_at,
                    mentions=mentions,
                    labels=label_results,
                )

        if storage_service is not None:
            for failure in failures:
                storage_service.record_fetch_result(failure)
        for failure in failures:
            failure_reasons_distribution[failure.error] += 1
    finally:
        if storage_service is not None:
            storage_service.close()

    return {
        "requested_urls": requested_urls,
        "accepted_urls": accepted_urls,
        "rejected_urls": len(rejected_urls),
        "fetched_pages": len(pages),
        "failed_urls": len(failures),
        "pages_with_mentions": pages_with_mentions,
        "pages_without_mentions": len(pages) - pages_with_mentions,
        "total_mentions": total_mentions,
        "success_rate": _safe_ratio(len(pages), requested_urls),
        "failure_rate": _safe_ratio(len(failures), requested_urls),
        "rejection_rate": _safe_ratio(len(rejected_urls), requested_urls),
        "mention_yield": _safe_ratio(pages_with_mentions, len(pages)),
        "labels_distribution": dict(sorted(labels_distribution.items())),
        "networks_distribution": dict(sorted(networks_distribution.items())),
        "source_type_distribution": dict(sorted(source_type_distribution.items())),
        "domains_distribution": _sorted_counter(domains_distribution),
        "domains_with_mentions_distribution": _sorted_counter(
            domains_with_mentions_distribution
        ),
        "rejection_reasons_distribution": _sorted_counter(rejection_reasons_distribution),
        "failure_reasons_distribution": _sorted_counter(failure_reasons_distribution),
        "page_summaries": page_summaries,
        "failure_summaries": [
            {
                "issue_type": "failure",
                "url": failure.url,
                "status_code": failure.status_code,
                "reason": failure.error,
            }
            for failure in failures
        ],
        "rejection_summaries": [
            {
                "issue_type": "rejection",
                "url": str(rejection["url"]),
                "reason": str(rejection["reason"]),
                "depth": _trace_optional_int(rejection.get("depth")),
                "discovered_from": _trace_optional_str(rejection.get("discovered_from")),
            }
            for rejection in rejected_urls
        ],
        "results": crawled_results,
        "rejections": rejected_urls,
        "failures": [failure.model_dump(mode="json") for failure in failures],
    }


def _split_new_registry_urls(
    urls: list[str],
    *,
    refetch_existing: bool,
) -> tuple[list[str], list[str], dict[str, object]]:
    unique_urls = list(dict.fromkeys(urls))
    if refetch_existing:
        return unique_urls, [], {
            "storage_backed": bool(os.getenv("DATABASE_URL")),
            "dedup_applied": False,
            "refetch_existing": True,
            "candidate_urls": len(unique_urls),
            "new_seed_urls": len(unique_urls),
            "skipped_existing_urls": 0,
        }

    storage_service = _create_storage_service_from_env()
    if storage_service is None:
        return unique_urls, [], {
            "storage_backed": False,
            "dedup_applied": False,
            "refetch_existing": False,
            "candidate_urls": len(unique_urls),
            "new_seed_urls": len(unique_urls),
            "skipped_existing_urls": 0,
        }

    try:
        new_urls, skipped_urls = storage_service.split_new_page_urls(unique_urls)
    finally:
        storage_service.close()

    return new_urls, skipped_urls, {
        "storage_backed": True,
        "dedup_applied": True,
        "refetch_existing": False,
        "candidate_urls": len(unique_urls),
        "new_seed_urls": len(new_urls),
        "skipped_existing_urls": len(skipped_urls),
    }


def _build_crawl_results_payload(payload: dict[str, object]) -> dict[str, object]:
    return {
        "requested_urls": payload["requested_urls"],
        "accepted_urls": payload["accepted_urls"],
        "rejected_urls": payload["rejected_urls"],
        "fetched_pages": payload["fetched_pages"],
        "failed_urls": payload["failed_urls"],
        "success_rate": payload["success_rate"],
        "failure_rate": payload["failure_rate"],
        "rejection_rate": payload["rejection_rate"],
        "mention_yield": payload["mention_yield"],
        "results": payload["results"],
        "rejections": payload["rejections"],
        "failures": payload["failures"],
    }


def _build_crawl_run_markdown(
    run: object,
    *,
    pages: list[object] | None = None,
    issues: list[object] | None = None,
    examples: list[object] | None = None,
) -> str:
    lines = [
        f"# Запуск обхода сайта {run.id}",
        "",
        f"Сформировано по сохраненному запуску: {run.created_at.isoformat()}",
        "",
        "## Область обхода",
        "",
        f"- Стартовые ссылки: {', '.join(run.seed_urls)}",
        f"- Разрешенные домены: {', '.join(run.allow_domains)}",
        f"- Максимальная глубина: {run.max_depth}",
        f"- Максимум страниц: {run.max_pages}",
        "",
        "## Сводка",
        "",
        f"- Обнаруженных ссылок: {run.discovered_urls}",
        f"- Пропущенных дублей: {run.duplicate_urls_skipped}",
        f"- Пропущенных уже сохраненных ссылок: {run.skipped_existing_urls}",
        f"- Запрошенных ссылок: {run.requested_urls}",
        f"- Принятых ссылок: {run.accepted_urls}",
        f"- Отклоненных ссылок: {run.rejected_urls}",
        f"- Загруженных страниц: {run.fetched_pages}",
        f"- Ошибок загрузки: {run.failed_urls}",
        f"- Страниц с упоминаниями: {run.pages_with_mentions}",
        f"- Найденных упоминаний: {run.total_mentions}",
        f"- Распределение меток: {json.dumps(run.labels_distribution, ensure_ascii=False)}",
        f"- Распределение сетей: {json.dumps(run.networks_distribution, ensure_ascii=False)}",
        "",
        "## Страницы",
        "",
    ]
    if pages:
        lines.extend(
            [
                "| URL | Упоминания | Метки | Сети |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for page in pages:
            lines.append(
                "| "
                f"{page.url} | "
                f"{page.total_mentions} | "
                f"{json.dumps(page.labels_distribution, ensure_ascii=False)} | "
                f"{json.dumps(page.networks_distribution, ensure_ascii=False)} |"
            )
    else:
        lines.append("- Постраничная трасса для этого запуска отсутствует.")

    failures = [issue for issue in issues or [] if issue.issue_type == "failure"]
    lines.extend(["", "## Ошибки загрузки", ""])
    if failures:
        lines.extend(
            [
                "| URL | Статус | Причина |",
                "| --- | ---: | --- |",
            ]
        )
        for issue in failures:
            lines.append(
                f"| {issue.url} | {issue.status_code or ''} | {issue.reason or ''} |"
            )
    else:
        lines.append("- Сохраненные ошибки загрузки для этого запуска отсутствуют.")

    rejections = [issue for issue in issues or [] if issue.issue_type == "rejection"]
    lines.extend(["", "## Отклоненные ссылки", ""])
    if rejections:
        lines.extend(
            [
                "| URL | Причина | Глубина | Обнаружено со страницы |",
                "| --- | --- | ---: | --- |",
            ]
        )
        for issue in rejections:
            lines.append(
                "| "
                f"{issue.url} | "
                f"{issue.reason or ''} | "
                f"{issue.depth or ''} | "
                f"{issue.discovered_from or ''} |"
            )
    else:
        lines.append("- Сохраненные отклоненные ссылки для этого запуска отсутствуют.")

    lines.extend(["", "## Примеры подтверждающих фрагментов", ""])
    if examples:
        for example in examples:
            lines.append(
                "- "
                f"`{example.label}` ({example.confidence:.3f}) из `{example.source_url}` "
                f"для `{example.address}`. Фрагмент: {example.evidence_text}"
            )
    else:
        lines.append("- Сохраненные подтверждающие фрагменты для этого запуска отсутствуют.")

    lines.extend(
        [
            "",
            "## Примечания",
            "",
            "- Файл содержит сводку одного сохраненного рекурсивного обхода в пределах домена.",
        (
            "- Метки остаются вероятностным OSINT-свидетельством, "
            "а не юридическим доказательством."
        ),
            "",
        ]
    )
    return "\n".join(lines)


def _build_crawl_run_artifact_payload(
    run: object,
    *,
    pages: list[object],
    issues: list[object],
    examples: list[object],
) -> dict[str, object]:
    failures = [issue for issue in issues if issue.issue_type == "failure"]
    rejections = [issue for issue in issues if issue.issue_type == "rejection"]
    return {
        "run": {
            "id": run.id,
            "seed_urls": list(run.seed_urls),
            "allow_domains": list(run.allow_domains),
            "max_depth": run.max_depth,
            "max_pages": run.max_pages,
            "discovered_urls": run.discovered_urls,
            "duplicate_urls_skipped": run.duplicate_urls_skipped,
            "skipped_existing_urls": run.skipped_existing_urls,
            "requested_urls": run.requested_urls,
            "accepted_urls": run.accepted_urls,
            "rejected_urls": run.rejected_urls,
            "fetched_pages": run.fetched_pages,
            "failed_urls": run.failed_urls,
            "pages_with_mentions": run.pages_with_mentions,
            "total_mentions": run.total_mentions,
            "labels_distribution": dict(run.labels_distribution),
            "networks_distribution": dict(run.networks_distribution),
            "created_at": run.created_at.isoformat(),
        },
        "trace": {
            "pages": [
                {
                    "id": page.id,
                    "url": page.url,
                    "status_code": page.status_code,
                    "source_type": page.source_type,
                    "total_mentions": page.total_mentions,
                    "labels_distribution": dict(page.labels_distribution),
                    "networks_distribution": dict(page.networks_distribution),
                    "created_at": page.created_at.isoformat(),
                }
                for page in pages
            ],
            "failures": [
                {
                    "id": issue.id,
                    "url": issue.url,
                    "status_code": issue.status_code,
                    "reason": issue.reason,
                    "created_at": issue.created_at.isoformat(),
                }
                for issue in failures
            ],
            "rejections": [
                {
                    "id": issue.id,
                    "url": issue.url,
                    "reason": issue.reason,
                    "depth": issue.depth,
                    "discovered_from": issue.discovered_from,
                    "created_at": issue.created_at.isoformat(),
                }
                for issue in rejections
            ],
        },
        "evidence_examples": [
            {
                "label": example.label,
                "confidence": example.confidence,
                "source_url": example.source_url,
                "address": example.address,
                "evidence_text": example.evidence_text,
            }
            for example in examples
        ],
    }


def _build_crawl_summary_payload(payload: dict[str, object]) -> dict[str, object]:
    return {
        "requested_urls": payload["requested_urls"],
        "accepted_urls": payload["accepted_urls"],
        "rejected_urls": payload["rejected_urls"],
        "fetched_pages": payload["fetched_pages"],
        "failed_urls": payload["failed_urls"],
        "pages_with_mentions": payload["pages_with_mentions"],
        "pages_without_mentions": payload["pages_without_mentions"],
        "total_mentions": payload["total_mentions"],
        "success_rate": payload["success_rate"],
        "failure_rate": payload["failure_rate"],
        "rejection_rate": payload["rejection_rate"],
        "mention_yield": payload["mention_yield"],
        "labels_distribution": payload["labels_distribution"],
        "networks_distribution": payload["networks_distribution"],
        "source_type_distribution": payload["source_type_distribution"],
        "domains_distribution": payload["domains_distribution"],
        "domains_with_mentions_distribution": payload["domains_with_mentions_distribution"],
        "rejection_reasons_distribution": payload["rejection_reasons_distribution"],
        "failure_reasons_distribution": payload["failure_reasons_distribution"],
        "rejections": payload["rejections"],
        "failures": payload["failures"],
    }


def _sorted_counter(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))


def _get_storage_summary_view_payload() -> dict[str, object]:
    return inspect_storage_summary_view(os.getenv("DATABASE_URL")).to_dict()


def _get_storage_breakdown_payload() -> dict[str, object] | None:
    payload = inspect_storage_breakdown_view(os.getenv("DATABASE_URL"))
    if payload.status != "ready":
        return None
    return {
        key: value
        for key, value in payload.to_dict().items()
        if key
        not in {
            "status",
            "storage_configured",
            "schema_ready",
            "has_data",
            "is_empty",
            "dataset_path",
            "detail",
        }
    }


def _compute_summary_delta(
    before: dict[str, object] | None,
    after: dict[str, object] | None,
) -> dict[str, int] | None:
    if before is None or after is None:
        return None
    return {
        key: after[key] - before[key]
        for key in before
        if isinstance(before[key], int) and isinstance(after[key], int)
    }


def _get_storage_status_payload() -> dict[str, object]:
    return inspect_storage_runtime(os.getenv("DATABASE_URL")).to_dict()


def _build_api_smoke_response(response: Response) -> dict[str, object]:
    status_code = response.status_code
    body = response.json()
    return {
        "status_code": status_code,
        "body": body,
    }


def _storage_summary_to_dict(summary: object) -> dict[str, object]:
    return {
        "total_fetch_attempts": summary.total_fetch_attempts,
        "successful_fetches": summary.successful_fetches,
        "failed_fetches": summary.failed_fetches,
        "policy_rejections": summary.policy_rejections,
        "total_pages": summary.total_pages,
        "pages_with_mentions": summary.pages_with_mentions,
        "total_contexts": summary.total_contexts,
        "unique_addresses": summary.unique_addresses,
        "unique_sources": summary.unique_sources,
        "unique_domains": summary.unique_domains,
        "labels_distribution": summary.labels_distribution,
    }


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _trace_optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


def _trace_optional_str(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def _persist_if_configured(
    *,
    source_url: str,
    raw_text: str,
    source_type: str,
    fetched_at: datetime | None = None,
    mentions: list[AddressMention],
    labels: list[WeakLabelResult],
) -> None:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
        storage_service.persist_score(
            source_url=source_url,
            raw_text=raw_text,
            source_type=source_type,
            fetched_at=fetched_at,
            mentions=mentions,
            labels=labels,
        )
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    finally:
        storage_service.close()


def _persist_discovery_run_if_configured(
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
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
        storage_service.record_discovery_run(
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
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    finally:
        storage_service.close()


def _persist_site_crawl_run_if_configured(payload: dict[str, object]) -> None:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
        storage_service.record_site_crawl_run(
            seed_urls=list(payload["seed_urls"]),
            allow_domains=list(payload["allow_domains"]),
            max_depth=int(payload["max_depth"]),
            max_pages=int(payload["max_pages"]),
            discovered_urls=int(payload["discovered_urls"]),
            duplicate_urls_skipped=int(payload["duplicate_urls_skipped"]),
            skipped_existing_urls=int(payload["skipped_existing_urls"]),
            requested_urls=int(payload["requested_urls"]),
            accepted_urls=int(payload["accepted_urls"]),
            rejected_urls=int(payload["rejected_urls"]),
            fetched_pages=int(payload["fetched_pages"]),
            failed_urls=int(payload["failed_urls"]),
            pages_with_mentions=int(payload["pages_with_mentions"]),
            total_mentions=int(payload["total_mentions"]),
            labels_distribution=dict(payload["labels_distribution"]),
            networks_distribution=dict(payload["networks_distribution"]),
            page_summaries=list(payload.get("page_summaries", [])),
            issue_summaries=list(payload.get("failure_summaries", []))
            + list(payload.get("rejection_summaries", [])),
        )
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    finally:
        storage_service.close()


def _build_existing_page_skipper(
    *,
    refetch_existing: bool,
) -> tuple[Callable[[str], bool] | None, Callable[[], None] | None]:
    if refetch_existing:
        return None, None

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return None, None

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
    except RuntimeError:
        storage_service.close()
        raise

    cache: dict[str, bool] = {}

    def should_skip(url: str) -> bool:
        if url not in cache:
            new_urls, _skipped_urls = storage_service.split_new_page_urls([url])
            cache[url] = not new_urls
        return cache[url]

    return should_skip, storage_service.close


def _create_storage_service_from_env() -> StorageService | None:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        return None

    storage_service = StorageService(database_url)
    try:
        storage_service.ensure_schema_ready()
    except RuntimeError:
        storage_service.close()
        raise
    return storage_service


def _merge_mention_and_label(
    mention: AddressMention,
    label_result: WeakLabelResult,
) -> dict[str, object]:
    merged = _model_to_dict(mention)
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


def _evaluate_demo_dataset(dataset: Path) -> dict[str, object]:
    records = _load_demo_dataset(dataset)
    evaluations: list[dict[str, object]] = []

    for record in records:
        mentions = build_address_mentions(
            content=record.content,
            source_url=record.source_url,
            source_type=record.source_type,
        )
        label_results = label_address_mentions(mentions)
        predicted_labels = [result.label for result in label_results]
        label_match = (
            True
            if record.expected_label is None
            else record.expected_label in predicted_labels
        )
        mention_match = (
            True
            if record.expected_mention_count is None
            else len(mentions) == record.expected_mention_count
        )
        match = label_match and mention_match and record.expected_match
        evaluations.append(
            {
                "id": record.id,
                "expected_label": record.expected_label,
                "expected_mention_count": record.expected_mention_count,
                "predicted_labels": predicted_labels,
                "match": match,
                "mention_count": len(mentions),
                "results": [
                    _merge_mention_and_label(mention=mention, label_result=label_result)
                    for mention, label_result in zip(mentions, label_results, strict=False)
                ],
            }
        )

    return {
        "dataset": str(dataset),
        "total_records": len(records),
        "matched_records": sum(1 for item in evaluations if item["match"]),
        "records": evaluations,
    }


def _model_to_dict(model: ExtractedAddress | AddressMention | WeakLabelResult) -> dict[str, object]:
    return model.model_dump(mode="json")


def _emit_json(payload: object) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
