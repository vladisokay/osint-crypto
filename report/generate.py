"""Generate a markdown report for the current MVP state."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict

from classifier.evaluate import evaluate_model
from contexts.builder import SourceType, build_address_mentions
from labeling import label_address_mentions
from storage import (
    inspect_storage_breakdowns,
    inspect_storage_examples,
    inspect_storage_runtime,
    inspect_storage_summary,
)

DEFAULT_DEMO_DATASET = Path("datasets/demo/sample_contexts.jsonl")
DEFAULT_BASELINE_DATASET = Path("datasets/processed/baseline_contexts.jsonl")
DEFAULT_OUTPUT_PATH = Path("report/generated_report.md")
DEFAULT_MODEL_PATH = Path("artifacts/model.joblib")


class DemoDatasetRecord(BaseModel):
    """One synthetic fixture dataset item."""

    model_config = ConfigDict(frozen=True)

    id: str
    content: str
    source_url: str
    source_type: SourceType
    expected_label: str


class ScoredDemoRecord(BaseModel):
    """One scored fixture dataset item."""

    model_config = ConfigDict(frozen=True)

    id: str
    expected_label: str
    predicted_labels: list[str]
    source_url: str
    evidence_examples: list[str]
    latency_ms: float


class ReportData(BaseModel):
    """Normalized report input data from synthetic fixtures or live storage."""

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
    coverage: float
    p95_latency_ms: float
    predicted_distribution: dict[str, int]
    source_type_distribution: dict[str, int]
    top_domains_by_pages: dict[str, int]
    top_domains_with_mentions: dict[str, int]
    rejection_reasons_distribution: dict[str, int]
    failure_reasons_distribution: dict[str, int]
    discovery_runs_total: int
    latest_discovery_run: dict[str, object] | None
    site_crawl_runs_total: int
    latest_site_crawl_run: dict[str, object] | None
    evidence_lines: list[str]
    matched_records_line: str


def load_demo_dataset(dataset_path: Path = DEFAULT_DEMO_DATASET) -> list[DemoDatasetRecord]:
    """Load synthetic fixture dataset records from JSONL."""

    records: list[DemoDatasetRecord] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(DemoDatasetRecord.model_validate_json(stripped))
    return records


def score_demo_dataset(
    dataset_path: Path = DEFAULT_DEMO_DATASET,
) -> tuple[list[ScoredDemoRecord], dict[str, object]]:
    """Score the synthetic fixture dataset and compute report summary metrics."""

    records = load_demo_dataset(dataset_path)
    scored_records: list[ScoredDemoRecord] = []
    addresses: set[str] = set()
    domains: set[str] = set()
    sources: set[str] = set()
    predicted_distribution: Counter[str] = Counter()
    source_type_distribution: Counter[str] = Counter()
    domains_distribution: Counter[str] = Counter()
    domains_with_mentions: Counter[str] = Counter()
    latencies_ms: list[float] = []
    non_unknown_mentions = 0
    total_mentions = 0

    for record in records:
        start = perf_counter()
        mentions = build_address_mentions(
            content=record.content,
            source_url=record.source_url,
            source_type=record.source_type,
        )
        labels = label_address_mentions(mentions)
        latency_ms = (perf_counter() - start) * 1000

        predicted_labels = [label.label for label in labels]
        evidence_examples = [label.evidence_text for label in labels[:1]]

        scored_records.append(
            ScoredDemoRecord(
                id=record.id,
                expected_label=record.expected_label,
                predicted_labels=predicted_labels,
                source_url=record.source_url,
                evidence_examples=evidence_examples,
                latency_ms=latency_ms,
            )
        )

        sources.add(record.source_url)
        source_type_distribution[record.source_type] += 1
        domain = urlparse(record.source_url).hostname
        if domain:
            domains.add(domain.lower())
            domains_distribution[domain.lower()] += 1

        for mention, label in zip(mentions, labels, strict=False):
            addresses.add(mention.normalized_address)
            predicted_distribution[label.label] += 1
            total_mentions += 1
            if label.label != "unknown":
                non_unknown_mentions += 1
                if domain:
                    domains_with_mentions[domain.lower()] += 1

        latencies_ms.append(latency_ms)

    summary = {
        "total_contexts": total_mentions,
        "unique_addresses": len(addresses),
        "unique_sources": len(sources),
        "unique_domains": len(domains),
        "coverage": (non_unknown_mentions / total_mentions) if total_mentions else 0.0,
        "p95_latency_ms": percentile_95(latencies_ms),
        "predicted_distribution": dict(sorted(predicted_distribution.items())),
        "source_type_distribution": dict(sorted(source_type_distribution.items())),
        "top_domains_by_pages": _sorted_counter(domains_distribution, limit=5),
        "top_domains_with_mentions": _sorted_counter(domains_with_mentions, limit=5),
        "rejection_reasons_distribution": {},
        "failure_reasons_distribution": {},
        "matched_demo_records": sum(
            record.expected_label in record.predicted_labels for record in scored_records
        ),
        "total_demo_records": len(scored_records),
    }
    return scored_records, summary


def percentile_95(values: list[float]) -> float:
    """Compute a simple p95 for a small list of latency values."""

    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = max(0, ceil(0.95 * len(sorted_values)) - 1)
    return float(sorted_values[index])


def load_report_data(
    demo_dataset_path: Path = DEFAULT_DEMO_DATASET,
) -> ReportData:
    """Load report summary from live storage when configured, else from fixture data."""

    database_url = os.getenv("DATABASE_URL")
    if database_url:
        summary = inspect_storage_summary(database_url)
        breakdowns = inspect_storage_breakdowns(database_url)
        examples = inspect_storage_examples(database_url, limit=5)
        if summary is None or breakdowns is None or examples is None:
            msg = (
                "Database schema is not ready. Run `make db-migrate` before using "
                "storage-backed features."
            )
            raise RuntimeError(msg)
        predicted_distribution = dict(sorted(summary.labels_distribution.items()))
        unknown_count = predicted_distribution.get("unknown", 0)
        coverage = (
            (summary.total_contexts - unknown_count) / summary.total_contexts
            if summary.total_contexts
            else 0.0
        )
        evidence_lines = [
            f"- `{example.label}` from `{example.source_url}` for `{example.address}`. "
            f"Evidence: {example.evidence_text}"
            for example in examples
        ]
        return ReportData(
            scope="storage",
            dataset_path=database_url,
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
            coverage=coverage,
            p95_latency_ms=0.0,
            predicted_distribution=predicted_distribution,
            source_type_distribution=breakdowns.source_type_distribution,
            top_domains_by_pages=breakdowns.top_domains_by_pages,
            top_domains_with_mentions=breakdowns.top_domains_with_mentions,
            rejection_reasons_distribution=breakdowns.rejection_reasons_distribution,
            failure_reasons_distribution=breakdowns.failure_reasons_distribution,
            discovery_runs_total=breakdowns.discovery_runs_total,
            latest_discovery_run=breakdowns.latest_discovery_run,
            site_crawl_runs_total=breakdowns.site_crawl_runs_total,
            latest_site_crawl_run=breakdowns.latest_site_crawl_run,
            evidence_lines=evidence_lines or ["- No stored evidence examples available."],
            matched_records_line="Live storage summary does not use fixture matching.",
        )

    scored_records, demo_summary = score_demo_dataset(demo_dataset_path)
    evidence_lines: list[str] = []
    for record in scored_records[:5]:
        evidence = (
            record.evidence_examples[0]
            if record.evidence_examples
            else "No evidence captured."
        )
        predicted = ", ".join(record.predicted_labels) or "none"
        evidence_lines.append(
            f"- `{record.id}`: expected `{record.expected_label}`, "
            f"predicted `{predicted}`. Evidence: {evidence}"
        )
    return ReportData(
        scope="demo_dataset",
        dataset_path=str(demo_dataset_path),
        total_fetch_attempts=0,
        successful_fetches=0,
        failed_fetches=0,
        policy_rejections=0,
        total_pages=len(scored_records),
        pages_with_mentions=sum(1 for record in scored_records if record.predicted_labels),
        total_contexts=demo_summary["total_contexts"],
        unique_addresses=demo_summary["unique_addresses"],
        unique_sources=demo_summary["unique_sources"],
        unique_domains=demo_summary["unique_domains"],
        success_rate=None,
        failure_rate=None,
        rejection_rate=None,
        mention_yield=None,
        coverage=demo_summary["coverage"],
        p95_latency_ms=demo_summary["p95_latency_ms"],
        predicted_distribution=demo_summary["predicted_distribution"],
        source_type_distribution=demo_summary["source_type_distribution"],
        top_domains_by_pages=demo_summary["top_domains_by_pages"],
        top_domains_with_mentions=demo_summary["top_domains_with_mentions"],
        rejection_reasons_distribution=demo_summary["rejection_reasons_distribution"],
        failure_reasons_distribution=demo_summary["failure_reasons_distribution"],
        discovery_runs_total=0,
        latest_discovery_run=None,
        site_crawl_runs_total=0,
        latest_site_crawl_run=None,
        evidence_lines=evidence_lines,
        matched_records_line=(
            "Fixture label agreement: "
            f"{demo_summary['matched_demo_records']}/{demo_summary['total_demo_records']}"
        ),
    )


def get_report_runtime_status() -> dict[str, object]:
    """Inspect whether storage-backed reporting can run safely."""

    return inspect_storage_runtime(os.getenv("DATABASE_URL")).to_dict()


def build_markdown_report(
    *,
    demo_dataset_path: Path = DEFAULT_DEMO_DATASET,
    baseline_dataset_path: Path = DEFAULT_BASELINE_DATASET,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> str:
    """Build the markdown report body."""

    report_data = load_report_data(demo_dataset_path)
    baseline_metrics = evaluate_model(dataset_path=baseline_dataset_path)

    lines = [
        "# OSINT Crypto Address Labeling Report",
        "",
        f"Generated at: {datetime.now(UTC).isoformat()}",
        "",
        "## Scope",
        "",
        f"- Dataset scope: {report_data.scope}",
        f"- Summary source: {report_data.dataset_path}",
        "- Scoring pipeline: extraction -> context building -> weak labeling",
        "- Baseline model: TF-IDF + Logistic Regression",
        "",
        "## Dataset Summary",
        "",
        f"- Total fetch attempts: {report_data.total_fetch_attempts}",
        f"- Successful fetches: {report_data.successful_fetches}",
        f"- Failed fetches: {report_data.failed_fetches}",
        f"- Policy rejections: {report_data.policy_rejections}",
        f"- Total pages: {report_data.total_pages}",
        f"- Pages with mentions: {report_data.pages_with_mentions}",
        f"- Total contexts: {report_data.total_contexts}",
        f"- Unique addresses: {report_data.unique_addresses}",
        f"- Unique sources: {report_data.unique_sources}",
        f"- Unique domains: {report_data.unique_domains}",
        f"- Coverage: {report_data.coverage:.3f}",
        f"- {report_data.matched_records_line}",
        f"- p95 pipeline latency (ms): {report_data.p95_latency_ms:.3f}",
        f"- Baseline model artifact exists: {'yes' if model_path.exists() else 'no'}",
        "",
        "## Predicted Label Distribution",
        "",
        "| Label | Count |",
        "| --- | ---: |",
    ]

    for label, count in report_data.predicted_distribution.items():
        lines.append(f"| {label} | {count} |")

    lines.extend(
        [
            "",
            "## Ingestion Quality",
            "",
            f"- Success rate: {_format_optional_float(report_data.success_rate)}",
            f"- Failure rate: {_format_optional_float(report_data.failure_rate)}",
            f"- Rejection rate: {_format_optional_float(report_data.rejection_rate)}",
            f"- Mention yield: {_format_optional_float(report_data.mention_yield)}",
        ]
    )

    lines.extend(
        [
            "",
            "## Discovery Run Analytics",
            "",
            f"- Persisted discovery runs: {report_data.discovery_runs_total}",
        ]
    )

    latest_discovery_run = report_data.latest_discovery_run
    if latest_discovery_run is None:
        lines.append("- Latest discovery run: none")
    else:
        lines.extend(
            [
                f"- Latest registry file: {latest_discovery_run['registry_file']}",
                f"- Latest discovery run timestamp: {latest_discovery_run['created_at']}",
                f"- Candidate URLs: {latest_discovery_run['unique_candidate_urls']}",
                f"- New seed URLs: {latest_discovery_run['new_seed_urls']}",
                f"- Dedup-skipped URLs: {latest_discovery_run['skipped_existing_urls']}",
                f"- Requested fetch URLs: {latest_discovery_run['requested_urls']}",
                f"- Fetched pages: {latest_discovery_run['fetched_pages']}",
                (
                    "- Total mentions from latest discovery run: "
                    f"{latest_discovery_run['total_mentions']}"
                ),
                (
                    "- Latest run refetch-existing: "
                    f"{'yes' if latest_discovery_run['refetch_existing'] else 'no'}"
                ),
            ]
        )

    lines.extend(
        [
            "",
            "## Site Crawl Run Analytics",
            "",
            f"- Persisted site crawl runs: {report_data.site_crawl_runs_total}",
        ]
    )

    latest_site_crawl_run = report_data.latest_site_crawl_run
    if latest_site_crawl_run is None:
        lines.append("- Latest site crawl run: none")
    else:
        labels_distribution = json.dumps(
            latest_site_crawl_run["labels_distribution"],
            ensure_ascii=False,
        )
        networks_distribution = json.dumps(
            latest_site_crawl_run["networks_distribution"],
            ensure_ascii=False,
        )
        lines.extend(
            [
                f"- Latest site crawl run id: {latest_site_crawl_run['id']}",
                f"- Latest site crawl run timestamp: {latest_site_crawl_run['created_at']}",
                f"- Seed URLs: {', '.join(latest_site_crawl_run['seed_urls'])}",
                f"- Allow domains: {', '.join(latest_site_crawl_run['allow_domains'])}",
                f"- Max depth: {latest_site_crawl_run['max_depth']}",
                f"- Max pages: {latest_site_crawl_run['max_pages']}",
                f"- Discovered URLs: {latest_site_crawl_run['discovered_urls']}",
                (
                    "- Duplicate URLs skipped: "
                    f"{latest_site_crawl_run['duplicate_urls_skipped']}"
                ),
                (
                    "- Storage-skipped existing URLs: "
                    f"{latest_site_crawl_run['skipped_existing_urls']}"
                ),
                f"- Requested URLs: {latest_site_crawl_run['requested_urls']}",
                f"- Accepted URLs: {latest_site_crawl_run['accepted_urls']}",
                f"- Rejected URLs: {latest_site_crawl_run['rejected_urls']}",
                f"- Fetched pages: {latest_site_crawl_run['fetched_pages']}",
                f"- Failed URLs: {latest_site_crawl_run['failed_urls']}",
                (
                    "- Pages with mentions: "
                    f"{latest_site_crawl_run['pages_with_mentions']}"
                ),
                (
                    "- Total mentions from latest site crawl run: "
                    f"{latest_site_crawl_run['total_mentions']}"
                ),
                f"- Label distribution: {labels_distribution}",
                f"- Network distribution: {networks_distribution}",
            ]
        )

    lines.extend(
        [
            "",
            "## Source Breakdown",
            "",
            "### Source Types",
            "",
            "| Source Type | Count |",
            "| --- | ---: |",
        ]
    )

    for source_type, count in report_data.source_type_distribution.items():
        lines.append(f"| {source_type} | {count} |")

    lines.extend(
        [
            "",
            "### Top Domains By Pages",
            "",
            "| Domain | Pages |",
            "| --- | ---: |",
        ]
    )

    for domain, count in report_data.top_domains_by_pages.items():
        lines.append(f"| {domain} | {count} |")

    lines.extend(
        [
            "",
            "### Top Domains With Mentions",
            "",
            "| Domain | Pages With Mentions |",
            "| --- | ---: |",
        ]
    )

    for domain, count in report_data.top_domains_with_mentions.items():
        lines.append(f"| {domain} | {count} |")

    lines.extend(
        [
            "",
            "### Top Failure Reasons",
            "",
            "| Reason | Count |",
            "| --- | ---: |",
        ]
    )

    if report_data.failure_reasons_distribution:
        for reason, count in report_data.failure_reasons_distribution.items():
            lines.append(f"| {reason} | {count} |")
    else:
        lines.append("| none | 0 |")

    lines.extend(
        [
            "",
            "### Top Rejection Reasons",
            "",
            "| Reason | Count |",
            "| --- | ---: |",
        ]
    )

    if report_data.rejection_reasons_distribution:
        for reason, count in report_data.rejection_reasons_distribution.items():
            lines.append(f"| {reason} | {count} |")
    else:
        lines.append("| none | 0 |")

    lines.extend(
        [
            "",
            "## Baseline Model Metrics",
            "",
            f"- Accuracy: {baseline_metrics['accuracy']:.3f}",
            f"- Macro F1: {baseline_metrics['macro_f1']:.3f}",
            f"- Coverage: {baseline_metrics['coverage']:.3f}",
            f"- Train size: {baseline_metrics['train_size']}",
            f"- Test size: {baseline_metrics['test_size']}",
            "",
            "### Per-Class Metrics",
            "",
            "| Label | Precision | Recall | F1 | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )

    for label, metrics in baseline_metrics["per_class"].items():
        lines.append(
            "| {label} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {support} |".format(
                label=label,
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1=metrics["f1"],
                support=metrics["support"],
            )
        )

    lines.extend(
        [
            "",
            "### High-Risk Metrics",
            "",
            "| Label | PR-AUC | Recall@FPR<=1% |",
            "| --- | ---: | ---: |",
        ]
    )

    for label, metrics in baseline_metrics["high_risk_metrics"].items():
        pr_auc = _format_optional_float(metrics["pr_auc"])
        recall = _format_optional_float(metrics["recall_at_fpr_le_0_01"])
        lines.append(f"| {label} | {pr_auc} | {recall} |")

    lines.extend(
        [
            "",
            "## Evidence Examples",
            "",
        ]
    )

    lines.extend(report_data.evidence_lines)

    lines.extend(
        [
            "",
            "## Errors And Limitations",
            "",
            (
                "- The fixture and processed datasets are synthetic and too small "
                "for real-world quality claims."
            ),
            (
                "- Weak labels still rely on deterministic heuristics and should "
                "not be treated as ground truth."
            ),
            (
                "- The baseline classifier metrics are useful for pipeline "
                "validation, not for final thesis conclusions about "
                "operational accuracy."
            ),
            (
                "- Storage-backed reporting depends on whether `DATABASE_URL` is "
                "configured and populated before report generation."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def generate_report(
    *,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    demo_dataset_path: Path = DEFAULT_DEMO_DATASET,
    baseline_dataset_path: Path = DEFAULT_BASELINE_DATASET,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, object]:
    """Generate and write the markdown report."""

    report_data = load_report_data(demo_dataset_path)
    markdown = build_markdown_report(
        demo_dataset_path=demo_dataset_path,
        baseline_dataset_path=baseline_dataset_path,
        model_path=model_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")

    return {
        "output_path": str(output_path),
        "scope": report_data.scope,
        "total_fetch_attempts": report_data.total_fetch_attempts,
        "successful_fetches": report_data.successful_fetches,
        "failed_fetches": report_data.failed_fetches,
        "policy_rejections": report_data.policy_rejections,
        "total_pages": report_data.total_pages,
        "pages_with_mentions": report_data.pages_with_mentions,
        "total_contexts": report_data.total_contexts,
        "unique_addresses": report_data.unique_addresses,
        "unique_sources": report_data.unique_sources,
        "discovery_runs_total": report_data.discovery_runs_total,
        "site_crawl_runs_total": report_data.site_crawl_runs_total,
        "examples_written": len(report_data.evidence_lines),
    }


def build_report_run_payload(
    *,
    runtime_status: dict[str, object],
    summary: dict[str, object] | None = None,
) -> tuple[dict[str, object], int]:
    """Build the final structured payload for a report run."""

    if runtime_status["status"] == "not_ready":
        return runtime_status, 1

    if summary is None:
        raise ValueError("Report summary must be provided when runtime status is not `not_ready`.")

    payload = dict(summary)
    payload["storage_status"] = runtime_status["status"]
    payload["has_data"] = runtime_status["has_data"]
    payload["is_empty"] = runtime_status["is_empty"]
    return payload, 0


def run_report_generation(
    *,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    demo_dataset_path: Path = DEFAULT_DEMO_DATASET,
    baseline_dataset_path: Path = DEFAULT_BASELINE_DATASET,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> tuple[dict[str, object], int]:
    """Run report generation with an explicit runtime readiness status."""

    runtime_status = get_report_runtime_status()
    summary = None
    if runtime_status["status"] != "not_ready":
        summary = generate_report(
            output_path=output_path,
            demo_dataset_path=demo_dataset_path,
            baseline_dataset_path=baseline_dataset_path,
            model_path=model_path,
        )
    return build_report_run_payload(
        runtime_status=runtime_status,
        summary=summary,
    )


def _format_optional_float(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _sorted_counter(counter: Counter[str], *, limit: int | None = None) -> dict[str, int]:
    items = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    if limit is not None:
        items = items[:limit]
    return dict(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a markdown report for the MVP.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the generated markdown report.",
    )
    parser.add_argument(
        "--demo-dataset",
        type=Path,
        default=DEFAULT_DEMO_DATASET,
        help="Path to the synthetic fixture JSONL dataset.",
    )
    parser.add_argument(
        "--baseline-dataset",
        type=Path,
        default=DEFAULT_BASELINE_DATASET,
        help="Path to the processed baseline JSONL dataset.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved model artifact.",
    )
    args = parser.parse_args()

    summary, exit_code = run_report_generation(
        output_path=args.output,
        demo_dataset_path=args.demo_dataset,
        baseline_dataset_path=args.baseline_dataset,
        model_path=args.model_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
