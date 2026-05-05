import json
from pathlib import Path

from report.benchmark import (
    build_benchmark_markdown,
    build_benchmark_payload,
    build_defense_metrics_markdown,
    build_thesis_metrics_markdown,
    generate_benchmark_reports,
)


def test_generate_benchmark_reports_writes_json_and_markdown(tmp_path: Path) -> None:
    output_json = tmp_path / "benchmark_report.json"
    output_markdown = tmp_path / "benchmark_report.md"
    output_thesis_metrics = tmp_path / "thesis_metrics.md"
    output_defense_metrics = tmp_path / "defense_metrics.md"

    summary = generate_benchmark_reports(
        output_json_path=output_json,
        output_markdown_path=output_markdown,
        output_thesis_metrics_path=output_thesis_metrics,
        output_defense_metrics_path=output_defense_metrics,
        score_iterations=2,
        metrics_iterations=1,
        prediction_repetitions=2,
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    markdown = output_markdown.read_text(encoding="utf-8")
    thesis_metrics = output_thesis_metrics.read_text(encoding="utf-8")
    defense_metrics = output_defense_metrics.read_text(encoding="utf-8")

    assert summary["output_json_path"] == str(output_json)
    assert summary["output_markdown_path"] == str(output_markdown)
    assert summary["output_thesis_metrics_path"] == str(output_thesis_metrics)
    assert summary["output_defense_metrics_path"] == str(output_defense_metrics)
    assert payload["baseline_model"]["accuracy"] >= 0
    assert payload["baseline_model"]["macro_f1"] >= 0
    assert payload["pipeline"]["full_pipeline_avg_ms"] >= 0
    assert payload["api"]["score_avg_ms"] >= 0
    assert payload["crawl"]["processing_avg_ms"] >= 0
    assert payload["storage"]["persist_score_avg_ms"] >= 0
    assert "# Project Benchmark Report" in markdown
    assert "## Baseline Model Benchmark" in markdown
    assert "## Pipeline Benchmark" in markdown
    assert "## API Benchmark" in markdown
    assert "## Crawl Benchmark" in markdown
    assert "## Storage Benchmark" in markdown
    assert "# Thesis Metrics Summary" in thesis_metrics
    assert "## Quantitative Summary Table" in thesis_metrics
    assert "# Defense Metrics" in defense_metrics
    assert "## Key Numbers" in defense_metrics


def test_build_benchmark_markdown_includes_limitations_section() -> None:
    payload = build_benchmark_payload(
        score_iterations=1,
        metrics_iterations=1,
        prediction_repetitions=1,
    )

    markdown = build_benchmark_markdown(payload)

    assert "## Limitations" in markdown
    assert "storage disabled" in markdown


def test_build_thesis_metrics_markdown_includes_interpretation_section() -> None:
    payload = build_benchmark_payload(
        score_iterations=1,
        metrics_iterations=1,
        prediction_repetitions=1,
    )

    markdown = build_thesis_metrics_markdown(payload)

    assert "## Suggested Thesis Interpretation" in markdown
    assert "| Baseline model | Accuracy |" in markdown


def test_build_defense_metrics_markdown_is_compact_and_slide_friendly() -> None:
    payload = build_benchmark_payload(
        score_iterations=1,
        metrics_iterations=1,
        prediction_repetitions=1,
    )

    markdown = build_defense_metrics_markdown(payload)

    assert "## Key Numbers" in markdown
    assert "## Defense Framing" in markdown
    assert "Accuracy:" in markdown
