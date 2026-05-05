import json
from collections import Counter
from pathlib import Path

from typer.testing import CliRunner

from cli.main import app
from report.validation import (
    build_validation_summary_markdown,
    build_validation_summary_payload,
    generate_validation_summary,
)

EXTENDED_DATASET = Path("datasets/demo/extended_contexts.jsonl")
EDGE_DATASET = Path("datasets/demo/edge_cases.jsonl")
OPEN_WEB_DATASET = Path("datasets/demo/open_web_validation_contexts.jsonl")
runner = CliRunner()


def test_extended_dataset_covers_all_expected_labels_with_three_examples_each() -> None:
    records = [
        json.loads(line)
        for line in EXTENDED_DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    counts = Counter(record["expected_label"] for record in records)

    assert counts == {
        "scam": 3,
        "stolen": 3,
        "ransomware": 3,
        "sanctions": 3,
        "exchange": 3,
        "donation": 3,
        "mining": 3,
        "gambling": 3,
        "unknown": 3,
    }


def test_edge_case_dataset_contains_zero_multi_and_unknown_scenarios() -> None:
    records = [
        json.loads(line)
        for line in EDGE_DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    zero_mentions = sum(1 for record in records if record["expected_mention_count"] == 0)
    multi_mentions = sum(1 for record in records if record["expected_mention_count"] > 1)
    unknown_labels = sum(1 for record in records if record["expected_label"] == "unknown")

    assert len(records) == 12
    assert zero_mentions == 3
    assert multi_mentions == 3
    assert unknown_labels >= 2


def test_open_web_validation_dataset_contains_public_donation_and_sanctions_examples() -> None:
    records = [
        json.loads(line)
        for line in OPEN_WEB_DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    counts = Counter(record["expected_label"] for record in records)
    source_urls = {record["source_url"] for record in records}

    assert len(records) == 12
    assert counts == {"donation": 6, "sanctions": 6}
    assert len(source_urls) >= 6
    assert all(record["expected_mention_count"] == 1 for record in records)


def test_generate_validation_summary_writes_markdown_and_json(tmp_path: Path) -> None:
    output_markdown = tmp_path / "validation_dataset_summary.md"
    output_json = tmp_path / "validation_dataset_summary.json"

    summary = generate_validation_summary(
        output_markdown_path=output_markdown,
        output_json_path=output_json,
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    markdown = output_markdown.read_text(encoding="utf-8")

    assert summary["total_datasets"] == 4
    assert summary["total_records"] == 69
    assert summary["zero_mention_cases"] == 3
    assert payload["labels_distribution"]["donation"] == 13
    assert payload["labels_distribution"]["sanctions"] == 12
    assert payload["labels_distribution"]["scam"] == 6
    assert payload["labels_distribution"]["unknown"] == 7
    assert payload["labels_distribution"]["no_label_expected"] == 3
    assert "# Validation Dataset Summary" in markdown
    assert "## Dataset Breakdown" in markdown


def test_build_validation_summary_markdown_contains_global_tables() -> None:
    payload = build_validation_summary_payload()

    markdown = build_validation_summary_markdown(payload)

    assert "## Global Label Distribution" in markdown
    assert "## Global Source Type Distribution" in markdown


def test_fixture_score_command_supports_extended_edge_case_and_open_web_datasets() -> None:
    extended_result = runner.invoke(app, ["fixture-score", "--dataset", str(EXTENDED_DATASET)])
    edge_result = runner.invoke(app, ["fixture-score", "--dataset", str(EDGE_DATASET)])
    open_web_result = runner.invoke(app, ["fixture-score", "--dataset", str(OPEN_WEB_DATASET)])

    extended_payload = json.loads(extended_result.stdout)
    edge_payload = json.loads(edge_result.stdout)
    open_web_payload = json.loads(open_web_result.stdout)

    assert extended_result.exit_code == 0
    assert edge_result.exit_code == 0
    assert open_web_result.exit_code == 0
    assert extended_payload["total_records"] == 27
    assert extended_payload["matched_records"] == 27
    assert edge_payload["total_records"] == 12
    assert edge_payload["matched_records"] == 12
    assert open_web_payload["total_records"] == 12
    assert open_web_payload["matched_records"] == 12
