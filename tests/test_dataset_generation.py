import json
from collections import Counter
from pathlib import Path

from datasets.generate import (
    CLASSIFIER_DATASET_NAME,
    EDGE_CASES_DATASET_NAME,
    MANIFEST_NAME,
    VALIDATION_DATASET_NAME,
    generate_large_datasets,
)


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_generate_large_datasets_writes_expected_files_and_counts(tmp_path: Path) -> None:
    manifest = generate_large_datasets(
        output_dir=tmp_path,
        validation_per_label=5,
        classifier_per_label=6,
        edge_case_records=24,
    )

    validation_path = tmp_path / VALIDATION_DATASET_NAME
    edge_cases_path = tmp_path / EDGE_CASES_DATASET_NAME
    classifier_path = tmp_path / CLASSIFIER_DATASET_NAME
    manifest_path = tmp_path / MANIFEST_NAME

    validation_records = _load_jsonl(validation_path)
    edge_case_records = _load_jsonl(edge_cases_path)
    classifier_records = _load_jsonl(classifier_path)
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["validation_dataset"]["total_records"] == 45
    assert manifest["classifier_dataset"]["total_records"] == 54
    assert manifest["edge_case_dataset"]["total_records"] == 24
    assert len(validation_records) == 45
    assert len(edge_case_records) == 24
    assert len(classifier_records) == 54
    assert manifest_payload["validation_dataset"]["total_records"] == 45
    assert manifest_payload["classifier_dataset"]["total_records"] == 54
    assert manifest_payload["edge_case_dataset"]["total_records"] == 24


def test_generated_validation_dataset_covers_all_labels(tmp_path: Path) -> None:
    generate_large_datasets(
        output_dir=tmp_path,
        validation_per_label=4,
        classifier_per_label=4,
        edge_case_records=24,
    )

    validation_records = _load_jsonl(tmp_path / VALIDATION_DATASET_NAME)
    label_counts = Counter(record["expected_label"] for record in validation_records)
    source_types = {record["source_type"] for record in validation_records}

    assert set(label_counts) == {
        "donation",
        "exchange",
        "gambling",
        "mining",
        "ransomware",
        "sanctions",
        "scam",
        "stolen",
        "unknown",
    }
    assert all(count == 4 for count in label_counts.values())
    assert source_types == {"html", "text"}


def test_generated_edge_case_dataset_contains_zero_and_multi_mention_scenarios(
    tmp_path: Path,
) -> None:
    generate_large_datasets(
        output_dir=tmp_path,
        validation_per_label=3,
        classifier_per_label=3,
        edge_case_records=32,
    )

    edge_case_records = _load_jsonl(tmp_path / EDGE_CASES_DATASET_NAME)
    zero_mentions = sum(1 for record in edge_case_records if record["expected_mention_count"] == 0)
    multi_mentions = sum(1 for record in edge_case_records if record["expected_mention_count"] > 1)
    unknown_labels = sum(1 for record in edge_case_records if record["expected_label"] == "unknown")

    assert len(edge_case_records) == 32
    assert zero_mentions > 0
    assert multi_mentions > 0
    assert unknown_labels > 0


def test_generated_classifier_dataset_covers_all_labels(tmp_path: Path) -> None:
    generate_large_datasets(
        output_dir=tmp_path,
        validation_per_label=2,
        classifier_per_label=5,
        edge_case_records=24,
    )

    classifier_records = _load_jsonl(tmp_path / CLASSIFIER_DATASET_NAME)
    label_counts = Counter(record["label"] for record in classifier_records)

    assert len(classifier_records) == 45
    assert all(count == 5 for count in label_counts.values())
