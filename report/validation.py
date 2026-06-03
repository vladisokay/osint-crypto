"""Summarize validation datasets used by the project."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict

DEFAULT_VALIDATION_DATASETS = [
    Path("datasets/demo/sample_contexts.jsonl"),
    Path("datasets/demo/extended_contexts.jsonl"),
    Path("datasets/demo/edge_cases.jsonl"),
    Path("datasets/demo/open_web_validation_contexts.jsonl"),
]
DEFAULT_VALIDATION_SUMMARY_MARKDOWN_PATH = Path("report/validation_dataset_summary.md")
DEFAULT_VALIDATION_SUMMARY_JSON_PATH = Path("report/validation_dataset_summary.json")


class ValidationDatasetRecord(BaseModel):
    """One validation dataset record for fixture-based evaluation."""

    model_config = ConfigDict(frozen=True)

    id: str
    content: str
    source_url: str
    source_type: str
    expected_label: str | None = None
    expected_mention_count: int | None = None
    expected_match: bool = True


def load_validation_records(dataset_path: Path) -> list[ValidationDatasetRecord]:
    """Load validation dataset records from JSONL."""

    records: list[ValidationDatasetRecord] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(ValidationDatasetRecord.model_validate_json(stripped))
    return records


def build_validation_summary_payload(
    dataset_paths: list[Path] = DEFAULT_VALIDATION_DATASETS,
) -> dict[str, object]:
    """Build a compact summary over validation datasets."""

    dataset_summaries: list[dict[str, object]] = []
    global_labels: Counter[str] = Counter()
    global_source_types: Counter[str] = Counter()
    total_records = 0
    zero_mention_cases = 0

    for dataset_path in dataset_paths:
        records = load_validation_records(dataset_path)
        labels_counter = Counter(
            record.expected_label if record.expected_label is not None else "no_label_expected"
            for record in records
        )
        source_type_counter = Counter(record.source_type for record in records)
        dataset_zero_mentions = sum(
            1 for record in records if record.expected_mention_count == 0
        )
        dataset_multi_mentions = sum(
            1 for record in records if (record.expected_mention_count or 0) > 1
        )

        total_records += len(records)
        zero_mention_cases += dataset_zero_mentions
        global_labels.update(labels_counter)
        global_source_types.update(source_type_counter)

        dataset_summaries.append(
            {
                "dataset_path": str(dataset_path),
                "total_records": len(records),
                "labels_distribution": dict(sorted(labels_counter.items())),
                "source_type_distribution": dict(sorted(source_type_counter.items())),
                "zero_mention_cases": dataset_zero_mentions,
                "multi_mention_cases": dataset_multi_mentions,
            }
        )

    return {
        "total_datasets": len(dataset_paths),
        "total_records": total_records,
        "zero_mention_cases": zero_mention_cases,
        "labels_distribution": dict(sorted(global_labels.items())),
        "source_type_distribution": dict(sorted(global_source_types.items())),
        "datasets": dataset_summaries,
    }


def build_validation_summary_markdown(payload: dict[str, object]) -> str:
    """Render a markdown summary over validation datasets."""

    lines = [
        "# Сводка проверочных данных",
        "",
        "## Общий объем",
        "",
        f"- Наборов данных: {payload['total_datasets']}",
        f"- Записей: {payload['total_records']}",
        f"- Пограничных сценариев без упоминаний: {payload['zero_mention_cases']}",
        "",
        "## Распределение по меткам",
        "",
        "| Метка | Количество |",
        "| --- | ---: |",
    ]

    for label, count in payload["labels_distribution"].items():
        lines.append(f"| {label} | {count} |")

    lines.extend(
        [
            "",
            "## Распределение по типу источника",
            "",
            "| Тип источника | Количество |",
            "| --- | ---: |",
        ]
    )

    for source_type, count in payload["source_type_distribution"].items():
        lines.append(f"| {source_type} | {count} |")

    lines.extend(["", "## Разбивка по наборам", ""])

    for dataset in payload["datasets"]:
        lines.extend(
            [
                f"### {dataset['dataset_path']}",
                "",
                f"- Записей: {dataset['total_records']}",
                f"- Сценариев без упоминаний: {dataset['zero_mention_cases']}",
                f"- Сценариев с несколькими упоминаниями: {dataset['multi_mention_cases']}",
                "",
                "| Метка | Количество |",
                "| --- | ---: |",
            ]
        )
        for label, count in dataset["labels_distribution"].items():
            lines.append(f"| {label} | {count} |")
        lines.extend(["", "| Тип источника | Количество |", "| --- | ---: |"])
        for source_type, count in dataset["source_type_distribution"].items():
            lines.append(f"| {source_type} | {count} |")
        lines.append("")

    lines.extend(
        [
            "## Примечания",
            "",
            "- Эти наборы используются для воспроизводимой проверки.",
            "- Они расширяют сценарное покрытие, но не являются большим реальным веб-корпусом.",
            "",
        ]
    )

    return "\n".join(lines)


def generate_validation_summary(
    *,
    dataset_paths: list[Path] = DEFAULT_VALIDATION_DATASETS,
    output_markdown_path: Path = DEFAULT_VALIDATION_SUMMARY_MARKDOWN_PATH,
    output_json_path: Path = DEFAULT_VALIDATION_SUMMARY_JSON_PATH,
) -> dict[str, object]:
    """Generate markdown and JSON validation dataset summary artifacts."""

    payload = build_validation_summary_payload(dataset_paths)
    markdown = build_validation_summary_markdown(payload)

    output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_markdown_path.write_text(markdown, encoding="utf-8")
    output_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output_markdown_path": str(output_markdown_path),
        "output_json_path": str(output_json_path),
        "total_datasets": payload["total_datasets"],
        "total_records": payload["total_records"],
        "zero_mention_cases": payload["zero_mention_cases"],
    }
