"""Build a unified validation pack artifact for thesis and defense use."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from classifier.train import load_training_records
from report.benchmark import DEFAULT_BENCHMARK_JSON_PATH, build_benchmark_payload
from report.validation import (
    DEFAULT_VALIDATION_DATASETS,
    build_validation_summary_payload,
)

DEFAULT_PROCESSED_VALIDATION_DATASETS = [
    Path("datasets/processed/baseline_contexts.jsonl"),
    Path("datasets/processed/curated_contexts.jsonl"),
    Path("datasets/processed/open_web_curated_contexts.jsonl"),
]
DEFAULT_CRAWL_FIXTURE_MANIFEST = Path("datasets/demo/crawl_fixture_manifest.json")
DEFAULT_VALIDATION_PACK_MARKDOWN_PATH = Path("report/validation_pack.md")
DEFAULT_VALIDATION_PACK_JSON_PATH = Path("report/validation_pack.json")


def build_validation_pack_payload(
    *,
    demo_dataset_paths: list[Path] = DEFAULT_VALIDATION_DATASETS,
    processed_dataset_paths: list[Path] = DEFAULT_PROCESSED_VALIDATION_DATASETS,
    crawl_fixture_manifest_path: Path = DEFAULT_CRAWL_FIXTURE_MANIFEST,
    benchmark_json_path: Path = DEFAULT_BENCHMARK_JSON_PATH,
) -> dict[str, object]:
    """Build a unified payload over validation datasets, fixtures, and benchmarks."""

    demo_summary = build_validation_summary_payload(demo_dataset_paths)
    processed_summary = _build_processed_datasets_summary(processed_dataset_paths)
    crawl_fixture = json.loads(crawl_fixture_manifest_path.read_text(encoding="utf-8"))
    benchmark_summary = _load_or_build_benchmark_summary(benchmark_json_path)

    return {
        "demo_validation": demo_summary,
        "processed_validation": processed_summary,
        "crawl_fixture": crawl_fixture,
        "benchmark_summary": benchmark_summary,
    }


def _build_processed_datasets_summary(dataset_paths: list[Path]) -> dict[str, object]:
    dataset_summaries: list[dict[str, object]] = []
    total_records = 0
    global_labels: Counter[str] = Counter()
    global_source_types: Counter[str] = Counter()

    for dataset_path in dataset_paths:
        records = load_training_records(dataset_path)
        labels_counter = Counter(record.label for record in records)
        source_type_counter = Counter(record.source_type for record in records)

        total_records += len(records)
        global_labels.update(labels_counter)
        global_source_types.update(source_type_counter)
        dataset_summaries.append(
            {
                "dataset_path": str(dataset_path),
                "total_records": len(records),
                "labels_distribution": dict(sorted(labels_counter.items())),
                "source_type_distribution": dict(sorted(source_type_counter.items())),
            }
        )

    return {
        "total_datasets": len(dataset_paths),
        "total_records": total_records,
        "labels_distribution": dict(sorted(global_labels.items())),
        "source_type_distribution": dict(sorted(global_source_types.items())),
        "datasets": dataset_summaries,
    }


def _load_or_build_benchmark_summary(benchmark_json_path: Path) -> dict[str, object]:
    if benchmark_json_path.exists():
        return json.loads(benchmark_json_path.read_text(encoding="utf-8"))
    return build_benchmark_payload()


def build_validation_pack_markdown(payload: dict[str, object]) -> str:
    """Render a unified validation pack markdown artifact."""

    demo = payload["demo_validation"]
    processed = payload["processed_validation"]
    crawl_fixture = payload["crawl_fixture"]
    benchmark = payload["benchmark_summary"]
    benchmark_model = benchmark["baseline_model"]
    benchmark_pipeline = benchmark["pipeline"]
    benchmark_crawl = benchmark["crawl"]

    lines = [
        "# Сводка проверочных наборов",
        "",
        "## Состав проверки",
        "",
        (
            "- Файл объединяет локальные проверочные наборы, "
            "данные для классификатора, сценарий обхода и результаты замеров."
        ),
        (
            "- Он нужен как единая воспроизводимая сводка по практической проверке."
        ),
        "",
        "## Локальные проверочные наборы",
        "",
        f"- Наборов: {demo['total_datasets']}",
        f"- Записей: {demo['total_records']}",
        f"- Сценариев без найденных упоминаний: {demo['zero_mention_cases']}",
        "",
        "| Метка | Количество |",
        "| --- | ---: |",
    ]
    for label, count in demo["labels_distribution"].items():
        lines.append(f"| {label} | {count} |")

    lines.extend(
        [
            "",
            "## Данные для классификатора",
            "",
            f"- Наборов: {processed['total_datasets']}",
            f"- Записей: {processed['total_records']}",
            "",
            "| Метка | Количество |",
            "| --- | ---: |",
        ]
    )
    for label, count in processed["labels_distribution"].items():
        lines.append(f"| {label} | {count} |")

    lines.extend(
        [
            "",
            "## Сценарий обхода",
            "",
            f"- Стартовая ссылка: {crawl_fixture['seed_url']}",
            f"- Разрешенные домены: {', '.join(crawl_fixture['allow_domains'])}",
            f"- Максимальная глубина: {crawl_fixture['max_depth']}",
            (
                "- Ожидаемое число загруженных страниц: "
                f"{crawl_fixture['expected']['fetched_pages']}"
            ),
            (
                "- Ожидаемое число страниц с упоминаниями: "
                f"{crawl_fixture['expected']['pages_with_mentions']}"
            ),
            f"- Ожидаемое число упоминаний: {crawl_fixture['expected']['total_mentions']}",
            "",
            "## Замеры",
            "",
            f"- Точность базовой модели: {benchmark_model['accuracy']:.3f}",
            f"- Средний F1 базовой модели: {benchmark_model['macro_f1']:.3f}",
            (
                "- Среднее время полного локального сценария, мс: "
                f"{benchmark_pipeline['full_pipeline_avg_ms']:.4f}"
            ),
            (
                "- Среднее время обработки сценария обхода, мс: "
                f"{benchmark_crawl['processing_avg_ms']:.4f}"
            ),
            "",
            "## Вывод",
            "",
            "- Локальные наборы проверяют контролируемые сценарии обработки.",
            "- Подготовленные наборы проверяют обучение и оценку классификатора.",
            (
                "- Сценарий обхода проверяет рекурсивный переход по ссылкам "
                "и фильтрацию без зависимости от внешнего интернета."
            ),
            "- Замеры описывают время работы на воспроизводимых локальных входных данных.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_validation_pack(
    *,
    output_markdown_path: Path = DEFAULT_VALIDATION_PACK_MARKDOWN_PATH,
    output_json_path: Path = DEFAULT_VALIDATION_PACK_JSON_PATH,
    demo_dataset_paths: list[Path] = DEFAULT_VALIDATION_DATASETS,
    processed_dataset_paths: list[Path] = DEFAULT_PROCESSED_VALIDATION_DATASETS,
    crawl_fixture_manifest_path: Path = DEFAULT_CRAWL_FIXTURE_MANIFEST,
    benchmark_json_path: Path = DEFAULT_BENCHMARK_JSON_PATH,
) -> dict[str, object]:
    """Generate unified validation pack markdown and JSON artifacts."""

    payload = build_validation_pack_payload(
        demo_dataset_paths=demo_dataset_paths,
        processed_dataset_paths=processed_dataset_paths,
        crawl_fixture_manifest_path=crawl_fixture_manifest_path,
        benchmark_json_path=benchmark_json_path,
    )
    markdown = build_validation_pack_markdown(payload)

    output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_markdown_path.write_text(markdown, encoding="utf-8")
    output_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output_markdown_path": str(output_markdown_path),
        "output_json_path": str(output_json_path),
        "demo_records_total": payload["demo_validation"]["total_records"],
        "processed_records_total": payload["processed_validation"]["total_records"],
        "crawl_fixture_seed_url": payload["crawl_fixture"]["seed_url"],
    }
