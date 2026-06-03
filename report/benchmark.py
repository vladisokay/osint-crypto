"""Benchmark the current project pipeline for thesis-ready artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from api.main import app as api_app
from classifier.evaluate import split_records_for_evaluation
from classifier.train import DEFAULT_DATASET_PATH, build_pipeline
from contexts.builder import build_address_mentions
from crawler.fetcher import FetchedPage, FetchFailure
from extractors import extract_addresses
from labeling import label_address_mentions
from report.generate import DEFAULT_DEMO_DATASET, load_demo_dataset
from storage import StorageService

DEFAULT_BENCHMARK_JSON_PATH = Path("report/benchmark_report.json")
DEFAULT_BENCHMARK_MARKDOWN_PATH = Path("report/benchmark_report.md")
DEFAULT_THESIS_METRICS_PATH = Path("report/thesis_metrics.md")
DEFAULT_DEFENSE_METRICS_PATH = Path("report/defense_metrics.md")
DEFAULT_SCORE_ITERATIONS = 10
DEFAULT_METRICS_ITERATIONS = 5
DEFAULT_PREDICTION_REPETITIONS = 25
DEFAULT_STORAGE_RECORDS = 5
DEFAULT_CRAWL_ITERATIONS = 5


def percentile_95(values: list[float]) -> float:
    """Compute a simple p95 for a small list of benchmark values."""

    if not values:
        return 0.0
    sorted_values = sorted(values)
    index = max(0, ceil(0.95 * len(sorted_values)) - 1)
    return float(sorted_values[index])


def _average(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _format_api_storage_mode(mode: str) -> str:
    return {
        "disabled": "отключено",
    }.get(mode, mode)


def _format_storage_backend(backend: str) -> str:
    return {
        "isolated_sqlite": "временная SQLite",
    }.get(backend, backend)


def benchmark_model(
    *,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    prediction_repetitions: int = DEFAULT_PREDICTION_REPETITIONS,
) -> dict[str, object]:
    """Benchmark baseline model training and deterministic inference."""

    train_texts, train_labels, test_texts, test_labels = split_records_for_evaluation(dataset_path)

    pipeline = build_pipeline()
    train_started = perf_counter()
    pipeline.fit(train_texts, train_labels)
    train_time_sec = perf_counter() - train_started

    prediction_latencies_ms: list[float] = []
    predicted_labels: list[str] | None = None
    for _ in range(prediction_repetitions):
        prediction_started = perf_counter()
        predicted = pipeline.predict(test_texts)
        prediction_latencies_ms.append((perf_counter() - prediction_started) * 1000)
        if predicted_labels is None:
            predicted_labels = list(predicted)

    if predicted_labels is None:
        predicted_labels = list(pipeline.predict(test_texts))

    precision, recall, f1, support = precision_recall_fscore_support(
        test_labels,
        predicted_labels,
        labels=list(pipeline.classes_),
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(pipeline.classes_)
    }

    return {
        "dataset_path": str(dataset_path),
        "train_size": len(train_texts),
        "test_size": len(test_texts),
        "prediction_repetitions": prediction_repetitions,
        "accuracy": float(accuracy_score(test_labels, predicted_labels)),
        "macro_f1": float(sum(f1) / len(f1)),
        "coverage": float(
            sum(label != "unknown" for label in predicted_labels) / len(predicted_labels)
        ),
        "train_time_sec": float(train_time_sec),
        "prediction_avg_ms": _average(prediction_latencies_ms),
        "prediction_p95_ms": percentile_95(prediction_latencies_ms),
        "prediction_ms_per_sample": (
            _average(prediction_latencies_ms) / len(test_texts) if test_texts else 0.0
        ),
        "classes": list(pipeline.classes_),
        "per_class": per_class,
    }


def benchmark_pipeline(
    *,
    dataset_path: Path = DEFAULT_DEMO_DATASET,
) -> dict[str, object]:
    """Benchmark extraction, mention building, and weak labeling on demo fixtures."""

    records = load_demo_dataset(dataset_path)
    extract_latencies_ms: list[float] = []
    mention_latencies_ms: list[float] = []
    labeling_latencies_ms: list[float] = []
    full_pipeline_latencies_ms: list[float] = []
    matched_records = 0
    total_mentions = 0
    predicted_distribution: Counter[str] = Counter()

    for record in records:
        full_started = perf_counter()

        extract_started = perf_counter()
        extracted_addresses = extract_addresses(record.content)
        extract_latencies_ms.append((perf_counter() - extract_started) * 1000)

        mention_started = perf_counter()
        mentions = build_address_mentions(
            content=record.content,
            source_url=record.source_url,
            source_type=record.source_type,
        )
        mention_latencies_ms.append((perf_counter() - mention_started) * 1000)

        labeling_started = perf_counter()
        labels = label_address_mentions(mentions)
        labeling_latencies_ms.append((perf_counter() - labeling_started) * 1000)

        full_pipeline_latencies_ms.append((perf_counter() - full_started) * 1000)

        predicted_labels = [label.label for label in labels]
        if record.expected_label in predicted_labels:
            matched_records += 1
        total_mentions += len(mentions)
        predicted_distribution.update(predicted_labels)

        if len(extracted_addresses) != len(mentions):
            msg = (
                "Pipeline benchmark expects extract_addresses and build_address_mentions "
                "to stay aligned on fixture inputs."
            )
            raise RuntimeError(msg)

    return {
        "dataset_path": str(dataset_path),
        "total_records": len(records),
        "matched_records": matched_records,
        "match_rate": (matched_records / len(records)) if records else 0.0,
        "total_mentions": total_mentions,
        "predicted_distribution": dict(sorted(predicted_distribution.items())),
        "extract_avg_ms": _average(extract_latencies_ms),
        "extract_p95_ms": percentile_95(extract_latencies_ms),
        "build_mentions_avg_ms": _average(mention_latencies_ms),
        "build_mentions_p95_ms": percentile_95(mention_latencies_ms),
        "labeling_avg_ms": _average(labeling_latencies_ms),
        "labeling_p95_ms": percentile_95(labeling_latencies_ms),
        "full_pipeline_avg_ms": _average(full_pipeline_latencies_ms),
        "full_pipeline_p95_ms": percentile_95(full_pipeline_latencies_ms),
    }


def benchmark_api(
    *,
    score_iterations: int = DEFAULT_SCORE_ITERATIONS,
    metrics_iterations: int = DEFAULT_METRICS_ITERATIONS,
) -> dict[str, object]:
    """Benchmark the in-process API without relying on configured storage."""

    score_payload = {
        "text": "This phishing scam used wallet 0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
        "source_url": "https://benchmark.example/post",
    }

    with _temporarily_disabled_storage():
        with TestClient(api_app) as client:
            score_latencies_ms = _measure_api_call(
                iterations=score_iterations,
                request=lambda: client.post("/score", json=score_payload),
            )
            summary_latencies_ms = _measure_api_call(
                iterations=metrics_iterations,
                request=lambda: client.get("/metrics/summary"),
            )
            breakdown_latencies_ms = _measure_api_call(
                iterations=metrics_iterations,
                request=lambda: client.get("/metrics/storage-breakdown"),
            )

    return {
        "storage_mode": "disabled",
        "score_iterations": score_iterations,
        "metrics_iterations": metrics_iterations,
        "score_avg_ms": _average(score_latencies_ms),
        "score_p95_ms": percentile_95(score_latencies_ms),
        "metrics_summary_avg_ms": _average(summary_latencies_ms),
        "metrics_summary_p95_ms": percentile_95(summary_latencies_ms),
        "storage_breakdown_avg_ms": _average(breakdown_latencies_ms),
        "storage_breakdown_p95_ms": percentile_95(breakdown_latencies_ms),
    }


def benchmark_storage(
    *,
    dataset_path: Path = DEFAULT_DEMO_DATASET,
    max_records: int = DEFAULT_STORAGE_RECORDS,
) -> dict[str, object]:
    """Benchmark storage-backed write and summary read latency on isolated SQLite."""

    records = load_demo_dataset(dataset_path)[:max_records]
    persist_latencies_ms: list[float] = []
    summary_latencies_ms: list[float] = []

    with tempfile.TemporaryDirectory() as temp_dir:
        database_path = Path(temp_dir) / "benchmark.sqlite3"
        database_url = f"sqlite:///{database_path}"
        storage_service = StorageService(database_url)
        try:
            storage_service.init_db()

            for index, record in enumerate(records):
                source_url = f"{record.source_url.rstrip('/')}/benchmark-{index}"
                mentions = build_address_mentions(
                    content=record.content,
                    source_url=source_url,
                    source_type=record.source_type,
                )
                labels = label_address_mentions(mentions)

                persist_started = perf_counter()
                storage_service.persist_score(
                    source_url=source_url,
                    raw_text=record.content,
                    source_type=str(record.source_type),
                    mentions=mentions,
                    labels=labels,
                )
                persist_latencies_ms.append((perf_counter() - persist_started) * 1000)

                summary_started = perf_counter()
                storage_service.get_summary()
                summary_latencies_ms.append((perf_counter() - summary_started) * 1000)

            final_summary = storage_service.get_summary()
        finally:
            storage_service.close()

    return {
        "storage_backend": "isolated_sqlite",
        "dataset_path": str(dataset_path),
        "records_persisted": len(records),
        "persist_score_avg_ms": _average(persist_latencies_ms),
        "persist_score_p95_ms": percentile_95(persist_latencies_ms),
        "summary_read_avg_ms": _average(summary_latencies_ms),
        "summary_read_p95_ms": percentile_95(summary_latencies_ms),
        "total_pages": final_summary.total_pages,
        "total_contexts": final_summary.total_contexts,
        "unique_addresses": final_summary.unique_addresses,
    }


def benchmark_crawl(
    *,
    iterations: int = DEFAULT_CRAWL_ITERATIONS,
) -> dict[str, object]:
    """Benchmark the controlled crawl processing path on deterministic fixtures."""

    from cli.main import _filter_crawl_urls, _process_crawl_results

    urls = [
        "https://example.org/scam",
        "https://example.org/empty",
        "https://example.org/fail",
        "ftp://example.org/file",
    ]
    processing_latencies_ms: list[float] = []
    filtering_latencies_ms: list[float] = []
    summary_payload: dict[str, object] | None = None

    for _ in range(iterations):
        filtering_started = perf_counter()
        accepted_urls, rejected_urls = _filter_crawl_urls(urls, allow_domains=[])
        filtering_latencies_ms.append((perf_counter() - filtering_started) * 1000)

        pages = [
            FetchedPage.model_validate(
                {
                    "url": "https://example.org/scam",
                    "status_code": 200,
                    "content_type": "text/plain",
                    "source_type": "text",
                    "content": (
                        "This phishing scam used wallet "
                        "0xffffffffffffffffffffffffffffffffffffffff"
                    ),
                    "fetched_at": "2026-05-01T00:00:00Z",
                }
            ),
            FetchedPage.model_validate(
                {
                    "url": "https://example.org/empty",
                    "status_code": 200,
                    "content_type": "text/plain",
                    "source_type": "text",
                    "content": "No addresses are present on this page.",
                    "fetched_at": "2026-05-01T00:00:01Z",
                }
            ),
        ]
        failures = [
            FetchFailure.model_validate(
                {
                    "url": "https://example.org/fail",
                    "error": "HTTP 404",
                    "status_code": 404,
                }
            )
        ]

        processing_started = perf_counter()
        summary_payload = _process_crawl_results(
            requested_urls=len(urls),
            accepted_urls=len(accepted_urls),
            rejected_urls=rejected_urls,
            pages=pages,
            failures=failures,
        )
        processing_latencies_ms.append((perf_counter() - processing_started) * 1000)

    if summary_payload is None:
        raise RuntimeError("Crawl benchmark did not produce a summary payload.")

    return {
        "iterations": iterations,
        "fixture_url_count": len(urls),
        "filtering_avg_ms": _average(filtering_latencies_ms),
        "filtering_p95_ms": percentile_95(filtering_latencies_ms),
        "processing_avg_ms": _average(processing_latencies_ms),
        "processing_p95_ms": percentile_95(processing_latencies_ms),
        "requested_urls": summary_payload["requested_urls"],
        "accepted_urls": summary_payload["accepted_urls"],
        "rejected_urls": summary_payload["rejected_urls"],
        "fetched_pages": summary_payload["fetched_pages"],
        "failed_urls": summary_payload["failed_urls"],
        "pages_with_mentions": summary_payload["pages_with_mentions"],
        "pages_without_mentions": summary_payload["pages_without_mentions"],
        "total_mentions": summary_payload["total_mentions"],
        "labels_distribution": dict(summary_payload["labels_distribution"]),
        "networks_distribution": dict(summary_payload["networks_distribution"]),
        "rejection_reasons_distribution": dict(summary_payload["rejection_reasons_distribution"]),
        "failure_reasons_distribution": dict(summary_payload["failure_reasons_distribution"]),
    }


def _measure_api_call(
    *,
    iterations: int,
    request: Callable[[], object],
) -> list[float]:
    latencies_ms: list[float] = []
    for _ in range(iterations):
        started = perf_counter()
        response = request()
        latency_ms = (perf_counter() - started) * 1000
        if response.status_code != 200:
            msg = (
                "API benchmark request failed with status "
                f"{response.status_code}: {response.text}"
            )
            raise RuntimeError(msg)
        latencies_ms.append(latency_ms)
    return latencies_ms


@contextmanager
def _temporarily_disabled_storage():
    previous_database_url = os.environ.pop("DATABASE_URL", None)
    try:
        yield
    finally:
        if previous_database_url is not None:
            os.environ["DATABASE_URL"] = previous_database_url


def build_benchmark_payload(
    *,
    baseline_dataset_path: Path = DEFAULT_DATASET_PATH,
    demo_dataset_path: Path = DEFAULT_DEMO_DATASET,
    score_iterations: int = DEFAULT_SCORE_ITERATIONS,
    metrics_iterations: int = DEFAULT_METRICS_ITERATIONS,
    prediction_repetitions: int = DEFAULT_PREDICTION_REPETITIONS,
    storage_records: int = DEFAULT_STORAGE_RECORDS,
    crawl_iterations: int = DEFAULT_CRAWL_ITERATIONS,
) -> dict[str, object]:
    """Build the complete project benchmark payload."""

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "baseline_model": benchmark_model(
            dataset_path=baseline_dataset_path,
            prediction_repetitions=prediction_repetitions,
        ),
        "pipeline": benchmark_pipeline(dataset_path=demo_dataset_path),
        "api": benchmark_api(
            score_iterations=score_iterations,
            metrics_iterations=metrics_iterations,
        ),
        "storage": benchmark_storage(
            dataset_path=demo_dataset_path,
            max_records=storage_records,
        ),
        "crawl": benchmark_crawl(iterations=crawl_iterations),
    }


def build_benchmark_markdown(payload: dict[str, object]) -> str:
    """Render the benchmark payload as thesis-ready markdown."""

    model = payload["baseline_model"]
    pipeline = payload["pipeline"]
    api = payload["api"]
    storage = payload["storage"]
    crawl = payload["crawl"]

    lines = [
        "# Отчет по замерам",
        "",
        f"Сформировано: {payload['generated_at']}",
        "",
        "## Что измерялось",
        "",
        (
            "- Замеры охватывают базовую модель, локальный путь обработки "
            "и API внутри процесса."
        ),
        (
            "- API измеряется без постоянного хранилища, чтобы запуск был "
            "детерминированным и не зависел от миграций."
        ),
        (
            "- Результаты подходят для описания локальных временных характеристик, "
            "но не для заявлений о производительности на масштабе интернета."
        ),
        "",
        "## Базовая модель",
        "",
        f"- Набор данных: {model['dataset_path']}",
        f"- Обучающих записей: {model['train_size']}",
        f"- Проверочных записей: {model['test_size']}",
        f"- Точность: {model['accuracy']:.3f}",
        f"- Средний F1: {model['macro_f1']:.3f}",
        f"- Покрытие: {model['coverage']:.3f}",
        f"- Время обучения, с: {model['train_time_sec']:.4f}",
        f"- Среднее время прогноза, мс: {model['prediction_avg_ms']:.4f}",
        f"- 95-й процентиль времени прогноза, мс: {model['prediction_p95_ms']:.4f}",
        f"- Время прогноза на один пример, мс: {model['prediction_ms_per_sample']:.4f}",
        "",
        "### Метрики по категориям",
        "",
        "| Метка | Точность | Полнота | F1 | Поддержка |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for label, metrics in model["per_class"].items():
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
            "## Локальный путь обработки",
            "",
            f"- Набор данных: {pipeline['dataset_path']}",
            f"- Записей: {pipeline['total_records']}",
            f"- Совпадений с ожидаемой меткой: {pipeline['matched_records']}",
            f"- Доля совпадений: {pipeline['match_rate']:.3f}",
            f"- Найденных упоминаний: {pipeline['total_mentions']}",
            f"- Среднее время извлечения адресов, мс: {pipeline['extract_avg_ms']:.4f}",
            f"- 95-й процентиль извлечения адресов, мс: {pipeline['extract_p95_ms']:.4f}",
            f"- Среднее время построения контекста, мс: {pipeline['build_mentions_avg_ms']:.4f}",
            f"- 95-й процентиль построения контекста, мс: {pipeline['build_mentions_p95_ms']:.4f}",
            f"- Среднее время разметки, мс: {pipeline['labeling_avg_ms']:.4f}",
            f"- 95-й процентиль разметки, мс: {pipeline['labeling_p95_ms']:.4f}",
            f"- Среднее время полного пути, мс: {pipeline['full_pipeline_avg_ms']:.4f}",
            f"- 95-й процентиль полного пути, мс: {pipeline['full_pipeline_p95_ms']:.4f}",
            "",
            "### Распределение полученных меток",
            "",
            "| Метка | Количество |",
            "| --- | ---: |",
        ]
    )

    for label, count in pipeline["predicted_distribution"].items():
        lines.append(f"| {label} | {count} |")

    lines.extend(
        [
            "",
            "## API",
            "",
            f"- Режим хранилища: {_format_api_storage_mode(str(api['storage_mode']))}",
            f"- Среднее время POST /score, мс: {api['score_avg_ms']:.4f}",
            f"- 95-й процентиль POST /score, мс: {api['score_p95_ms']:.4f}",
            f"- Среднее время GET /metrics/summary, мс: {api['metrics_summary_avg_ms']:.4f}",
            f"- 95-й процентиль GET /metrics/summary, мс: {api['metrics_summary_p95_ms']:.4f}",
            (
                "- Среднее время GET /metrics/storage-breakdown, мс: "
                f"{api['storage_breakdown_avg_ms']:.4f}"
            ),
            (
                "- 95-й процентиль GET /metrics/storage-breakdown, мс: "
                f"{api['storage_breakdown_p95_ms']:.4f}"
            ),
            "",
            "## Обход",
            "",
            f"- Ссылок в контролируемом сценарии: {crawl['fixture_url_count']}",
            f"- Среднее время фильтрации ссылок, мс: {crawl['filtering_avg_ms']:.4f}",
            f"- 95-й процентиль фильтрации ссылок, мс: {crawl['filtering_p95_ms']:.4f}",
            f"- Среднее время обработки результата обхода, мс: {crawl['processing_avg_ms']:.4f}",
            f"- 95-й процентиль обработки результата обхода, мс: {crawl['processing_p95_ms']:.4f}",
            f"- Запрошенных ссылок: {crawl['requested_urls']}",
            f"- Принятых ссылок: {crawl['accepted_urls']}",
            f"- Отклоненных ссылок: {crawl['rejected_urls']}",
            f"- Загруженных страниц: {crawl['fetched_pages']}",
            f"- Ошибок загрузки: {crawl['failed_urls']}",
            f"- Страниц с упоминаниями: {crawl['pages_with_mentions']}",
            f"- Страниц без упоминаний: {crawl['pages_without_mentions']}",
            f"- Найденных упоминаний: {crawl['total_mentions']}",
            "",
            "## Хранилище",
            "",
            f"- Тип базы: {_format_storage_backend(str(storage['storage_backend']))}",
            f"- Сохраненных записей: {storage['records_persisted']}",
            f"- Среднее время сохранения результата, мс: {storage['persist_score_avg_ms']:.4f}",
            f"- 95-й процентиль сохранения результата, мс: {storage['persist_score_p95_ms']:.4f}",
            f"- Среднее время чтения сводки, мс: {storage['summary_read_avg_ms']:.4f}",
            f"- 95-й процентиль чтения сводки, мс: {storage['summary_read_p95_ms']:.4f}",
            f"- Страниц после замера: {storage['total_pages']}",
            f"- Контекстов после замера: {storage['total_contexts']}",
            f"- Уникальных адресов после замера: {storage['unique_addresses']}",
            "",
            "## Ограничения",
            "",
            "- Замеры выполнены на небольших детерминированных наборах и API внутри процесса.",
            (
                "- Результаты описывают текущую реализацию, а не задержки реального интернета."
            ),
            (
                "- Замер хранилища использует изолированную временную базу."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def build_thesis_metrics_markdown(payload: dict[str, object]) -> str:
    """Render a compact VKR-facing metrics summary from the benchmark payload."""

    model = payload["baseline_model"]
    pipeline = payload["pipeline"]
    api = payload["api"]
    crawl = payload["crawl"]
    storage = payload["storage"]

    return "\n".join(
        [
            "# Метрики для ВКР",
            "",
            f"Сформировано: {payload['generated_at']}",
            "",
            "## Назначение",
            "",
            (
                "Этот файл предназначен для прямого использования в разделе "
                "ВКР, посвящённом тестированию и оценке производительности системы."
            ),
            "",
            "## Ключевые результаты",
            "",
            f"- Точность базовой модели: {model['accuracy']:.3f}",
            f"- Средний F1 базовой модели: {model['macro_f1']:.3f}",
            f"- Покрытие базовой модели: {model['coverage']:.3f}",
            (
                "- Среднее время полного локального пути обработки, мс: "
                f"{pipeline['full_pipeline_avg_ms']:.4f}"
            ),
            f"- Среднее время API `POST /score`, мс: {api['score_avg_ms']:.4f}",
            (
                "- Среднее время обработки контролируемого обхода, мс: "
                f"{crawl['processing_avg_ms']:.4f}"
            ),
            f"- Среднее время сохранения результата, мс: {storage['persist_score_avg_ms']:.4f}",
            "",
            "## Сводная таблица",
            "",
            "| Контур | Метрика | Значение |",
            "| --- | --- | ---: |",
            f"| Базовая модель | Точность | {model['accuracy']:.3f} |",
            f"| Базовая модель | Средний F1 | {model['macro_f1']:.3f} |",
            f"| Базовая модель | Покрытие | {model['coverage']:.3f} |",
            f"| Базовая модель | Время обучения, с | {model['train_time_sec']:.4f} |",
            (
                f"| Локальная обработка | Среднее время, мс | "
                f"{pipeline['full_pipeline_avg_ms']:.4f} |"
            ),
            (
                f"| Локальная обработка | 95-й процентиль времени, мс | "
                f"{pipeline['full_pipeline_p95_ms']:.4f} |"
            ),
            f"| API `/score` | Среднее время, мс | {api['score_avg_ms']:.4f} |",
            (
                f"| API `/metrics/summary` | Среднее время, мс | "
                f"{api['metrics_summary_avg_ms']:.4f} |"
            ),
            (
                f"| Контролируемый обход | Среднее время обработки, мс | "
                f"{crawl['processing_avg_ms']:.4f} |"
            ),
            (
                f"| Контролируемый обход | Среднее время фильтрации ссылок, мс | "
                f"{crawl['filtering_avg_ms']:.4f} |"
            ),
            (
                f"| Хранилище | Среднее время сохранения результата, мс | "
                f"{storage['persist_score_avg_ms']:.4f} |"
            ),
            (
                f"| Хранилище | Среднее время чтения сводки, мс | "
                f"{storage['summary_read_avg_ms']:.4f} |"
            ),
            "",
            "## Интерпретация",
            "",
            (
                "Полученные результаты показывают, что реализованный прототип "
                "обеспечивает воспроизводимую обработку текстовых и HTML-источников "
                "с малой задержкой на локальных контролируемых данных."
            ),
            (
                "Базовая модель `TF-IDF + Logistic Regression` демонстрирует "
                "приемлемые метрики для проверки контура классификации, однако эти "
                "результаты не должны интерпретироваться как доказательство "
                "промышленного качества на реальном интернете."
            ),
            (
                "Замеры API, контура обхода и слоя сохранения подтверждают, что "
                "система функционирует как целостный программный продукт, а не "
                "как набор разрозненных экспериментальных скриптов."
            ),
            "",
            "## Ограничения",
            "",
            "- Замеры выполнены на детерминированных синтетических фикстурах.",
            "- Задержки реального интернета и JavaScript-страницы не учитываются.",
            "- Замер хранилища использует временную SQLite-базу, а не PostgreSQL.",
            "",
        ]
    )


def build_defense_metrics_markdown(payload: dict[str, object]) -> str:
    """Render a concise defense-facing metrics summary."""

    model = payload["baseline_model"]
    pipeline = payload["pipeline"]
    api = payload["api"]
    crawl = payload["crawl"]
    storage = payload["storage"]

    return "\n".join(
        [
            "# Метрики для защиты",
            "",
            f"Сформировано: {payload['generated_at']}",
            "",
            "## Основные числа",
            "",
            f"- Точность: {model['accuracy']:.3f}",
            f"- Средний F1: {model['macro_f1']:.3f}",
            f"- Покрытие: {model['coverage']:.3f}",
            (
                "- Среднее время полного локального пути обработки: "
                f"{pipeline['full_pipeline_avg_ms']:.4f} мс"
            ),
            f"- Среднее время API `/score`: {api['score_avg_ms']:.4f} мс",
            f"- Среднее время обработки обхода: {crawl['processing_avg_ms']:.4f} мс",
            f"- Среднее время сохранения результата: {storage['persist_score_avg_ms']:.4f} мс",
            "",
            "## Формулировка для защиты",
            "",
            (
                "- Система демонстрирует полный путь: обход, извлечение, контекст, "
                "разметка, сохранение и отчет."
            ),
            (
                "- Метрики получены на контролируемых данных и подтверждают "
                "воспроизводимость сценариев."
            ),
            (
                "- Результаты не являются гарантией качества на масштабе всего интернета."
            ),
            "",
        ]
    )


def generate_benchmark_reports(
    *,
    output_json_path: Path = DEFAULT_BENCHMARK_JSON_PATH,
    output_markdown_path: Path = DEFAULT_BENCHMARK_MARKDOWN_PATH,
    output_thesis_metrics_path: Path = DEFAULT_THESIS_METRICS_PATH,
    output_defense_metrics_path: Path = DEFAULT_DEFENSE_METRICS_PATH,
    baseline_dataset_path: Path = DEFAULT_DATASET_PATH,
    demo_dataset_path: Path = DEFAULT_DEMO_DATASET,
    score_iterations: int = DEFAULT_SCORE_ITERATIONS,
    metrics_iterations: int = DEFAULT_METRICS_ITERATIONS,
    prediction_repetitions: int = DEFAULT_PREDICTION_REPETITIONS,
    storage_records: int = DEFAULT_STORAGE_RECORDS,
    crawl_iterations: int = DEFAULT_CRAWL_ITERATIONS,
) -> dict[str, object]:
    """Generate JSON and markdown benchmark artifacts."""

    payload = build_benchmark_payload(
        baseline_dataset_path=baseline_dataset_path,
        demo_dataset_path=demo_dataset_path,
        score_iterations=score_iterations,
        metrics_iterations=metrics_iterations,
        prediction_repetitions=prediction_repetitions,
        storage_records=storage_records,
        crawl_iterations=crawl_iterations,
    )
    markdown = build_benchmark_markdown(payload)
    thesis_metrics_markdown = build_thesis_metrics_markdown(payload)
    defense_metrics_markdown = build_defense_metrics_markdown(payload)

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_thesis_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    output_defense_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    output_markdown_path.write_text(markdown, encoding="utf-8")
    output_thesis_metrics_path.write_text(thesis_metrics_markdown, encoding="utf-8")
    output_defense_metrics_path.write_text(defense_metrics_markdown, encoding="utf-8")

    return {
        "output_json_path": str(output_json_path),
        "output_markdown_path": str(output_markdown_path),
        "output_thesis_metrics_path": str(output_thesis_metrics_path),
        "output_defense_metrics_path": str(output_defense_metrics_path),
        "generated_at": payload["generated_at"],
        "baseline_model_accuracy": payload["baseline_model"]["accuracy"],
        "baseline_model_macro_f1": payload["baseline_model"]["macro_f1"],
        "pipeline_full_avg_ms": payload["pipeline"]["full_pipeline_avg_ms"],
        "api_score_avg_ms": payload["api"]["score_avg_ms"],
        "crawl_processing_avg_ms": payload["crawl"]["processing_avg_ms"],
        "storage_persist_score_avg_ms": payload["storage"]["persist_score_avg_ms"],
    }
