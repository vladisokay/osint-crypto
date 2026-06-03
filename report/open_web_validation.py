"""Проверка системы на реальных открытых страницах по заранее заданному списку URL."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict

from contexts.builder import build_address_mentions
from crawler.fetcher import FetchedPage, fetch_open_pages
from labeling import label_address_mentions

DEFAULT_OPEN_WEB_VALIDATION_MANIFEST_PATH = Path("datasets/demo/open_web_validation_urls.json")
DEFAULT_OPEN_WEB_VALIDATION_MARKDOWN_PATH = Path("report/open_web_validation.md")
DEFAULT_OPEN_WEB_VALIDATION_JSON_PATH = Path("report/open_web_validation.json")


class OpenWebValidationTarget(BaseModel):
    """Одна цель для живой проверки на открытой странице."""

    model_config = ConfigDict(frozen=True)

    id: str
    url: str
    expected_label: str
    min_mentions: int = 1
    notes: str | None = None


def load_open_web_validation_targets(
    manifest_path: Path = DEFAULT_OPEN_WEB_VALIDATION_MANIFEST_PATH,
) -> list[OpenWebValidationTarget]:
    """Загрузить список URL для живой проверки."""

    raw_targets = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [OpenWebValidationTarget.model_validate(item) for item in raw_targets]


def build_open_web_validation_payload(
    *,
    manifest_path: Path = DEFAULT_OPEN_WEB_VALIDATION_MANIFEST_PATH,
    timeout: float = 10.0,
) -> dict[str, object]:
    """Построить результат живой проверки по открытому списку URL."""

    targets = load_open_web_validation_targets(manifest_path)
    results: list[dict[str, object]] = []
    labels_distribution: Counter[str] = Counter()
    domains_distribution: Counter[str] = Counter()
    matched_targets = 0
    failed_targets = 0
    rejected_targets = 0

    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for target in targets:
            parsed = urlparse(target.url)
            if parsed.scheme not in {"http", "https"}:
                rejected_targets += 1
                results.append(
                    {
                        "id": target.id,
                        "url": target.url,
                        "status": "rejected",
                        "reason": f"Неподдерживаемая схема URL: {parsed.scheme or 'missing'}",
                        "expected_label": target.expected_label,
                        "min_mentions": target.min_mentions,
                    }
                )
                continue

            hostname = parsed.hostname.lower() if parsed.hostname else None
            if hostname:
                domains_distribution[hostname] += 1

            pages, failures = fetch_open_pages([target.url], client=client)
            if failures:
                failure = failures[0]
                failed_targets += 1
                results.append(
                    {
                        "id": target.id,
                        "url": target.url,
                        "status": "failed",
                        "reason": failure.error,
                        "status_code": failure.status_code,
                        "expected_label": target.expected_label,
                        "min_mentions": target.min_mentions,
                    }
                )
                continue

            if not pages:
                failed_targets += 1
                results.append(
                    {
                        "id": target.id,
                        "url": target.url,
                        "status": "failed",
                        "reason": "Страница не была получена",
                        "expected_label": target.expected_label,
                        "min_mentions": target.min_mentions,
                    }
                )
                continue

            page = pages[0]
            assert isinstance(page, FetchedPage)
            mentions = build_address_mentions(
                content=page.content,
                source_url=page.url,
                source_type=page.source_type,
            )
            labels = label_address_mentions(mentions)
            predicted_labels = [label.label for label in labels]
            total_mentions = len(mentions)
            label_match = target.expected_label in predicted_labels
            mention_match = total_mentions >= target.min_mentions
            matched = label_match and mention_match
            if matched:
                matched_targets += 1

            for label in predicted_labels:
                labels_distribution[label] += 1

            results.append(
                {
                    "id": target.id,
                    "url": target.url,
                    "final_url": page.url,
                    "status": "ok",
                    "expected_label": target.expected_label,
                    "min_mentions": target.min_mentions,
                    "source_type": page.source_type,
                    "status_code": page.status_code,
                    "total_mentions": total_mentions,
                    "predicted_labels": predicted_labels,
                    "matched": matched,
                    "notes": target.notes,
                    "examples": [
                        {
                            "address": mention.address,
                            "network": mention.network,
                            "label": label_result.label,
                            "confidence": label_result.confidence,
                            "evidence_text": label_result.evidence_text,
                        }
                        for mention, label_result in zip(mentions[:3], labels[:3], strict=False)
                    ],
                }
            )

    return {
        "manifest_path": str(manifest_path),
        "total_targets": len(targets),
        "matched_targets": matched_targets,
        "failed_targets": failed_targets,
        "rejected_targets": rejected_targets,
        "labels_distribution": dict(sorted(labels_distribution.items())),
        "domains_distribution": dict(sorted(domains_distribution.items())),
        "results": results,
    }


def build_open_web_validation_markdown(payload: dict[str, object]) -> str:
    """Преобразовать результат живой проверки в Markdown."""

    lines = [
        "# Живая проверка на открытых страницах",
        "",
        "## Сводка",
        "",
        f"- Файл целей: {payload['manifest_path']}",
        f"- Всего URL: {payload['total_targets']}",
        f"- Совпавших URL: {payload['matched_targets']}",
        f"- Ошибок загрузки: {payload['failed_targets']}",
        f"- Отклоненных URL: {payload['rejected_targets']}",
        "",
        "## Распределение найденных меток",
        "",
        "| Метка | Количество |",
        "| --- | ---: |",
    ]

    for label, count in payload["labels_distribution"].items():
        lines.append(f"| {label} | {count} |")

    lines.extend(
        [
            "",
            "## Результаты по страницам",
            "",
            "| Идентификатор | Ожидаемая метка | Упоминания | Совпадение | Статус | URL |",
            "| --- | --- | ---: | --- | --- | --- |",
        ]
    )

    for item in payload["results"]:
        matched_text = "да" if item.get("matched") else "нет"
        status_text = _format_open_web_status(str(item["status"]))
        if item["status"] == "ok":
            lines.append(
                (
                    "| {id} | {expected_label} | {total_mentions} | "
                    "{matched_text} | {status_text} | {url} |"
                ).format(matched_text=matched_text, status_text=status_text, **item)
            )
        else:
            lines.append(
                "| {id} | {expected_label} | 0 | нет | {status_text} | {url} |".format(
                    status_text=status_text,
                    **item,
                )
            )

    lines.extend(
        [
            "",
            "## Примечания",
            "",
            (
                "- Этот отчёт строится по реальным открытым страницам и потому "
                "зависит от их текущей доступности."
            ),
            (
                "- Он нужен для практической проверки работоспособности, "
                "а не для строгих заявлений о качестве на большом корпусе."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _format_open_web_status(status: str) -> str:
    return {
        "ok": "получено",
        "failed": "ошибка",
        "rejected": "отклонено",
    }.get(status, status)


def generate_open_web_validation_report(
    *,
    manifest_path: Path = DEFAULT_OPEN_WEB_VALIDATION_MANIFEST_PATH,
    output_markdown_path: Path = DEFAULT_OPEN_WEB_VALIDATION_MARKDOWN_PATH,
    output_json_path: Path = DEFAULT_OPEN_WEB_VALIDATION_JSON_PATH,
    timeout: float = 10.0,
) -> dict[str, object]:
    """Провести живую проверку и сохранить отчёт в Markdown и JSON."""

    payload = build_open_web_validation_payload(
        manifest_path=manifest_path,
        timeout=timeout,
    )
    markdown = build_open_web_validation_markdown(payload)

    output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_markdown_path.write_text(markdown, encoding="utf-8")
    output_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output_markdown_path": str(output_markdown_path),
        "output_json_path": str(output_json_path),
        "total_targets": payload["total_targets"],
        "matched_targets": payload["matched_targets"],
        "failed_targets": payload["failed_targets"],
        "rejected_targets": payload["rejected_targets"],
    }
