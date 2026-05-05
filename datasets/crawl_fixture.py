"""Генерация большого локального сайта для воспроизводимой проверки обхода."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

LABEL_CYCLE = [
    "scam",
    "stolen",
    "ransomware",
    "sanctions",
    "exchange",
    "donation",
    "mining",
    "gambling",
    "unknown",
]

DEFAULT_CRAWL_FIXTURE_OUTPUT_DIR = Path("datasets/generated/crawl_fixture_large")
DEFAULT_CRAWL_FIXTURE_PAGE_COUNT = 60
DEFAULT_CRAWL_FIXTURE_SEED_URL = "https://fixture-large.example/index.html"
DEFAULT_CRAWL_FIXTURE_ALLOW_DOMAINS = ["fixture-large.example"]
DEFAULT_CRAWL_FIXTURE_MANIFEST_NAME = "crawl_fixture_large_manifest.json"


def generate_large_crawl_fixture(
    *,
    output_dir: Path = DEFAULT_CRAWL_FIXTURE_OUTPUT_DIR,
    page_count: int = DEFAULT_CRAWL_FIXTURE_PAGE_COUNT,
) -> dict[str, object]:
    """Сгенерировать большой локальный сайт и манифест для проверки обхода."""

    if page_count < 3:
        msg = "page_count must be at least 3"
        raise ValueError(msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    page_infos = [_build_page_info(index) for index in range(1, page_count + 1)]
    index_html = _build_index_html(page_infos)
    (output_dir / "index.html").write_text(index_html, encoding="utf-8")

    pages_with_mentions = 0
    total_mentions = 0
    labels_distribution: Counter[str] = Counter()

    for page_info in page_infos:
        (pages_dir / page_info["filename"]).write_text(
            _build_page_html(page_info, page_count=page_count),
            encoding="utf-8",
        )
        mention_count = int(page_info["mention_count"])
        if mention_count > 0:
            pages_with_mentions += 1
            total_mentions += mention_count
            labels_distribution[str(page_info["label"])] += mention_count

    manifest = {
        "seed_url": DEFAULT_CRAWL_FIXTURE_SEED_URL,
        "allow_domains": DEFAULT_CRAWL_FIXTURE_ALLOW_DOMAINS,
        "max_depth": 2,
        "max_pages": (page_count + 1) + (3 * (page_count + 1)),
        "expected": {
            "total_pages_created": page_count + 1,
            "fetched_pages": page_count + 1,
            "pages_with_mentions": pages_with_mentions,
            "total_mentions": total_mentions,
            "discovered_urls": (4 * page_count) + 3,
            "duplicate_urls_skipped": max(0, (2 * page_count) - 2),
            "rejected_urls": 3 * (page_count + 1),
            "labels_distribution": dict(sorted(labels_distribution.items())),
            "rejected_reasons": {
                "Blocked non-HTML resource extension: .pdf": page_count + 1,
                "Blocked sensitive path pattern: /login": page_count + 1,
                "Domain `blocked.example` is not in the crawl allowlist": page_count + 1,
            },
        },
        "page_files": [
            str(Path("pages") / str(page_info["filename"])) for page_info in page_infos
        ],
    }

    manifest_path = output_dir / DEFAULT_CRAWL_FIXTURE_MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "output_dir": str(output_dir),
        "page_count": page_count,
        "manifest_path": str(manifest_path),
        "expected": manifest["expected"],
    }


def _build_index_html(page_infos: list[dict[str, object]]) -> str:
    page_links = "\n".join(
        f'<li><a href="/pages/{page["filename"]}">{page["title"]}</a></li>'
        for page in page_infos
    )
    return (
        "<html><head><title>Large crawl fixture index</title></head><body>"
        "<h1>Large crawl fixture</h1>"
        "<ul>"
        f"{page_links}"
        "</ul>"
        '<a href="/login/index">login</a>'
        '<a href="/archive/index-report.pdf">pdf</a>'
        '<a href="https://blocked.example/outside-index">outside</a>'
        "</body></html>"
    )


def _build_page_info(index: int) -> dict[str, object]:
    label = LABEL_CYCLE[(index - 1) % len(LABEL_CYCLE)]
    no_mention = index % 5 == 0
    mention_count = 0 if no_mention else (2 if index % 7 == 0 else 1)
    return {
        "index": index,
        "label": label,
        "mention_count": mention_count,
        "filename": f"page-{index:03d}.html",
        "title": f"{label.title()} page {index}",
    }


def _build_page_html(page_info: dict[str, object], *, page_count: int) -> str:
    index = int(page_info["index"])
    label = str(page_info["label"])
    mention_count = int(page_info["mention_count"])
    body = [_render_page_content(label=label, index=index, mention_count=mention_count)]

    if index < page_count:
        body.append(f'<a href="/pages/page-{index + 1:03d}.html">next</a>')
    if index > 1:
        body.append(f'<a href="/pages/page-{index - 1:03d}.html">previous</a>')

    body.append(f'<a href="/login/page-{index:03d}">login</a>')
    body.append(f'<a href="/archive/page-{index:03d}.pdf">pdf</a>')
    body.append(f'<a href="https://blocked.example/outside-{index:03d}">outside</a>')

    return (
        "<html><head>"
        f"<title>{page_info['title']}</title>"
        "</head><body>"
        f"{''.join(body)}"
        "</body></html>"
    )


def _render_page_content(*, label: str, index: int, mention_count: int) -> str:
    if mention_count == 0:
        return (
            f"<p>Neutral page {index}. This page discusses blockchain operations without "
            "publishing a usable cryptocurrency wallet.</p>"
        )

    addresses = [
        _make_address(label=label, index=index + offset * 1000)
        for offset in range(mention_count)
    ]

    if label == "scam":
        text = (
            f"Researchers linked wallet {addresses[0]} to a phishing scam targeting users."
        )
    elif label == "stolen":
        text = f"Investigators said {addresses[0]} received stolen funds after a theft."
    elif label == "ransomware":
        text = f"Incident responders described {addresses[0]} as a ransomware payment wallet."
    elif label == "sanctions":
        text = f"Compliance analysts added {addresses[0]} to a sanctions list update."
    elif label == "exchange":
        text = f"Customers can use {addresses[0]} as a deposit address on the exchange."
    elif label == "donation":
        text = f"The fundraiser invited supporters to donate through {addresses[0]}."
    elif label == "mining":
        text = f"The pool dashboard configured {addresses[0]} for mining payouts."
    elif label == "gambling":
        text = f"The betting platform published {addresses[0]} as a gambling wallet."
    else:
        text = f"The article mentioned {addresses[0]} but did not explain its purpose."

    if mention_count == 2:
        text += f" A second related address was listed as {addresses[1]}."

    return f"<p>{text}</p>"


def _make_address(*, label: str, index: int) -> str:
    if index % 2 == 0:
        seed = sum(ord(char) for char in label) + index + 1
        return "0x" + f"{seed:040x}"[-40:]

    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    seed = sum(ord(char) for char in label) * 97 + index + 1
    chars = [alphabet[(seed + position * 11) % len(alphabet)] for position in range(33)]
    return "1" + "".join(chars)
