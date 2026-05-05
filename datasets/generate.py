"""Генерация крупных воспроизводимых наборов данных для проверки и обучения."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

LABELS = [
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

DEFAULT_OUTPUT_DIR = Path("datasets/generated")
DEFAULT_VALIDATION_PER_LABEL = 45
DEFAULT_CLASSIFIER_PER_LABEL = 60
DEFAULT_EDGE_CASE_RECORDS = 270

VALIDATION_DATASET_NAME = "validation_contexts_large.jsonl"
EDGE_CASES_DATASET_NAME = "edge_cases_large.jsonl"
CLASSIFIER_DATASET_NAME = "classifier_contexts_large.jsonl"
MANIFEST_NAME = "generation_manifest.json"

LABEL_SPECIFICATIONS = {
    "scam": {
        "validation_templates": [
            "Analysts linked {address} to a phishing scam targeting exchange clients.",
            "Victims reported fraud after sending funds to {address} in a fake recovery scheme.",
            "Investigators flagged {address} as part of a scam wallet cluster.",
            "Security teams warned that {address} was promoted in a phishing campaign.",
            "The post advertised {address} during a scam impersonation of customer support.",
        ],
        "classifier_templates": [
            "Researchers tied the wallet to a phishing scam that impersonated a support desk.",
            "Victims described the transfer as fraud after trusting the fake recovery message.",
            "The address appeared in a scam campaign that imitated a crypto exchange.",
            "The forum thread associated the wallet with a phishing scam against users.",
            "The report described the wallet as part of a fraud and scam operation.",
        ],
    },
    "stolen": {
        "validation_templates": [
            "Investigators said {address} received stolen funds after a wallet theft.",
            "Analysts traced theft proceeds into {address} after the compromise.",
            "The report described {address} as holding assets stolen from a victim.",
            "Researchers linked {address} to stolen funds moved after the breach.",
            "The cluster around {address} was marked as receiving stolen cryptocurrency.",
        ],
        "classifier_templates": [
            "Investigators said the wallet received stolen funds after a theft.",
            "Analysts traced stolen proceeds into the address cluster after the breach.",
            "The report described the wallet as connected with assets stolen from victims.",
            "Researchers linked the address to a theft and later movement of stolen funds.",
            "The case note marked the wallet as part of a stolen-funds trail.",
        ],
    },
    "ransomware": {
        "validation_templates": [
            "Incident responders said ransomware operators requested payment to {address}.",
            "The malware note instructed victims to send crypto to {address} to recover files.",
            "Investigators documented {address} as a ransomware payment wallet.",
            "The extortion message demanded payment through {address} before a decryptor release.",
            "The report linked {address} to a ransomware campaign payment flow.",
        ],
        "classifier_templates": [
            "The malware note instructed victims to pay before a decrypt tool would be shared.",
            "Incident responders described the wallet as a ransomware payment endpoint.",
            "The extortion message demanded cryptocurrency for file recovery.",
            "The report tied the wallet to a ransomware campaign and a decryptor promise.",
            "The payment request was part of a ransomware operation against victims.",
        ],
    },
    "sanctions": {
        "validation_templates": [
            "Compliance analysts added {address} to a sanctions list update.",
            "The public OFAC notice listed {address} as a blocked digital currency address.",
            "Regulators described {address} as sanctioned under an SDN entry.",
            "The sanctions bulletin referenced {address} as a blocked address.",
            "The compliance report associated {address} with a sanctions designation.",
        ],
        "classifier_templates": [
            "Compliance teams marked the wallet as sanctioned under a public notice.",
            "The address appeared in an OFAC sanctions list update.",
            "Regulators described the wallet as a blocked digital currency address.",
            "The public bulletin referred to the address as part of a sanctions designation.",
            "The compliance report treated the wallet as sanctioned under the SDN list.",
        ],
    },
    "exchange": {
        "validation_templates": [
            "Customers can use {address} as a deposit wallet on the exchange.",
            "The trading platform published {address} for exchange deposits.",
            "The exchange help page instructed users to transfer assets to {address}.",
            "The deposit guide listed {address} as the exchange wallet for customers.",
            "The platform showed {address} as a hot wallet for exchange funding.",
        ],
        "classifier_templates": [
            "Customers use the wallet as a deposit address on an exchange.",
            "The trading platform published the wallet for exchange deposits.",
            "The help page described the address as part of an exchange funding flow.",
            "The platform listed the wallet as a deposit endpoint for customers.",
            "The guide referred to the address as an exchange hot wallet.",
        ],
    },
    "donation": {
        "validation_templates": [
            "Supporters were asked to donate funds to {address} during the fundraiser.",
            "The charity page published {address} for community donations.",
            "The campaign requested a donation transfer to {address}.",
            "The fundraiser listed {address} as a donation wallet.",
            "The public page invited users to donate to {address}.",
        ],
        "classifier_templates": [
            "Supporters were asked to donate through the wallet during a fundraiser.",
            "The charity page published the address for donations.",
            "The campaign requested a donation transfer to the listed wallet.",
            "The public page referred to the address as a donation wallet.",
            "The fundraiser invited users to donate crypto to support the cause.",
        ],
    },
    "mining": {
        "validation_templates": [
            "Pool operators configured payouts from mining rewards to {address}.",
            "The mining dashboard listed {address} as the reward payout wallet.",
            "The guide instructed miners to set {address} for mining payouts.",
            "The pool account sent mining revenue to {address}.",
            "The mining manual referred to {address} as the payout address.",
        ],
        "classifier_templates": [
            "Pool operators configured the wallet for mining reward payouts.",
            "The dashboard listed the address as a mining payout wallet.",
            "The guide instructed miners to use the wallet for payouts.",
            "The pool account sent mining revenue to the listed address.",
            "The manual referred to the wallet as part of a mining payout flow.",
        ],
    },
    "gambling": {
        "validation_templates": [
            "The gambling site used {address} for casino deposits.",
            "The betting platform published {address} as a gambling wallet.",
            "Players were told to transfer crypto to {address} for wagering.",
            "The casino page listed {address} as the gambling deposit address.",
            "The sportsbook post referenced {address} for betting deposits.",
        ],
        "classifier_templates": [
            "The gambling site used the wallet for casino deposits.",
            "The betting platform published the address as a gambling wallet.",
            "Players were told to transfer crypto for wagering.",
            "The casino page listed the address as a deposit wallet for gambling.",
            "The sportsbook note referred to the wallet as a betting deposit address.",
        ],
    },
    "unknown": {
        "validation_templates": [
            "The technical note referenced {address} without describing its purpose.",
            "The page mentioned {address} as part of an unrelated blockchain example.",
            "Observers recorded {address}, but the surrounding context remained unclear.",
            "The article listed {address} in a neutral discussion without interpretation.",
            "The report cited {address} while providing no explicit category.",
        ],
        "classifier_templates": [
            "The technical note referenced the wallet without describing its purpose.",
            "The page mentioned the address in a neutral blockchain example.",
            "Observers recorded the wallet, but the surrounding context remained unclear.",
            "The article listed the address in a neutral discussion without interpretation.",
            "The report cited the wallet while providing no explicit category.",
        ],
    },
}


def generate_large_datasets(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    validation_per_label: int = DEFAULT_VALIDATION_PER_LABEL,
    classifier_per_label: int = DEFAULT_CLASSIFIER_PER_LABEL,
    edge_case_records: int = DEFAULT_EDGE_CASE_RECORDS,
) -> dict[str, object]:
    """Сгенерировать крупные воспроизводимые наборы данных."""

    output_dir.mkdir(parents=True, exist_ok=True)

    validation_records = _build_validation_records(per_label=validation_per_label)
    edge_case_payload = _build_edge_case_records(total_records=edge_case_records)
    classifier_records = _build_classifier_records(per_label=classifier_per_label)

    validation_path = output_dir / VALIDATION_DATASET_NAME
    edge_cases_path = output_dir / EDGE_CASES_DATASET_NAME
    classifier_path = output_dir / CLASSIFIER_DATASET_NAME
    manifest_path = output_dir / MANIFEST_NAME

    _write_jsonl(validation_path, validation_records)
    _write_jsonl(edge_cases_path, edge_case_payload["records"])
    _write_jsonl(classifier_path, classifier_records)

    manifest = {
        "output_dir": str(output_dir),
        "validation_dataset": {
            "path": str(validation_path),
            "total_records": len(validation_records),
            "labels_distribution": dict(
                sorted(Counter(item["expected_label"] for item in validation_records).items())
            ),
        },
        "edge_case_dataset": {
            "path": str(edge_cases_path),
            "total_records": len(edge_case_payload["records"]),
            "scenario_distribution": edge_case_payload["scenario_distribution"],
            "zero_mention_cases": edge_case_payload["zero_mention_cases"],
            "multi_mention_cases": edge_case_payload["multi_mention_cases"],
        },
        "classifier_dataset": {
            "path": str(classifier_path),
            "total_records": len(classifier_records),
            "labels_distribution": dict(
                sorted(Counter(item["label"] for item in classifier_records).items())
            ),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def _build_validation_records(*, per_label: int) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for label in LABELS:
        spec = LABEL_SPECIFICATIONS[label]
        templates = spec["validation_templates"]
        for index in range(per_label):
            address = _make_address(label=label, index=index)
            rendered = templates[index % len(templates)].format(address=address)
            source_type = "html" if index % 3 == 0 else "text"
            content = _wrap_as_html(label, rendered, index) if source_type == "html" else rendered
            records.append(
                {
                    "id": f"{label}-generated-{index + 1}",
                    "content": content,
                    "source_url": f"https://generated.example/{label}/{index + 1}",
                    "source_type": source_type,
                    "expected_label": label,
                    "expected_mention_count": 1,
                }
            )
    return records


def _build_classifier_records(*, per_label: int) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for label in LABELS:
        templates = LABEL_SPECIFICATIONS[label]["classifier_templates"]
        for index in range(per_label):
            source_type = "html" if index % 4 == 0 else "text"
            text = templates[index % len(templates)]
            if source_type == "html":
                text = f"<p>{text}</p>"
            records.append(
                {
                    "id": f"{label}-classifier-{index + 1}",
                    "text": text,
                    "label": label,
                    "source_url": f"https://generated.example/processed/{label}/{index + 1}",
                    "source_type": source_type,
                }
            )
    return records


def _build_edge_case_records(*, total_records: int) -> dict[str, object]:
    scenario_counts = {
        "no_address": total_records // 4,
        "invalid_address_like": total_records // 4,
        "unknown_with_valid_address": total_records // 4,
        "multi_donation": total_records // 8,
        "multi_sanctions": total_records - (
            (total_records // 4) * 3 + (total_records // 8)
        ),
    }

    records: list[dict[str, object]] = []

    for index in range(scenario_counts["no_address"]):
        records.append(
            {
                "id": f"edge-no-address-{index + 1}",
                "content": (
                    f"General market commentary {index + 1}: analysts discussed volatility "
                    "and macroeconomic factors without publishing any wallet."
                ),
                "source_url": f"https://generated.example/edge/no-address/{index + 1}",
                "source_type": "text",
                "expected_label": None,
                "expected_mention_count": 0,
            }
        )

    for index in range(scenario_counts["invalid_address_like"]):
        invalid_token = f"0xINVALID{index:032x}"
        records.append(
            {
                "id": f"edge-invalid-like-{index + 1}",
                "content": (
                    f"Debug output referenced token {invalid_token} together with random ids "
                    "but no valid cryptocurrency address."
                ),
                "source_url": f"https://generated.example/edge/invalid/{index + 1}",
                "source_type": "text",
                "expected_label": None,
                "expected_mention_count": 0,
            }
        )

    for index in range(scenario_counts["unknown_with_valid_address"]):
        address = _make_address(label="unknown", index=index)
        source_type = "html" if index % 2 == 0 else "text"
        content = (
            f"The appendix listed {address} as an example identifier without classifying it."
        )
        if source_type == "html":
            content = _wrap_as_html("unknown", content, index)
        records.append(
            {
                "id": f"edge-unknown-valid-{index + 1}",
                "content": content,
                "source_url": f"https://generated.example/edge/unknown/{index + 1}",
                "source_type": source_type,
                "expected_label": "unknown",
                "expected_mention_count": 1,
            }
        )

    for index in range(scenario_counts["multi_donation"]):
        first = _make_address(label="donation", index=index)
        second = _make_address(label="donation", index=index + 1000)
        records.append(
            {
                "id": f"edge-multi-donation-{index + 1}",
                "content": (
                    f"The fundraiser page published two donation wallets: {first} and {second}."
                ),
                "source_url": f"https://generated.example/edge/multi-donation/{index + 1}",
                "source_type": "text",
                "expected_label": "donation",
                "expected_mention_count": 2,
            }
        )

    for index in range(scenario_counts["multi_sanctions"]):
        first = _make_address(label="sanctions", index=index)
        second = _make_address(label="sanctions", index=index + 2000)
        content = (
            "The compliance notice listed two blocked addresses under the sanctions update: "
            f"{first} and {second}."
        )
        records.append(
            {
                "id": f"edge-multi-sanctions-{index + 1}",
                "content": _wrap_as_html("sanctions", content, index),
                "source_url": f"https://generated.example/edge/multi-sanctions/{index + 1}",
                "source_type": "html",
                "expected_label": "sanctions",
                "expected_mention_count": 2,
            }
        )

    return {
        "records": records,
        "scenario_distribution": scenario_counts,
        "zero_mention_cases": (
            scenario_counts["no_address"] + scenario_counts["invalid_address_like"]
        ),
        "multi_mention_cases": (
            scenario_counts["multi_donation"] + scenario_counts["multi_sanctions"]
        ),
    }


def _wrap_as_html(label: str, body_text: str, index: int) -> str:
    title = f"{label.title()} generated page {index + 1}"
    return f"<html><head><title>{title}</title></head><body><p>{body_text}</p></body></html>"


def _make_address(*, label: str, index: int) -> str:
    if index % 2 == 0:
        return _make_eth_address(label=label, index=index)
    return _make_btc_address(label=label, index=index)


def _make_eth_address(*, label: str, index: int) -> str:
    seed = sum(ord(char) for char in label) + index + 1
    return "0x" + f"{seed:040x}"[-40:]


def _make_btc_address(*, label: str, index: int) -> str:
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    seed = sum(ord(char) for char in label) * 97 + index + 1
    chars = []
    for position in range(33):
        chars.append(alphabet[(seed + position * 11) % len(alphabet)])
    return "1" + "".join(chars)


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
