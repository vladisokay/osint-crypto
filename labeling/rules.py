"""Rule-based weak labeling for cryptocurrency address mentions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from contexts import AddressMention

Label = Literal[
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

RULE_KEYWORDS: dict[Label, tuple[str, ...]] = {
    "scam": ("scam", "fraud", "phishing", "ponzi", "drainer"),
    "stolen": ("stolen", "theft", "stolen funds", "drained wallet"),
    "ransomware": ("ransomware", "decrypt", "malware", "ransom note", "locker"),
    "sanctions": ("ofac", "sanctioned", "sdn", "sanctions list", "blocked address"),
    "exchange": ("exchange", "deposit", "withdrawal", "trading platform", "hot wallet"),
    "donation": ("donate", "donation", "support us", "fundraiser", "charity"),
    "mining": ("mining", "miner", "hashrate", "pool payout", "mining pool"),
    "gambling": ("casino", "bet", "betting", "gambling", "sportsbook"),
    "unknown": (),
}

RULE_BASE_CONFIDENCE: dict[Label, float] = {
    "scam": 0.84,
    "stolen": 0.83,
    "ransomware": 0.9,
    "sanctions": 0.92,
    "exchange": 0.78,
    "donation": 0.74,
    "mining": 0.72,
    "gambling": 0.8,
    "unknown": 0.1,
}


class WeakLabelResult(BaseModel):
    """Rule-based labeling output for one address mention."""

    model_config = ConfigDict(frozen=True)

    address: str
    normalized_address: str
    network: str
    source_url: str
    label: Label
    confidence: float
    explanation: str
    matched_keywords: list[str]
    evidence_text: str


def label_address_mention(mention: AddressMention) -> WeakLabelResult:
    """Assign a weak label to one address mention."""

    text = _build_rule_text(mention)
    best_label: Label = "unknown"
    best_keywords: list[str] = []
    best_confidence = RULE_BASE_CONFIDENCE["unknown"]

    for label, keywords in RULE_KEYWORDS.items():
        if label == "unknown":
            continue

        matched_keywords = [keyword for keyword in keywords if keyword in text]
        if not matched_keywords:
            continue

        confidence = min(RULE_BASE_CONFIDENCE[label] + 0.04 * (len(matched_keywords) - 1), 0.97)
        if confidence > best_confidence or (
            confidence == best_confidence and len(matched_keywords) > len(best_keywords)
        ):
            best_label = label
            best_keywords = matched_keywords
            best_confidence = confidence

    return WeakLabelResult(
        address=mention.address,
        normalized_address=mention.normalized_address,
        network=mention.network,
        source_url=mention.source_url,
        label=best_label,
        confidence=best_confidence,
        explanation=_build_explanation(best_label, best_keywords),
        matched_keywords=best_keywords,
        evidence_text=mention.evidence_text,
    )


def label_address_mentions(mentions: list[AddressMention]) -> list[WeakLabelResult]:
    """Assign weak labels to a batch of address mentions."""

    return [label_address_mention(mention) for mention in mentions]


def _build_rule_text(mention: AddressMention) -> str:
    parts = [mention.evidence_text]
    if mention.page_title:
        parts.append(mention.page_title)
    if mention.domain:
        parts.append(mention.domain)
    return " ".join(parts).lower()


def _build_explanation(label: Label, matched_keywords: list[str]) -> str:
    if label == "unknown":
        return "No weak-label keywords matched the available evidence text."
    keywords = ", ".join(matched_keywords)
    return f"Matched weak-label keywords for '{label}': {keywords}."

