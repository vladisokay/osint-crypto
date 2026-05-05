"""Evaluate the baseline text classifier on a deterministic split."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from classifier.train import DEFAULT_DATASET_PATH, build_pipeline, load_training_records

HIGH_RISK_LABELS = ("scam", "stolen", "ransomware", "sanctions")


def split_records_for_evaluation(
    dataset_path: Path,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Split records per label into deterministic train and test partitions."""

    grouped_records: dict[str, list[str]] = defaultdict(list)
    grouped_labels: dict[str, list[str]] = defaultdict(list)

    for record in load_training_records(dataset_path):
        grouped_records[record.label].append(record.text)
        grouped_labels[record.label].append(record.label)

    train_texts: list[str] = []
    train_labels: list[str] = []
    test_texts: list[str] = []
    test_labels: list[str] = []

    for label in sorted(grouped_records):
        texts = grouped_records[label]
        labels = grouped_labels[label]
        if len(texts) < 2:
            msg = f"Need at least 2 records for label '{label}' to evaluate deterministically."
            raise ValueError(msg)
        train_texts.extend(texts[:-1])
        train_labels.extend(labels[:-1])
        test_texts.append(texts[-1])
        test_labels.append(labels[-1])

    return train_texts, train_labels, test_texts, test_labels


def evaluate_model(dataset_path: Path = DEFAULT_DATASET_PATH) -> dict[str, object]:
    """Train on the deterministic split and return evaluation metrics."""

    train_texts, train_labels, test_texts, test_labels = split_records_for_evaluation(dataset_path)
    pipeline = build_pipeline()
    pipeline.fit(train_texts, train_labels)

    predicted_labels = pipeline.predict(test_texts)
    predicted_scores = pipeline.predict_proba(test_texts)
    classes = list(pipeline.classes_)

    precision, recall, f1, support = precision_recall_fscore_support(
        test_labels,
        predicted_labels,
        labels=classes,
        zero_division=0,
    )

    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(classes)
    }

    return {
        "dataset_path": str(dataset_path),
        "train_size": len(train_texts),
        "test_size": len(test_texts),
        "accuracy": float(accuracy_score(test_labels, predicted_labels)),
        "macro_f1": float(sum(f1) / len(f1)),
        "coverage": float(
            sum(label != "unknown" for label in predicted_labels)
            / len(predicted_labels)
        ),
        "per_class": per_class,
        "high_risk_metrics": compute_high_risk_metrics(
            true_labels=test_labels,
            predicted_scores=predicted_scores,
            classes=classes,
        ),
    }


def compute_high_risk_metrics(
    true_labels: list[str],
    predicted_scores: object,
    classes: list[str],
) -> dict[str, dict[str, float | None]]:
    """Compute one-vs-rest metrics for high-risk classes."""

    true_binary = label_binarize(true_labels, classes=classes)
    metrics: dict[str, dict[str, float | None]] = {}

    for label in HIGH_RISK_LABELS:
        if label not in classes:
            continue
        index = classes.index(label)
        target = true_binary[:, index]
        positives = int(target.sum())
        negatives = int(len(target) - positives)
        if positives == 0 or negatives == 0:
            metrics[label] = {
                "pr_auc": None,
                "recall_at_fpr_le_0_01": None,
            }
            continue

        label_scores = predicted_scores[:, index]
        pr_auc = float(average_precision_score(target, label_scores))
        fpr, tpr, _ = roc_curve(target, label_scores)
        recall_candidates = [
            float(recall)
            for false_positive_rate, recall in zip(fpr, tpr, strict=False)
            if false_positive_rate <= 0.01
        ]
        metrics[label] = {
            "pr_auc": pr_auc,
            "recall_at_fpr_le_0_01": max(recall_candidates) if recall_candidates else 0.0,
        }

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the baseline text classifier.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the processed JSONL dataset.",
    )
    args = parser.parse_args()

    summary = evaluate_model(dataset_path=args.dataset)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
