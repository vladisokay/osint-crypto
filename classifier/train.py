"""Train and save the baseline text classifier."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
from pydantic import BaseModel, ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

DEFAULT_DATASET_PATH = Path("datasets/processed/baseline_contexts.jsonl")
DEFAULT_MODEL_PATH = Path("artifacts/model.joblib")


class TrainingRecord(BaseModel):
    """One processed training example for the baseline classifier."""

    model_config = ConfigDict(frozen=True)

    id: str
    text: str
    label: str
    source_url: str
    source_type: str


def load_training_records(dataset_path: Path = DEFAULT_DATASET_PATH) -> list[TrainingRecord]:
    """Load baseline training records from a JSONL file."""

    records: list[TrainingRecord] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(TrainingRecord.model_validate_json(stripped))
    return records


def build_pipeline() -> Pipeline:
    """Create the baseline TF-IDF + Logistic Regression pipeline."""

    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def train_and_save_model(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, object]:
    """Train the baseline model and save it to disk."""

    records = load_training_records(dataset_path)
    texts = [record.text for record in records]
    labels = [record.label for record in records]

    pipeline = build_pipeline()
    pipeline.fit(texts, labels)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "classes": list(pipeline.classes_),
        "dataset_path": str(dataset_path),
    }
    joblib.dump(bundle, model_path)

    return {
        "dataset_path": str(dataset_path),
        "model_path": str(model_path),
        "record_count": len(records),
        "class_counts": dict(sorted(Counter(labels).items())),
        "classes": list(pipeline.classes_),
    }


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, object]:
    """Load a saved baseline model bundle."""

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        msg = f"Unexpected model bundle format in {model_path}."
        raise ValueError(msg)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the baseline text classifier.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the processed JSONL dataset.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Where to save the trained model bundle.",
    )
    args = parser.parse_args()

    summary = train_and_save_model(dataset_path=args.dataset, model_path=args.model_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

