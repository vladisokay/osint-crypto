"""Predict a label from text using the saved baseline model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from classifier.train import DEFAULT_MODEL_PATH, load_model_bundle


def predict_text(text: str, model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, object]:
    """Predict the most likely label and per-class probabilities for one text."""

    bundle = load_model_bundle(model_path)
    pipeline = bundle["pipeline"]

    probabilities = pipeline.predict_proba([text])[0]
    classes = list(pipeline.classes_)
    class_probabilities = {
        label: float(probability)
        for label, probability in zip(classes, probabilities, strict=False)
    }
    predicted_index = max(range(len(classes)), key=lambda index: probabilities[index])

    return {
        "model_path": str(model_path),
        "label": classes[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "class_probabilities": class_probabilities,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a label for one text input.")
    parser.add_argument("--text", type=str, default=None, help="Inline text to classify.")
    parser.add_argument("--file", type=Path, default=None, help="Optional UTF-8 file to classify.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the saved model bundle.",
    )
    args = parser.parse_args()

    if (args.text is None) == (args.file is None):
        parser.error("Provide exactly one of --text or --file.")

    text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
    prediction = predict_text(text=text, model_path=args.model_path)
    print(json.dumps(prediction, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

