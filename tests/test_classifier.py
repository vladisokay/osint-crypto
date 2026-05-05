from pathlib import Path

from classifier.evaluate import evaluate_model
from classifier.predict import predict_text
from classifier.train import DEFAULT_DATASET_PATH, load_model_bundle, train_and_save_model

CURATED_DATASET = Path("datasets/processed/curated_contexts.jsonl")
OPEN_WEB_CURATED_DATASET = Path("datasets/processed/open_web_curated_contexts.jsonl")


def test_train_and_save_model_creates_artifact(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"

    summary = train_and_save_model(dataset_path=DEFAULT_DATASET_PATH, model_path=model_path)

    assert summary["record_count"] == 18
    assert model_path.exists()
    bundle = load_model_bundle(model_path)
    assert sorted(bundle["classes"]) == sorted(summary["classes"])


def test_evaluate_model_returns_metrics_for_all_labels() -> None:
    summary = evaluate_model(dataset_path=DEFAULT_DATASET_PATH)

    assert summary["train_size"] == 9
    assert summary["test_size"] == 9
    assert "per_class" in summary
    assert set(summary["per_class"]) == {
        "donation",
        "exchange",
        "gambling",
        "mining",
        "ransomware",
        "sanctions",
        "scam",
        "stolen",
        "unknown",
    }


def test_predict_text_returns_probabilities(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    train_and_save_model(dataset_path=DEFAULT_DATASET_PATH, model_path=model_path)

    prediction = predict_text(
        text="Please donate to the fundraiser wallet and support us.",
        model_path=model_path,
    )

    assert prediction["label"] == "donation"
    assert abs(sum(prediction["class_probabilities"].values()) - 1.0) < 1e-9


def test_curated_processed_dataset_supports_training_and_evaluation(tmp_path: Path) -> None:
    model_path = tmp_path / "curated_model.joblib"

    summary = train_and_save_model(dataset_path=CURATED_DATASET, model_path=model_path)
    evaluation = evaluate_model(dataset_path=CURATED_DATASET)

    assert summary["record_count"] == 27
    assert model_path.exists()
    assert evaluation["train_size"] == 18
    assert evaluation["test_size"] == 9
    assert set(evaluation["per_class"]) == {
        "donation",
        "exchange",
        "gambling",
        "mining",
        "ransomware",
        "sanctions",
        "scam",
        "stolen",
        "unknown",
    }


def test_open_web_curated_processed_dataset_supports_training_and_evaluation(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "open_web_curated_model.joblib"

    summary = train_and_save_model(dataset_path=OPEN_WEB_CURATED_DATASET, model_path=model_path)
    evaluation = evaluate_model(dataset_path=OPEN_WEB_CURATED_DATASET)

    assert summary["record_count"] == 18
    assert model_path.exists()
    assert evaluation["train_size"] == 9
    assert evaluation["test_size"] == 9
    assert set(evaluation["per_class"]) == {
        "donation",
        "exchange",
        "gambling",
        "mining",
        "ransomware",
        "sanctions",
        "scam",
        "stolen",
        "unknown",
    }
