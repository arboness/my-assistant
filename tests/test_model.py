import json

import pytest

from my_assistant.model.predict import IntentClassifier
from my_assistant.model.train import train


def test_train_saves_model_and_metrics(tiny_df, tmp_path):
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    metrics = train(tiny_df, model_path, metrics_path, c_grid=(1.0, 10.0))
    assert model_path.exists()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["best_C"] in (1.0, 10.0)
    assert 0.0 <= metrics["test"]["accuracy"] <= 1.0


def test_load_and_predict_roundtrip(tiny_df, tmp_path):
    model_path = tmp_path / "model.joblib"
    train(tiny_df, model_path, c_grid=(10.0,))
    clf = IntentClassifier.load(model_path, threshold=0.0)
    pred = clf.predict("manda un whatsapp a mamá")
    assert pred.label == "send_whatsapp"
    assert 0.0 < pred.confidence <= 1.0


def test_threshold_maps_low_confidence_to_other(tiny_pipeline):
    clf = IntentClassifier(tiny_pipeline, threshold=1.01)
    pred = clf.predict("manda un correo a ana")
    assert pred.label == "other"
    assert pred.raw_label == "send_email"


def test_empty_text_is_other(tiny_pipeline):
    assert IntentClassifier(tiny_pipeline).predict("   ").label == "other"


def test_load_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        IntentClassifier.load(tmp_path / "missing.joblib")


def test_train_requires_all_partitions(tiny_df, tmp_path):
    with pytest.raises(ValueError):
        train(tiny_df[tiny_df["partition"] == "train"], tmp_path / "m.joblib")
