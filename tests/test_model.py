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


def test_pipeline_combines_word_and_char_ngrams():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    from my_assistant.model.train import build_pipeline

    union = build_pipeline().named_steps["tfidf"]
    assert isinstance(union, FeatureUnion)
    analyzers = {name: vec.analyzer for name, vec in union.transformer_list}
    assert analyzers == {"words": "word", "chars": "char_wb"}
    assert isinstance(build_pipeline(char_ngrams=False).named_steps["tfidf"], TfidfVectorizer)


def test_char_ngrams_recognise_unseen_spelling():
    import pandas as pd

    from my_assistant.model.train import build_pipeline

    train = pd.DataFrame(
        [("manda un whatsapp a juan", "send_whatsapp"), ("envía un whatsapp a mamá", "send_whatsapp"),
         ("escribe por whatsapp a laura", "send_whatsapp"), ("envía un correo a juan", "send_email"),
         ("manda un email a mamá", "send_email"), ("escribe un correo a laura", "send_email")] * 3,
        columns=["utt", "label"],
    )
    pipe = build_pipeline().fit(train["utt"], train["label"])
    # «whats» no aparece en el entrenamiento, pero comparte n-gramas de caracteres con «whatsapp»
    assert pipe.predict(["un whats a pedro"])[0] == "send_whatsapp"
