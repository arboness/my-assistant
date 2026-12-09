import json

import pandas as pd
import pytest

from my_assistant.ai.client import Analysis
from my_assistant.api.ratelimit import RateLimiter
from my_assistant.model.evaluate import build_retrain_dataset, evaluate_real, load_real
from my_assistant.model.predict import IntentClassifier


def _write(tmp_path, text):
    path = tmp_path / "real_test.csv"
    path.write_text(text, encoding="utf-8")
    return path


REAL = """text,label,author
mándale un wasap a mi madre que llego tarde,send_whatsapp,RA
escribe a pedro por whatsapp,send_whatsapp,RA
envía un correo a laura,send_email,AB
apunta en la agenda cena el lunes,create_event,AB
qué tiempo hace hoy,other,RA
,other,RA
"""


def test_load_real_validates_and_drops_empty(tmp_path):
    df = load_real(_write(tmp_path, REAL))
    assert len(df) == 5
    assert set(df["label"]) == {"send_whatsapp", "send_email", "create_event", "other"}


def test_load_real_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_real(tmp_path / "no.csv")
    with pytest.raises(ValueError, match="no tiene frases"):
        load_real(_write(tmp_path, "text,label,author\n"))
    with pytest.raises(ValueError, match="etiquetas desconocidas"):
        load_real(_write(tmp_path, "text,label\nhola,saludo\n"))
    with pytest.raises(ValueError, match="faltan las columnas"):
        load_real(_write(tmp_path, "frase,etiqueta\nhola,other\n"))


def test_evaluate_real_sklearn_only(tiny_pipeline, tmp_path):
    df = load_real(_write(tmp_path, REAL))
    result = evaluate_real(IntentClassifier(tiny_pipeline, threshold=0.0), df)
    assert result["n"] == 5
    assert result["support"] == {"send_email": 1, "create_event": 1, "send_whatsapp": 2, "other": 1}
    assert 0 <= result["f1_macro"] <= 1
    assert result["confusion"]["labels"]
    assert len(result["confusion"]["matrix"]) == len(result["confusion"]["labels"])
    assert all(e["label"] != e["predicted"] for e in result["errors"])
    assert "ai" not in result
    assert set(result["by_author"]) == {"RA", "AB"}
    assert result["by_author"]["RA"]["n"] == 3
    assert set(result["by_author"]["AB"]["recall_per_class"]) == {"send_email", "create_event"}
    json.dumps(result)  # serializable


class _PerfectLLM:
    name = "groq"

    def __init__(self, truth):
        self.truth = truth

    def analyze(self, text, fallback_intent):
        return Analysis(self.truth[text], {}, self.name)


def test_evaluate_real_with_ai(tiny_pipeline, tmp_path):
    df = load_real(_write(tmp_path, REAL))
    llm = _PerfectLLM(dict(zip(df["text"], df["label"], strict=True)))
    result = evaluate_real(IntentClassifier(tiny_pipeline, threshold=0.0), df, ai_client=llm)
    assert result["ai"]["provider"] == "groq"
    assert result["ai"]["f1_macro"] == 1.0
    assert result["ai"]["fallbacks"] == 0
    assert all(a["accuracy"] == 1.0 for a in result["ai"]["by_author"].values())


def test_build_retrain_dataset_dedupes_and_excludes_real_test():
    row = {"utt": "envía un correo a laura", "label": "send_email", "partition": "train", "source": "massive"}
    df = pd.DataFrame([row])
    examples = [
        {"text": "Un WASA a juan", "label": "send_whatsapp"},
        {"text": "un wasa  a juan", "label": "send_whatsapp"},  # duplicado
        {"text": "envía un correo a laura", "label": "send_email"},  # ya está en el dataset
        {"text": "frase del test real", "label": "other"},  # contaminaría la evaluación
        {"text": "algo raro", "label": "desconocida"},
    ]
    out, added = build_retrain_dataset(df, examples, exclude_texts=["Frase del test real"])
    assert added == 1
    new = out[out["source"] == "app"].iloc[0]
    assert (new["utt"], new["label"], new["partition"]) == ("un wasa a juan", "send_whatsapp", "train")


def test_build_retrain_dataset_without_examples():
    df = pd.DataFrame([{"utt": "x", "label": "other", "partition": "train", "source": "massive"}])
    out, added = build_retrain_dataset(df, [])
    assert added == 0 and out is df


def test_cli_evaluate_empty_real_set_fails_cleanly(monkeypatch, tmp_path):
    from my_assistant import cli

    monkeypatch.setenv("REAL_TEST_PATH", str(_write(tmp_path, "text,label,author\n")))
    monkeypatch.setenv("REAL_METRICS_PATH", str(tmp_path / "real_metrics.json"))
    assert cli.main(["evaluate"]) == 1
    assert not (tmp_path / "real_metrics.json").exists()


# --------------------------------------------------------------------------- rate limit
class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_rate_limiter_window():
    clock = _Clock()
    rl = RateLimiter(limit=2, window=60, clock=clock)
    assert rl.check("a") == 0 and rl.check("a") == 0
    assert rl.check("a") > 0  # tercera en la misma ventana
    assert rl.check("b") == 0  # otro cliente no se ve afectado
    clock.t = 61
    assert rl.check("a") == 0


def test_rate_limiter_disabled():
    rl = RateLimiter(limit=0)
    assert all(rl.check("a") == 0 for _ in range(100))


class _FailingLLM:
    name = "groq"

    def analyze(self, text, fallback_intent):
        return Analysis(fallback_intent, {}, "sklearn")  # lo que devuelve FallbackAIClient si Groq falla


def test_evaluate_real_counts_llm_fallbacks(tiny_pipeline, tmp_path):
    df = load_real(_write(tmp_path, REAL))
    result = evaluate_real(IntentClassifier(tiny_pipeline, threshold=0.0), df, ai_client=_FailingLLM())
    assert result["ai"]["fallbacks"] == 5
    assert result["ai"]["f1_macro"] == result["f1_macro"]  # sin LLM, el resultado es el de sklearn
