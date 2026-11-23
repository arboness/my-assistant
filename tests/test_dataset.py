import pandas as pd
import pytest

from my_assistant.data.dataset import build_dataset, generate_whatsapp_examples, load_raw, map_label


def test_map_label_known_intents():
    assert map_label("email_sendemail", "manda un correo a ana") == "send_email"
    assert map_label("calendar_set", "reunión mañana") == "create_event"
    assert map_label("weather_query", "qué tiempo hace") == "other"


def test_map_label_whatsapp_overrides_intent():
    assert map_label("email_querycontact", "enviar hola en whatsapp a vikki") == "send_whatsapp"


def test_synthetic_whatsapp_is_reproducible_and_split():
    a = generate_whatsapp_examples(100, seed=1)
    b = generate_whatsapp_examples(100, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 100
    assert set(a["label"]) == {"send_whatsapp"}
    assert set(a["partition"]) <= {"train", "dev", "test"}


def test_build_dataset_dedupes_and_labels():
    raw = pd.DataFrame(
        {
            "utt": ["Manda un correo a Ana", "manda un correo a ana ", "qué hora es"],
            "intent": ["email_sendemail", "email_sendemail", "datetime_query"],
            "partition": ["train", "train", "test"],
        }
    )
    df = build_dataset(raw, n_synthetic=10)
    assert df["utt"].is_unique
    assert (df.loc[df["utt"] == "manda un correo a ana", "label"] == "send_email").all()
    assert (df["label"] == "send_whatsapp").sum() == 10


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "nope.jsonl")
