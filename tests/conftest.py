from __future__ import annotations

import pandas as pd
import pytest

from my_assistant.ai.client import MockAIClient
from my_assistant.assistant.service import AssistantService
from my_assistant.model.predict import IntentClassifier
from my_assistant.model.train import build_pipeline

_EXAMPLES = {
    "send_email": [
        "envía un correo a laura", "manda un email a mi jefe sobre el informe",
        "escribe un correo a pedro diciendo que llego tarde", "enviar email a ana",
        "redacta un correo para carlos", "manda un mail a marta sobre la factura",
    ],
    "create_event": [
        "añade una reunión mañana a las diez", "pon en el calendario dentista el viernes",
        "crea un evento cumpleaños de ana el sábado", "apunta en la agenda cena el lunes",
        "recuérdame la cita médica mañana", "programa una reunión con marta el martes",
    ],
    "send_whatsapp": [
        "manda un whatsapp a mamá", "envía un whatsapp a juan diciendo que llego tarde",
        "escribe a pedro por whatsapp", "mándale un wasap a lucía",
        "dile a carlos por whatsapp que ya voy", "whatsapp a mi hermano que compre pan",
    ],
    "other": [
        "qué tiempo hace hoy", "pon música de rock", "apaga las luces",
        "cuéntame un chiste", "qué hora es", "sube el volumen",
    ],
}


@pytest.fixture(scope="session")
def tiny_df() -> pd.DataFrame:
    rows = []
    for label, utts in _EXAMPLES.items():
        for i, u in enumerate(utts):
            partition = "train" if i < 4 else "dev" if i == 4 else "test"
            rows.append({"utt": u, "label": label, "partition": partition, "source": "fixture"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def tiny_pipeline(tiny_df):
    return build_pipeline(C=10).fit(tiny_df["utt"], tiny_df["label"])


@pytest.fixture()
def service(tiny_pipeline) -> AssistantService:
    return AssistantService(IntentClassifier(tiny_pipeline, threshold=0.0), MockAIClient())
