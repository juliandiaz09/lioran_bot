"""A2: el encoder acepta las etiquetas en español y no adivina el orden de `LABEL_n`."""

import pytest

from chatbot.adapters.outbound.classifier.encoder_hf import EncoderError, HFEncoder
from chatbot.domain.models import Emotion

ETIQUETAS = ["alegria", "tristeza", "miedo", "ira", "asco", "sorpresa", "neutral"]


@pytest.mark.parametrize("indice, etiqueta", list(enumerate(ETIQUETAS)))
async def test_etiqueta_en_espanol(indice: int, etiqueta: str) -> None:
    logits = [10.0 if i == indice else 0.0 for i in range(len(ETIQUETAS))]
    encoder = HFEncoder(temperature_file=None, infer=lambda _: logits, id2label=dict(enumerate(ETIQUETAS)))
    assert (await encoder.classify("hola")).top() is Emotion(etiqueta)


async def test_label_n_no_se_adivina() -> None:
    encoder = HFEncoder(
        temperature_file=None, infer=lambda _: [0.0] * 7, id2label={i: f"LABEL_{i}" for i in range(7)}
    )
    with pytest.raises(EncoderError, match="LABEL_0"):
        await encoder.warmup()
