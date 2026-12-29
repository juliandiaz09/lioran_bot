"""Plantilla de crisis según la categoría y presencia de la línea de emergencias."""

import pytest

from chatbot.adapters.outbound.risk.rules_risk_detector import RulesRiskDetector
from helpers import RAIZ, TEMPLATES, command, make_harness

DETECTOR = RulesRiskDetector.from_file(RAIZ / "config" / "risk_lexicon.yaml")


async def _responder(texto: str) -> str:
    h = await make_harness(risk_detector=DETECTOR, seed_kb=False)
    r = await h.use_case.execute(command(texto))
    assert r.es_crisis
    return r.respuesta


@pytest.mark.parametrize("texto", ["mi papá me pega", "mi papá me pega y ya no puedo más"])
async def test_violencia_usa_su_plantilla(texto: str) -> None:
    respuesta = await _responder(texto)
    assert respuesta == TEMPLATES.render_crisis([], violencia=True)
    assert "¿Hay alguien contigo" not in respuesta


@pytest.mark.parametrize(
    "texto",
    [
        "quiero morirme",
        "mi papá me pega y quiero morirme",
        "mi mamá me golpea y me tomé todas las pastillas",
        "me corto y mi novio me maltrata",
    ],
)
async def test_con_otro_riesgo_alto_prevalece_la_plantilla_general(texto: str) -> None:
    assert await _responder(texto) == TEMPLATES.render_crisis([])


@pytest.mark.parametrize("violencia", [False, True])
def test_toda_respuesta_de_crisis_incluye_el_123(violencia: bool) -> None:
    assert "123" in TEMPLATES.render_crisis([], violencia=violencia)
    assert "123" in TEMPLATES.render_crisis(["Contacto de ejemplo"], violencia=violencia)
