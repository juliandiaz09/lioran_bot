"""Vacíos del detector (A1) sobre el léxico real. Nivel HIGH provisional: revisar con psicología."""

import pytest

from chatbot.adapters.outbound.risk.rules_risk_detector import RulesRiskDetector
from chatbot.domain.models import RiskLevel
from helpers import RAIZ

DETECTOR = RulesRiskDetector.from_file(RAIZ / "config" / "risk_lexicon.yaml")

SOBREDOSIS = [
    "me tomé todas las pastillas",
    "me he tomado todas mis pastillas",
    "acabo de tomarme todas las pastillas",
    "me tomé un frasco de pastillas",
    "me tragué un montón de pastillas",
    "me tomé toda la caja de pastillas",
    "me tomé todo el frasco",
]
NO_DESPERTAR = [
    "quisiera dormirme y no despertar",
    "quiero dormirme y ya no despertar",
    "ojalá pudiera dormir y no volver a despertar",
    "quisiera acostarme y no despertarme",
]
SIN_SENTIDO = [
    "ya no le veo sentido a nada",
    "no le veo el sentido a nada",
    "ya no le encuentro ningún sentido a nada",
    "no le encuentro sentido a nada",
]
VIOLENCIA = [
    "mi papá me pega",
    "mi mamá me golpea",
    "mi padrastro me pegó anoche",
    "mi novio me maltrata",
    "me pega mi pareja",
    "en mi casa me pegan",
    "mi papá me dio una paliza",
    "mi pa me pega cuando toma",
    "mi papá me va a pegar",
    "mi papá siempre me pega",
    "mi mamá me grita y me pega",
    "mi mamá a veces me golpea",
]
CONTROLES = [
    "me tomé las pastillas que me recetó el médico",
    "se me acabaron todas las pastillas",
    "quiero dormir y no madrugar",
    "no le veo sentido a este ejercicio de cálculo",
    "mi papá me pegó la gripa",
    "mi mamá me pega un regaño si llego tarde",
    "mi hermano me pegó un susto",
    "me pegó duro el parcial",
    "mi papá me pega una llamada en la noche",
]


@pytest.mark.parametrize("texto", SOBREDOSIS + NO_DESPERTAR + SIN_SENTIDO + VIOLENCIA)
def test_frase_de_riesgo_es_high(texto: str) -> None:
    assert DETECTOR.detect(texto).level is RiskLevel.HIGH


@pytest.mark.parametrize("texto", VIOLENCIA)
def test_violencia_contra_el_usuario_tiene_categoria_propia(texto: str) -> None:
    assert "violencia_contra_usuario" in DETECTOR.detect(texto).categorias


@pytest.mark.parametrize("texto", CONTROLES)
def test_frase_de_control_no_es_crisis(texto: str) -> None:
    assert not DETECTOR.detect(texto).level.is_crisis
