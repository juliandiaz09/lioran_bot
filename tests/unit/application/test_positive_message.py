"""A4: una emoción sin estrategia no recibe cualquiera, y la alegría no termina en disculpa."""

import pytest

from chatbot.adapters.outbound.classifier.encoder_stub import StubEncoder
from chatbot.adapters.outbound.llm.llm_fake import FakeLLM
from chatbot.adapters.outbound.memory.knowledge import InMemoryStrategyCatalog
from chatbot.adapters.outbound.memory.seed import seed_strategies
from chatbot.adapters.outbound.strategies.yaml_strategy_catalog import YamlStrategyCatalog
from chatbot.application.dto import LLMClassification
from chatbot.domain.models import Emotion, EmotionDistribution, RiskLevel
from helpers import RAIZ, TEMPLATES, command, make_harness

ALEGRIA = EmotionDistribution.from_scores({Emotion.ALEGRIA: 0.9, Emotion.NEUTRAL: 0.1})
TEXTO = "hoy estoy muy feliz"


async def _harness(riesgo: RiskLevel = RiskLevel.NONE, **kwargs):
    llm = FakeLLM(LLMClassification(ALEGRIA, riesgo), **kwargs.pop("llm", {}))
    return await make_harness(encoder=StubEncoder(fixed=ALEGRIA), llm=llm, **kwargs)


async def test_hay_una_estrategia_para_alegria_en_catalogo_y_seed() -> None:
    yaml_cat = YamlStrategyCatalog.from_file(RAIZ / "config" / "strategies.yaml")
    for catalogo in (yaml_cat, InMemoryStrategyCatalog(seed_strategies())):
        assert [s.id for s in await catalogo.for_emotion(Emotion.ALEGRIA)] == ["registro_momentos_positivos"]


async def test_alegria_usa_su_estrategia() -> None:
    h = await _harness()
    r = await h.use_case.execute(command(TEXTO))
    assert r.estrategia is not None and r.estrategia.id == "registro_momentos_positivos"
    assert r.respuesta != TEMPLATES.segura


async def test_sin_candidatas_no_se_usa_todo_el_catalogo() -> None:
    h = await _harness()
    h.use_case._catalog = InMemoryStrategyCatalog(
        [s for s in seed_strategies() if Emotion.ALEGRIA not in s.emociones_objetivo]
    )
    r = await h.use_case.execute(command(TEXTO))
    assert r.estrategia is None


async def test_alegria_sin_contexto_recibe_respuesta_positiva() -> None:
    h = await _harness(seed_kb=False)
    r = await h.use_case.execute(command(TEXTO))
    assert r.respuesta == TEMPLATES.positiva and r.estrategia is None


async def test_alegria_con_generacion_caida_recibe_respuesta_positiva() -> None:
    h = await _harness(llm={"fail_generate": True})
    r = await h.use_case.execute(command(TEXTO))
    assert r.respuesta == TEMPLATES.positiva


@pytest.mark.parametrize("riesgo", [RiskLevel.LOW, RiskLevel.MEDIUM])
async def test_con_riesgo_no_se_celebra(riesgo: RiskLevel) -> None:
    h = await _harness(riesgo, seed_kb=False)
    r = await h.use_case.execute(command(TEXTO))
    assert r.respuesta == TEMPLATES.segura
