import asyncio
import json
import logging
from datetime import UTC, datetime

import httpx
import pytest

from chatbot.adapters.outbound.memory.crisis import InMemoryCrisisEventRepository
from chatbot.adapters.outbound.persistence.crisis_webhook import WebhookCrisisNotifier
from chatbot.adapters.outbound.risk.rules_risk_detector import RulesRiskDetector
from chatbot.application.dto import CrisisEvent
from chatbot.config.container import build_container
from chatbot.config.settings import Settings
from helpers import RAIZ, command, make_harness

URL = "https://n8n.example/webhook/token-secreto"
EVENT = CrisisEvent("t1", "c1", "u1", ("ideacion_suicida",), "reglas", datetime(2026, 12, 1, tzinfo=UTC))
DETECTOR = RulesRiskDetector.from_file(RAIZ / "config" / "risk_lexicon.yaml")


def notifier(handler, store=None):
    store = store or InMemoryCrisisEventRepository()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return WebhookCrisisNotifier(store, URL, backoff_s=0, client=client), store


async def test_guarda_y_envia_solo_los_campos_sin_texto():
    sent = []
    n, store = notifier(lambda r: sent.append(json.loads(r.content)) or httpx.Response(200))
    await n.register(EVENT)
    await n.drain()
    assert store.events == [EVENT]
    assert sent == [
        {
            "trace_id": "t1",
            "conversation_id": "c1",
            "user_ref": "u1",
            "categorias": ["ideacion_suicida"],
            "fuente_riesgo": "reglas",
            "timestamp": "2026-12-01T00:00:00+00:00",
        }
    ]


async def test_reintenta_hasta_lograrlo():
    calls = []
    n, _ = notifier(lambda r: calls.append(1) or httpx.Response(500 if len(calls) < 3 else 200))
    await n.register(EVENT)
    await n.drain()
    assert len(calls) == 3


@pytest.mark.parametrize("failure", ["status", "exception"])
async def test_si_el_webhook_falla_el_evento_queda_y_la_url_no_se_registra(failure, caplog):
    def handler(request):
        if failure == "exception":
            raise httpx.ConnectError(f"sin conexión a {request.url}")
        return httpx.Response(503)

    caplog.set_level(logging.DEBUG, logger="chatbot")
    n, store = notifier(handler)
    await n.register(EVENT)
    await n.drain()
    assert store.events == [EVENT]
    assert any(r.getMessage() == "webhook_crisis_fallido" for r in caplog.records)
    assert all("token-secreto" not in str(r.__dict__) for r in caplog.records)


async def test_si_la_base_falla_el_aviso_sale_igual():
    calls = []
    n, _ = notifier(
        lambda r: calls.append(1) or httpx.Response(200), InMemoryCrisisEventRepository(fail=True)
    )
    with pytest.raises(RuntimeError):
        await n.register(EVENT)
    await n.drain()
    assert calls == [1]


async def test_un_webhook_colgado_no_demora_la_respuesta_al_estudiante():
    release = asyncio.Event()

    async def handler(_request):
        await release.wait()
        return httpx.Response(200)

    n, store = notifier(handler)
    h = await make_harness(risk_detector=DETECTOR, crisis_events=n, seed_kb=False)
    result = await asyncio.wait_for(h.use_case.execute(command("quiero morirme")), 1)
    assert result.es_crisis and "123" in result.respuesta and len(store.events) == 1
    release.set()
    await n.aclose()


def test_rechaza_una_url_invalida():
    with pytest.raises(ValueError):
        WebhookCrisisNotifier(InMemoryCrisisEventRepository(), "n8n/webhook")


async def test_el_contenedor_lo_activa_solo_si_hay_url():
    plain = build_container(Settings(_env_file=None))
    assert isinstance(plain.crisis_events, InMemoryCrisisEventRepository)

    wired = build_container(Settings(_env_file=None, crisis_webhook_url=URL))
    assert isinstance(wired.crisis_events, WebhookCrisisNotifier)
    await wired.close()
    assert "token-secreto" not in repr(wired.settings)


def test_en_prod_sin_url_avisa_al_arrancar(caplog):
    build_container(Settings(_env_file=None, app_env="prod", service_api_key="a", admin_api_key="b"))
    assert any(r.getMessage() == "webhook_crisis_sin_configurar" for r in caplog.records)
