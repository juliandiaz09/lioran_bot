import pytest
from fastapi.testclient import TestClient

from chatbot.adapters.inbound.api.main import create_app
from chatbot.application.dto import IngestCommand
from chatbot.config.container import build_container
from chatbot.config.settings import Settings
from helpers import documentos_de_prueba

SERVICE, ADMIN = "llave-servicio", "llave-admin"
HEADERS = {"X-API-Key": SERVICE}
COMMENT = "comentario-privado-123"


def setup(**settings):
    container = build_container(
        Settings(_env_file=None, service_api_key=SERVICE, admin_api_key=ADMIN, **settings)
    )
    return container, TestClient(create_app(container=container))


async def analyze(container, client, texto="tengo mucho miedo por el parcial"):
    await container.ingest_documents.execute(IngestCommand(documentos_de_prueba()))
    body = {"conversation_id": "c1", "user_ref": "u1", "texto": texto}
    r = client.post("/v1/analyze", json=body, headers=HEADERS)
    assert r.status_code == 200
    return r.json()


@pytest.mark.parametrize(("util", "reward"), [(True, 1.0), (False, 0.0), (1, 0.0), (3, 0.5), (5, 1.0)])
async def test_200(util, reward):
    container, client = setup()
    result = await analyze(container, client)
    body = {"trace_id": result["trace_id"], "util": util, "comentario": COMMENT}
    r = client.post("/v1/feedback", json=body, headers=HEADERS)
    assert r.status_code == 200
    assert r.json() == {
        "trace_id": result["trace_id"],
        "strategy_id": result["estrategia"]["id"],
        "reward": reward,
    }


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "mala"}, {"X-API-Key": ADMIN}])
def test_401(headers):
    _, client = setup()
    r = client.post("/v1/feedback", json={"trace_id": "x", "util": True}, headers=headers)
    assert r.status_code == 401


def test_404():
    _, client = setup()
    r = client.post("/v1/feedback", json={"trace_id": "no-existe", "util": True}, headers=HEADERS)
    assert r.status_code == 404
    assert r.json()["error"]["codigo"] == "analisis_no_encontrado"


async def test_409_duplicado():
    container, client = setup()
    body = {"trace_id": (await analyze(container, client))["trace_id"], "util": True}
    assert client.post("/v1/feedback", json=body, headers=HEADERS).status_code == 200
    r = client.post("/v1/feedback", json=body, headers=HEADERS)
    assert r.status_code == 409 and r.json()["error"]["codigo"] == "feedback_duplicado"


async def test_409_en_crisis_no_hay_estrategia_que_calificar():
    container, client = setup()
    result = await analyze(container, client, "quiero morirme")
    r = client.post("/v1/feedback", json={"trace_id": result["trace_id"], "util": True}, headers=HEADERS)
    assert r.status_code == 409 and r.json()["error"]["codigo"] == "feedback_no_aplicable"


@pytest.mark.parametrize(
    "body",
    [
        {"util": True},
        {"trace_id": "x"},
        {"trace_id": "x", "util": 0},
        {"trace_id": "x", "util": 6},
        {"trace_id": "x", "util": "5"},
        {"trace_id": "x", "util": 2.5},
        {"trace_id": "x", "util": True, "comentario": "a" * 1001},
        {"trace_id": "x", "util": True, "sobra": 1},
    ],
)
def test_422(body):
    _, client = setup()
    assert client.post("/v1/feedback", json=body, headers=HEADERS).status_code == 422


@pytest.mark.parametrize(("store", "expected"), [(True, COMMENT), (False, None)])
async def test_respeta_store_user_text(store, expected):
    container, client = setup(store_user_text=store)
    trace_id = (await analyze(container, client))["trace_id"]
    body = {"trace_id": trace_id, "util": True, "comentario": COMMENT}
    assert client.post("/v1/feedback", json=body, headers=HEADERS).status_code == 200
    saved = container.register_feedback._feedback.items[trace_id]
    assert saved.comentario == expected
