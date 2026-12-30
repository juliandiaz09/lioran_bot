import pytest
from fastapi.testclient import TestClient

from chatbot.adapters.inbound.api.main import create_app
from chatbot.config.settings import Settings

ADMIN, SERVICE = "llave-admin", "llave-servicio"
URL = "/v1/rag/documents"


def doc(**changes):
    base = {
        "titulo": "T",
        "texto": "respira despacio",
        "tipo": "psicoeducacion",
        "fuente": "f1",
        "version": "v1",
        "emociones_objetivo": ["miedo"],
    }
    return {**base, **changes}


def client(env="test"):
    settings = Settings(_env_file=None, app_env=env, admin_api_key=ADMIN, service_api_key=SERVICE)
    return TestClient(create_app(settings))


def post(c, *docs, key=ADMIN):
    return c.post(URL, json={"documentos": list(docs)}, headers={"X-API-Key": key} if key else {})


def test_ingiere_y_es_idempotente():
    with client() as c:
        first, second = post(c, doc()), post(c, doc())
    assert first.status_code == 200
    assert first.json() == {
        "ingeridos": ["f1@v1"],
        "omitidos": [],
        "pendientes_no_ingeridos": [],
        "fragmentos": 1,
    }
    assert second.json()["omitidos"] == ["f1@v1"]


@pytest.mark.parametrize("key", [None, "mala", SERVICE])
def test_exige_la_llave_de_administrador(key):
    with client() as c:
        assert post(c, doc(), key=key).status_code == 401


def test_en_prod_no_ingiere_pendientes_ni_por_omision():
    with client("prod") as c:
        r = post(c, doc(), doc(fuente="f2", estado="PENDIENTE"), doc(fuente="f3", estado="APROBADO"))
    assert r.json()["pendientes_no_ingeridos"] == ["f1@v1", "f2@v1"]
    assert r.json()["ingeridos"] == ["f3@v1"]


@pytest.mark.parametrize(
    "docs",
    [
        [],
        [doc(tipo="otro")],
        [doc(emociones_objetivo=["panico"])],
        [doc(sobra=1)],
        [doc(texto="   ")],
        [doc(estado="APROBADO", texto="PENDIENTE: falta")],
        [doc(), doc(version="v2")],
    ],
)
def test_422(docs):
    with client() as c:
        assert post(c, *docs).status_code == 422
