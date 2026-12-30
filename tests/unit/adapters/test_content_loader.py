from pathlib import Path

import pytest

from chatbot.adapters.outbound.content.markdown_loader import ContentError, load_content
from chatbot.adapters.outbound.memory.seed import seed_documents, seed_strategies
from chatbot.application.dto import DocumentStatus, DocumentType
from chatbot.domain.models import Emotion

ROOT = Path(__file__).resolve().parents[3]
IDS = {s.id for s in seed_strategies()}
VALID = {
    "titulo": "T",
    "tipo": "psicoeducacion",
    "fuente": "f",
    "version": '"v1"',
    "emociones_objetivo": "[miedo]",
    "estrategia_id": "null",
    "estado": "PENDIENTE",
}


def write(directory, body="texto", **changes):
    header = {**VALID, **changes}
    lines = "\n".join(f"{k}: {v}" for k, v in header.items() if v is not None)
    (directory / "doc.md").write_text(f"---\n{lines}\n---\n{body}\n", encoding="utf-8")


def test_el_contenido_del_repositorio_es_valido_y_esta_sin_aprobar():
    docs = load_content(ROOT / "content", strategy_ids=IDS)
    assert len({d.fuente for d in docs}) == len(docs) == 18
    assert all(d.estado is DocumentStatus.PENDIENTE for d in docs)
    psico = {e for d in docs if d.fuente.startswith("psi-emocion-") for e in d.emociones_objetivo}
    assert psico == set(Emotion)


def test_las_tecnicas_coinciden_con_el_seed():
    docs = {d.fuente: d for d in load_content(ROOT / "content", strategy_ids=IDS)}
    for seed in seed_documents():
        if seed.tipo is DocumentType.TECNICA:
            assert docs[seed.fuente] == seed


def test_lee_un_documento_valido(tmp_path):
    write(tmp_path)
    (doc,) = load_content(tmp_path, strategy_ids=IDS)
    assert (doc.texto, doc.version, doc.emociones_objetivo) == ("texto", "v1", {Emotion.MIEDO})


@pytest.mark.parametrize(
    "changes",
    [
        {"estado": None},
        {"estado": "listo"},
        {"tipo": "otro"},
        {"version": "1"},
        {"titulo": '""'},
        {"emociones_objetivo": "miedo"},
        {"emociones_objetivo": "[panico]"},
        {"emociones_objetivo": "[]"},
        {"tipo": "tecnica", "estrategia_id": "no_existe"},
        {"tipo": "tecnica"},
        {"estrategia_id": "respiracion_4_6"},
        {"extra": "1"},
    ],
)
def test_rechaza_cabeceras_invalidas(tmp_path, changes):
    write(tmp_path, **changes)
    with pytest.raises(ContentError):
        load_content(tmp_path, strategy_ids=IDS)


@pytest.mark.parametrize("raw", ["sin cabecera", "---\ntitulo: T\n", "---\n: [\n---\nx", "---\n- a\n---\nx"])
def test_rechaza_archivos_mal_formados(tmp_path, raw):
    (tmp_path / "doc.md").write_text(raw, encoding="utf-8")
    with pytest.raises(ContentError):
        load_content(tmp_path, strategy_ids=IDS)


def test_rechaza_cuerpo_vacio_carpeta_vacia_o_inexistente(tmp_path):
    for directory in (tmp_path, tmp_path / "no"):
        with pytest.raises(ContentError):
            load_content(directory, strategy_ids=IDS)
    write(tmp_path, body="")
    with pytest.raises(ContentError):
        load_content(tmp_path, strategy_ids=IDS)
