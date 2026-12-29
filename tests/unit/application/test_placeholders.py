"""A5: ningún marcador sin reemplazar ni contenido pendiente llega al estudiante."""

import pytest

from chatbot.adapters.outbound.llm.prompt_loader import PromptLoader
from chatbot.adapters.outbound.memory.seed import seed_documents
from chatbot.adapters.outbound.rag.chunker import ParagraphChunker
from chatbot.adapters.outbound.rag.embedder import HashEmbedder
from chatbot.adapters.outbound.validation.response_validator import RuleBasedResponseValidator
from chatbot.application.dto import CatalogDocument, DocumentType, IngestCommand
from chatbot.application.use_cases import IngestDocuments
from chatbot.domain.models import RiskLevel
from helpers import RAIZ, TEMPLATES, TEXTO_CRISIS, command, make_harness


@pytest.mark.parametrize("marcador", ["[[TELEFONO_BIENESTAR]]", "[[otro]]", "[["])
def test_el_validador_rechaza_marcadores(marcador: str) -> None:
    v = RuleBasedResponseValidator().validate(f"Llama a {marcador}. ¿Te sirvió?", [], RiskLevel.NONE)
    assert not v.ok and any("marcador" in r for r in v.razones)


def test_el_prompt_ya_no_pide_marcadores() -> None:
    texto = (RAIZ / "prompts" / "generate_response.md").read_text(encoding="utf-8")
    assert "[[" not in texto and 'version: "1.1.0"' in texto
    assert PromptLoader(RAIZ / "prompts") is not None


@pytest.mark.parametrize("texto", ["Bienestar: [[TELEFONO_BIENESTAR]]", "Bienestar. [PENDIENTE: contactos]"])
async def test_la_crisis_descarta_informacion_institucional_incompleta(texto: str) -> None:
    h = await make_harness(seed_kb=False)
    doc = CatalogDocument("Bienestar", texto, DocumentType.INSTITUCIONAL, "inst-x", "v1")
    await IngestDocuments(chunker=ParagraphChunker(), embedder=HashEmbedder(), store=h.kb).execute(
        IngestCommand((doc,))
    )
    r = await h.use_case.execute(command(TEXTO_CRISIS))
    assert r.es_crisis and r.respuesta == TEMPLATES.render_crisis([]) and r.fuentes == ()


async def test_la_crisis_con_el_seed_usa_el_texto_de_respaldo() -> None:
    h = await make_harness(seed_kb=False)
    await IngestDocuments(chunker=ParagraphChunker(), embedder=HashEmbedder(), store=h.kb).execute(
        IngestCommand(tuple(seed_documents()))
    )
    r = await h.use_case.execute(command(TEXTO_CRISIS))
    assert TEMPLATES.crisis_sin_contactos in r.respuesta and "pendiente" not in r.respuesta.lower()
