from pathlib import Path

from chatbot.adapters.outbound.memory.knowledge import InMemoryKnowledgeBase
from chatbot.application.dto import IngestCommand, RetrievalQuery
from chatbot.config.settings import Settings
from chatbot.domain.models import Emotion
from chatbot.scripts import ingest

ROOT = Path(__file__).resolve().parents[3]


async def test_con_backend_en_memoria_no_finge_ingerir(capsys):
    assert await ingest.run("content", Settings(_env_file=None)) == 2
    assert "pgvector" in capsys.readouterr().err


async def test_los_pendientes_sin_texto_no_ocupan_cupo_y_las_siete_emociones_recuperan():
    from chatbot.adapters.outbound.content.markdown_loader import load_content
    from chatbot.adapters.outbound.memory.seed import seed_strategies
    from chatbot.adapters.outbound.rag.chunker import ParagraphChunker
    from chatbot.adapters.outbound.rag.embedder import HashEmbedder
    from chatbot.application.use_cases import IngestDocuments

    store = InMemoryKnowledgeBase()
    docs = load_content(ROOT / "content", strategy_ids={s.id for s in seed_strategies()})
    use_case = IngestDocuments(chunker=ParagraphChunker(), embedder=HashEmbedder(), store=store)
    await use_case.execute(IngestCommand(docs))
    for emotion in Emotion:
        chunks = await store.retrieve(RetrievalQuery("x", emotion, None, 1))
        assert chunks and "PENDIENTE" not in chunks[0].texto
