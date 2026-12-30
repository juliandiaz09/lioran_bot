"""Ingesta del contenido del RAG: `python -m chatbot.scripts.ingest [--dir content]`.

Idempotente por (fuente, version). Con `APP_ENV=prod` los documentos PENDIENTE no se ingieren.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from chatbot.adapters.outbound.content.markdown_loader import ContentError, load_content
from chatbot.application.dto import IngestCommand
from chatbot.application.errors import IngestError
from chatbot.config.container import build_container
from chatbot.config.settings import Settings, get_settings


async def run(directory: str, settings: Settings) -> int:
    if settings.retriever_backend == "memory":
        print(
            "RETRIEVER_BACKEND=memory: lo ingerido se perdería al terminar. Usa RETRIEVER_BACKEND=pgvector.",
            file=sys.stderr,
        )
        return 2
    container = build_container(settings)
    try:
        assert container.catalog is not None
        strategy_ids = {s.id for s in await container.catalog.list_all()}
        documents = load_content(directory, strategy_ids=strategy_ids)
        result = await container.ingest_documents.execute(IngestCommand(documents))
    except (ContentError, IngestError) as exc:
        print(f"Error de ingesta: {exc}", file=sys.stderr)
        return 1
    finally:
        await container.close()
    print(
        f"Ingeridos: {len(result.ingested)} · ya existentes: {len(result.skipped)} · "
        f"pendientes no ingeridos: {len(result.rejected_pending)} · fragmentos: {result.total_chunks}"
    )
    for key in result.rejected_pending:
        print(f"  PENDIENTE (no ingerido en prod): {key}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingiere el contenido versionado del RAG.")
    parser.add_argument("--dir", default="content", help="carpeta con los documentos .md")
    args = parser.parse_args(argv)
    return asyncio.run(run(args.dir, get_settings()))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
