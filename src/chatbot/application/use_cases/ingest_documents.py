"""Ingesta de documentos del catálogo al RAG. Idempotente por (fuente, version)."""

from __future__ import annotations

import logging

from chatbot.application.dto import CatalogDocument, DocumentStatus, IngestCommand, IngestResult
from chatbot.application.errors import IngestError
from chatbot.application.ports.outbound import ChunkerPort, DocumentStorePort, EmbedderPort

logger = logging.getLogger(__name__)


class IngestDocuments:
    def __init__(
        self,
        *,
        chunker: ChunkerPort,
        embedder: EmbedderPort,
        store: DocumentStorePort,
        allow_pending: bool = True,
    ):
        self._allow_pending = allow_pending
        self._chunker = chunker
        self._embedder = embedder
        self._store = store

    async def execute(self, command: IngestCommand) -> IngestResult:
        if not command.documents:
            raise IngestError("No se recibieron documentos")
        for doc in command.documents:  # validar todo antes de escribir nada
            self._validate(doc)
        fuentes = [doc.fuente for doc in command.documents]
        if len(set(fuentes)) != len(fuentes):  # `save` reemplaza por fuente: se pisarían
            raise IngestError("Hay dos documentos con la misma 'fuente'")

        ingested: list[str] = []
        skipped: list[str] = []
        rejected: list[str] = []
        total_chunks = 0
        for doc in command.documents:
            key = f"{doc.fuente}@{doc.version}"
            if doc.estado is DocumentStatus.PENDIENTE and not self._allow_pending:
                rejected.append(key)
                continue
            if await self._store.exists(doc.fuente, doc.version):
                skipped.append(key)
                continue
            chunks = self._chunker.split(doc.texto)
            if not chunks:
                raise IngestError(f"El documento {key} no produjo fragmentos")
            embeddings = await self._embedder.embed(chunks)
            if len(embeddings) != len(chunks):
                raise IngestError(f"Embeddings inconsistentes para {key}")
            await self._store.save(doc, chunks, embeddings)
            ingested.append(key)
            total_chunks += len(chunks)
        logger.info(
            "ingesta_completada",
            extra={
                "ingeridos": len(ingested),
                "omitidos": len(skipped),
                "pendientes": len(rejected),
                "fragmentos": total_chunks,
            },
        )
        return IngestResult(tuple(ingested), tuple(skipped), total_chunks, tuple(rejected))

    @staticmethod
    def _validate(doc: CatalogDocument) -> None:
        for campo, valor in (
            ("titulo", doc.titulo),
            ("texto", doc.texto),
            ("fuente", doc.fuente),
            ("version", doc.version),
        ):
            if not valor.strip():
                raise IngestError(f"El campo '{campo}' no puede estar vacío")
        if doc.estado is DocumentStatus.APROBADO and ("PENDIENTE" in doc.texto or "[[" in doc.texto):
            raise IngestError(f"El documento {doc.fuente} está APROBADO pero tiene texto sin completar")
