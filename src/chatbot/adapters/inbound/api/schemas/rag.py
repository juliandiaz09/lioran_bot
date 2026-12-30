"""Esquemas de `POST /v1/rag/documents`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from chatbot.application.dto import (
    CatalogDocument,
    DocumentStatus,
    DocumentType,
    IngestCommand,
    IngestResult,
)
from chatbot.domain.models import Emotion

EmotionName = Literal["alegria", "tristeza", "miedo", "ira", "asco", "sorpresa", "neutral"]


class DocumentIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    titulo: str = Field(min_length=1, max_length=200)
    texto: str = Field(min_length=1, max_length=20_000)
    tipo: Literal["tecnica", "psicoeducacion", "institucional"]
    fuente: str = Field(min_length=1, max_length=128)
    version: str = Field(min_length=1, max_length=64)
    emociones_objetivo: list[EmotionName] = Field(default_factory=list)
    estrategia_id: str | None = Field(default=None, max_length=128)
    #: Sin declarar se asume PENDIENTE: nada llega a producción sin aprobación explícita.
    estado: Literal["PENDIENTE", "APROBADO"] = "PENDIENTE"

    def to_document(self) -> CatalogDocument:
        return CatalogDocument(
            titulo=self.titulo,
            texto=self.texto,
            tipo=DocumentType(self.tipo),
            fuente=self.fuente,
            version=self.version,
            emociones_objetivo=frozenset(Emotion(e) for e in self.emociones_objetivo),
            estrategia_id=self.estrategia_id,
            estado=DocumentStatus(self.estado),
        )


class IngestIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    documentos: list[DocumentIn] = Field(min_length=1, max_length=100)

    def to_command(self) -> IngestCommand:
        return IngestCommand(tuple(d.to_document() for d in self.documentos))


class IngestOut(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    ingeridos: list[str]
    omitidos: list[str]
    pendientes_no_ingeridos: list[str]
    fragmentos: int

    @classmethod
    def from_result(cls, result: IngestResult) -> IngestOut:
        return cls(
            ingeridos=list(result.ingested),
            omitidos=list(result.skipped),
            pendientes_no_ingeridos=list(result.rejected_pending),
            fragmentos=result.total_chunks,
        )
