"""`POST /v1/rag/documents`: ingesta de documentos (protegido con la llave de administrador)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from chatbot.adapters.inbound.api.dependencies import ContainerDep, require_admin_key
from chatbot.adapters.inbound.api.schemas.rag import IngestIn, IngestOut

router = APIRouter(prefix="/v1/rag", tags=["rag"], dependencies=[Depends(require_admin_key)])


@router.post("/documents", response_model=IngestOut)
async def ingest_documents(body: IngestIn, container: ContainerDep) -> IngestOut:
    return IngestOut.from_result(await container.ingest_documents.execute(body.to_command()))
