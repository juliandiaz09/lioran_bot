"""`POST /v1/feedback`: retroalimentación sobre la estrategia sugerida (llave de servicio)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from chatbot.adapters.inbound.api.dependencies import ContainerDep, require_service_key
from chatbot.adapters.inbound.api.schemas.feedback import FeedbackIn, FeedbackOut

router = APIRouter(prefix="/v1", tags=["retroalimentación"], dependencies=[Depends(require_service_key)])


@router.post("/feedback", response_model=FeedbackOut)
async def register_feedback(body: FeedbackIn, container: ContainerDep) -> FeedbackOut:
    return FeedbackOut.from_result(await container.register_feedback.execute(body.to_command()))
