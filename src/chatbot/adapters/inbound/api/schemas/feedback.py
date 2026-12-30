"""Esquemas de `POST /v1/feedback`."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from chatbot.application.dto import FeedbackCommand, FeedbackResult
from chatbot.domain.models.feedback import MAX_COMMENT_LEN


class FeedbackIn(BaseModel):
    """`util`: booleano, o entero de 1 a 5. Estricto: no convierte textos ni decimales."""

    model_config = ConfigDict(extra="forbid", strict=True)

    trace_id: str = Field(min_length=1, max_length=128)
    util: bool | Annotated[int, Field(ge=1, le=5)]
    comentario: str | None = Field(default=None, max_length=MAX_COMMENT_LEN)

    def to_command(self) -> FeedbackCommand:
        return FeedbackCommand(self.trace_id, self.util, self.comentario)


class FeedbackOut(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    trace_id: str
    strategy_id: str
    reward: float

    @classmethod
    def from_result(cls, result: FeedbackResult) -> FeedbackOut:
        return cls(trace_id=result.trace_id, strategy_id=result.strategy_id, reward=result.reward)
