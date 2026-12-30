"""`CrisisEventPort` que guarda el evento y avisa por webhook (n8n / Bienestar).

- Primero guarda (con el repositorio que envuelve); después avisa. Si guardar falla, el aviso sale igual.
- El aviso va en segundo plano: nunca demora ni rompe la respuesta al estudiante.
- El cuerpo NUNCA lleva texto del usuario. La URL no se registra en logs (puede traer un token).
- Si todos los intentos fallan queda el evento guardado y un log ERROR. No hay reenvío automático.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

from chatbot.application.dto import CrisisEvent
from chatbot.application.ports.outbound import CrisisEventPort

logger = logging.getLogger(__name__)


def webhook_payload(event: CrisisEvent) -> dict[str, object]:
    return {
        "trace_id": event.trace_id,  # sirve para descartar avisos repetidos
        "conversation_id": event.conversation_id,
        "user_ref": event.user_ref,
        "categorias": list(event.categorias),
        "fuente_riesgo": event.fuente_riesgo,
        "timestamp": event.timestamp.isoformat(),
    }


class WebhookCrisisNotifier:
    def __init__(
        self,
        store: CrisisEventPort,
        url: str,
        *,
        timeout_s: float = 5.0,
        attempts: int = 3,
        backoff_s: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not url.startswith(("http://", "https://")):
            raise ValueError("CRISIS_WEBHOOK_URL debe empezar por http:// o https://")
        self._store = store
        self._url = url
        self._attempts = attempts
        self._backoff = backoff_s
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._pending: set[asyncio.Task[None]] = set()
        # httpx registra en INFO la URL completa de cada petición.
        logging.getLogger("httpx").setLevel(logging.WARNING)

    async def register(self, event: CrisisEvent) -> None:
        try:
            await self._store.register(event)
        finally:  # también si la BD falla o el caso de uso cancela por tiempo límite
            task = asyncio.create_task(self._send(event))
            self._pending.add(task)
            task.add_done_callback(self._pending.discard)

    async def drain(self) -> None:
        """Espera los avisos en curso."""
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)

    async def aclose(self) -> None:
        await self.drain()
        await self._client.aclose()

    async def _send(self, event: CrisisEvent) -> None:
        error = ""
        for attempt in range(self._attempts):
            if attempt:
                await asyncio.sleep(self._backoff * 2 ** (attempt - 1))
            try:
                response = await self._client.post(self._url, json=webhook_payload(event))
                if response.is_success:
                    logger.info("webhook_crisis_enviado", extra={"trace_id": event.trace_id})
                    return
                error = f"HTTP {response.status_code}"
            except Exception as exc:  # solo el tipo: el mensaje podría incluir la URL
                error = type(exc).__name__
        logger.error("webhook_crisis_fallido", extra={"trace_id": event.trace_id, "error": error})
