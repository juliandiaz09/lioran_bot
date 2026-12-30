import pytest

from chatbot.adapters.outbound.memory.repositories import InMemoryFeedbackRepository
from chatbot.adapters.outbound.memory.selector import RuleBasedSelector
from chatbot.application.dto import FeedbackCommand
from chatbot.application.errors import DuplicateFeedback
from chatbot.application.use_cases import RegisterFeedback
from helpers import command, make_harness


class Racing(InMemoryFeedbackRepository):
    """Otra petición guarda entre `exists` y `save`: la base rechaza la segunda."""

    def __init__(self, *, other_won: bool) -> None:
        super().__init__()
        self.other_won = other_won

    async def save(self, trace_id, feedback):
        if self.other_won:
            self.items[trace_id] = feedback
        raise RuntimeError("fallo al guardar")


@pytest.mark.parametrize(("other_won", "error"), [(True, DuplicateFeedback), (False, RuntimeError)])
async def test_carrera_entre_dos_retroalimentaciones(other_won, error):
    h = await make_harness()
    await h.use_case.execute(command("tengo mucho miedo por el parcial", trace="t1"))
    use_case = RegisterFeedback(
        conversations=h.repo,
        feedback=Racing(other_won=other_won),
        selector=RuleBasedSelector(),
    )
    with pytest.raises(error):
        await use_case.execute(FeedbackCommand("t1", True))
