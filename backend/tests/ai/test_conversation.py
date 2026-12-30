import asyncio
from types import SimpleNamespace

import pytest

from app.ai.conversation import ReactionLine, acceptable
from app.ai.coordinator import AICoordinator
from app.ai.reasoning.runtime import ReasoningRuntime
from app.engine.phases import Phase
from app.engine.state import ChatChannel, ChatMessage
from tests.ai.test_v3_coordinator import AI_IDS, InsistentProvider
from tests.conftest import make_controller


class Player(InsistentProvider):
    model = "standard"
    reactions = 0

    async def generate_structured(self, **kwargs):
        if kwargs["response_schema"] is ReactionLine:
            assert "非公開テスト" not in str(kwargs)
            self.reactions += 1
            return ReactionLine(public_message=f"そこ気になるね{self.reactions}")
        return await super().generate_structured(**kwargs)


@pytest.mark.asyncio
async def test_reactive_round():
    controller = make_controller(seed=4)
    state = controller.state
    state.phase = Phase.DISCUSSION
    state.day = 1
    state.chat_log.append(ChatMessage("private", "p1", "非公開テスト", ChatChannel.WOLF, 1))
    runtime = ReasoningRuntime(state, AI_IDS, seed=4)
    runtime.refresh(state)
    provider = Player("p3", message="発言を見ていこう")
    coordinator = AICoordinator(
        state, AI_IDS, provider, seed=4, reasoning=runtime, model_decides=True
    )
    session = SimpleNamespace(
        controller=controller, discussion_lock=asyncio.Lock(), discussion_round=None
    )
    await coordinator.run_discussion_round(session)
    assert session.discussion_round.complete
    assert 25 < provider.reactions <= 98
    posts = [m for m in state.chat_log if m.channel == ChatChannel.PUBLIC]
    assert 80 <= len(posts) <= 115
    by_id = {m.message_id: m for m in posts}
    for m in posts:
        if m.content.startswith("そこ気"):
            assert by_id[m.reply_to].author_id != m.author_id
    assert not acceptable("占い師CO", state)
    assert not acceptable(posts[-1].content, state)
    assert session.discussion_round.speech_counts
