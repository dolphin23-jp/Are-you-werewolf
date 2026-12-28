from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from app.ai.provider.base import Message
from app.ai.provider.budget import BudgetExceeded
from app.ai.provider.factory import LLMProviderConfigError, build_llm_provider
from app.api.routes_game import build_session_provider
from app.config import Settings
from app.main import _llm_model, _refuse_open_paid_server


class Vote(BaseModel):
    target: int


def test_openai_requires_credentials():
    settings = Settings(
        werewolf_llm_provider="openai",
        openai_api_key=" ",
        werewolf_access_password="",
        werewolf_allow_open_access=False,
    )
    with pytest.raises(LLMProviderConfigError, match="OPENAI_API_KEY"):
        build_llm_provider(settings)
    with pytest.raises(RuntimeError, match="openai"):
        _refuse_open_paid_server(settings)


@pytest.mark.asyncio
async def test_openai_vote_and_budget(monkeypatch):
    settings = Settings(
        werewolf_llm_provider="openai", openai_api_key="test", werewolf_openai_model="gpt-4.1-mini"
    )
    provider, _, budget = build_session_provider(settings, seed=1)
    assert _llm_model(settings) == "gpt-4.1-mini"
    client = provider.inner._client
    assert str(client.base_url) == "https://api.openai.com/v1/"
    create = AsyncMock(
        return_value=ChatCompletion.model_validate(
            {
                "id": "test",
                "created": 1,
                "model": "gpt-4.1-mini",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"target":3}'},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            }
        )
    )
    monkeypatch.setattr(client.chat.completions, "create", create)

    async def vote():
        return await provider.generate_structured(
            system="投票", messages=[Message("user", "誰？")], response_schema=Vote
        )

    assert await vote() == Vote(target=3)
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == "gpt-4.1-mini"
    assert kwargs["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert budget.estimated_cost == pytest.approx(0.000056)
    budget.max_estimated_cost = 0.00006
    with pytest.raises(BudgetExceeded):
        await vote()
    create.assert_awaited_once()


@pytest.mark.asyncio
async def test_standard_shared_budget_and_routing(monkeypatch):
    import asyncio

    from app.ai.call_context import calling_as
    from app.ai.provider.standard import route
    from app.ai.schemas import DiscussionOutput, NightActionOutput, VoteOutput, WolfChatOutput

    settings = Settings(werewolf_llm_provider="openai", openai_api_key="test")
    provider, metrics, budget = build_session_provider(settings, seed=1)
    assert _llm_model(settings) == "standard"
    assert route(VoteOutput) == route(NightActionOutput) == ("gpt-6.1-terra", "low")
    assert route(WolfChatOutput) == ("gpt-6.1-terra", "medium")
    assert route(DiscussionOutput) == ("gpt-6-luna", "none")

    async def complete(**kwargs):
        await asyncio.sleep(0)
        assert "temperature" not in kwargs
        return ChatCompletion.model_validate(
            {
                "id": "test",
                "created": 1,
                "model": kwargs["model"],
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"target":3}'},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            }
        )

    create = AsyncMock(side_effect=complete)
    monkeypatch.setattr(provider.inner._client.chat.completions, "create", create)

    async def turn(task):
        with calling_as(task=task), calling_as(seat_id=task):
            return await provider.generate_structured(
                system="人狼", messages=[Message("user", "誰？")], response_schema=Vote
            )

    tasks = ["speech", "answer", "analysis", "endgame"]
    assert await asyncio.gather(*(turn(task) for task in tasks)) == [Vote(target=3)] * 4
    assert {(r.seat_id, r.requested_model, r.effort) for r in metrics.records} == {
        ("speech", "gpt-6-luna", "none"),
        ("answer", "gpt-6-luna", "low"),
        ("analysis", "gpt-6.1-terra", "low"),
        ("endgame", "gpt-6.2-sol", "medium"),
    }
    assert budget.estimated_cost == pytest.approx(0.00048)
    assert budget.reserved_cost == pytest.approx(0)
    assert budget.used_requests == 4
    budget.max_estimated_cost = 0.0005
    with pytest.raises(BudgetExceeded):
        await turn("endgame")
    assert create.await_count == 4


@pytest.mark.asyncio
async def test_out_of_credits_stops_without_retries_or_phantom_cost(monkeypatch):
    import httpx
    from openai import RateLimitError

    settings = Settings(werewolf_llm_provider="openai", openai_api_key="test")
    provider, _, budget = build_session_provider(settings, seed=1)
    exc = RateLimitError(
        "You have no credits remaining.",
        response=httpx.Response(
            429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        ),
        body={"code": "insufficient_quota"},
    )
    create = AsyncMock(side_effect=exc)
    monkeypatch.setattr(provider.inner._client.chat.completions, "create", create)
    with pytest.raises(BudgetExceeded, match="credits"):
        await provider.generate_structured(
            system="test", messages=[Message("user", "test")], response_schema=Vote
        )
    create.assert_awaited_once()
    assert budget.used_requests == 1
    assert budget.reserved_cost == 0
    assert budget.estimated_cost == 0
