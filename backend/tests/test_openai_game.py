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
    settings = Settings(werewolf_llm_provider="openai", openai_api_key="test")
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
