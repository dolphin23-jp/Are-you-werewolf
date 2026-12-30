"""OpenAI standard mode. Route by game metadata, never by player-written text."""

import asyncio

from openai import AsyncOpenAI

from app.ai.call_context import current_call_context
from app.ai.metrics import MetricsCollector
from app.ai.provider.base import Message, SchemaT
from app.ai.provider.budget import EvaluationBudget
from app.ai.provider.luna_openai import LunaOpenAIProvider
from app.ai.schemas import NightActionOutput, SummaryOutput, VoteOutput, WolfChatOutput

# Standard short-context USD per million tokens (input, output).
PRICES = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.2-sol": (2.00, 10.00),
}


def route(schema: type[SchemaT]) -> tuple[str, str]:
    task = current_call_context().task
    if task == "endgame":
        return "gpt-6.2-sol", "medium"
    if schema is WolfChatOutput:
        return "gpt-6.1-terra", "medium"
    if task == "analysis" or schema in (VoteOutput, NightActionOutput, SummaryOutput):
        return "gpt-6.1-terra", "low"
    return "gpt-6-luna", "low" if task == "answer" else "none"


class StandardProvider:
    model = "standard"

    def __init__(self, api_key: str, metrics: MetricsCollector | None = None):
        self._metrics = metrics
        self._client = AsyncOpenAI(
            api_key=api_key, base_url="https://api.openai.com/v1", timeout=60, max_retries=0
        )
        self._limit = asyncio.Semaphore(6)
        self._budget: EvaluationBudget | None = None
        self._providers: dict[tuple[str, str], LunaOpenAIProvider] = {}

    def set_request_budget(self, budget: EvaluationBudget) -> None:
        self._budget = budget
        for provider in self._providers.values():
            provider.set_request_budget(budget)

    async def generate_structured(
        self,
        *,
        system: str,
        messages: list[Message],
        response_schema: type[SchemaT],
        max_tokens: int = 800,
        temperature: float = 0.9,
    ) -> SchemaT | None:
        key = route(response_schema)
        model, effort = key
        if key not in self._providers:
            provider = LunaOpenAIProvider(
                api_key=self._client.api_key,
                base_url=str(self._client.base_url).rstrip("/"),
                model=model,
                reasoning_effort=effort,
                metrics=self._metrics,
                client=self._client,
                rates=PRICES[model],
            )
            if self._budget is not None:
                provider.set_request_budget(self._budget)
            self._providers[key] = provider
        # Separate adaptive token overhead and schema negotiation per model/effort.
        floor = {"none": 0, "low": 2048, "medium": 4096}[effort]
        async with self._limit:
            return await self._providers[key].generate_structured(
                system=system,
                messages=messages,
                response_schema=response_schema,
                max_tokens=max(max_tokens, floor),
                temperature=temperature,
            )
