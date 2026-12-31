"""REST routes for game session lifecycle and player actions.

Every mutating action accepts an optional `player_id` query parameter,
defaulting to the session's human player. This lets a single human-vs-AI
game be driven purely via curl/Swagger during development (by explicitly
passing each of the 17 player_ids) even before any AI is wired up (M2), and
is also how the AI coordinator (M3+) or a debug UI could act on behalf of
any seat if ever needed. In normal frontend use the field is simply omitted.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.ai.coordinator import AICoordinator
from app.ai.engine_mode import build_reasoning_runtime, model_decides
from app.ai.metrics import MetricsCollector
from app.ai.provider.base import LLMProvider
from app.ai.provider.budget import BudgetedProvider, EvaluationBudget
from app.ai.provider.factory import LLMProviderConfigError, build_llm_provider
from app.ai.reasoning import PublicFactLedger
from app.ai.reasoning.claims import build_claim_drafts, register_claim_drafts
from app.ai.schemas import DiscussionOutput
from app.api import orchestrator
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    CoRequest,
    CreateGameRequest,
    CreateGameResponse,
    DiscussionControlRequest,
    NightActionRequest,
    OkResponse,
    VoteRequest,
)
from app.api.ws_hub import SessionWSHub
from app.config import Settings, get_settings
from app.engine.game import GameController, GameError, PlayerSpec
from app.engine.phases import Phase
from app.eval.transcript import TranscriptRecorder
from app.sessions.models import GameSession
from app.sessions.store import get_session_store

router = APIRouter(prefix="/api/games", tags=["games"])

AI_NAME_POOL = [
    "アカリ",
    "ハルト",
    "ユイ",
    "ソウタ",
    "ミオ",
    "レン",
    "サクラ",
    "カイト",
    "ノゾミ",
    "リク",
    "ツムギ",
    "ダイキ",
    "ホノカ",
    "シオン",
    "アオイ",
    "ケント",
]

# Backstop on HTTP requests for one human-play session. On anthropic the
# dollar cap (`WEREWOLF_SESSION_MAX_COST_USD`) is the real limit and this only
# stops a runaway loop that makes many cheap calls; on luna, which has no
# prices to hold a dollar cap against, it is the only limit. The live v3 game
# on record made 197 logical calls (backend/artifacts/live-v3-luna-run11), so
# this sits more than an order of magnitude above a real game.
SESSION_MAX_REQUESTS = 5000


def _new_session_id() -> str:
    return uuid.uuid4().hex[:12]


def _get_session(session_id: str) -> GameSession:
    session = get_session_store().get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="game not found")
    session.touch()
    return session


def _resolve_player_id(session: GameSession, player_id: str | None) -> str:
    return player_id or session.human_id


def build_session_provider(
    settings: Settings, *, seed: int | None
) -> tuple[LLMProvider, MetricsCollector, EvaluationBudget | None]:
    """The provider one game's AI seats talk through, with its own accounting.

    Every session gets its own `MetricsCollector`, so a game's calls, events
    and cost can be read off the session instead of being mixed with other
    games in the process. A paid provider is also wrapped in a per-session
    `EvaluationBudget`: every game started on the server bills the owner's
    account, and without a cap a stuck or looping game would bill without
    limit. Each priced provider reserves each request's worst case against
    the cap before sending it, so the cap holds even with sixteen votes in
    flight.

    `mock` and `scenario` cost nothing and are not capped. The dormant `luna`
    provider bills its key too, but a dollar cap needs prices and nothing
    prices luna's calls, so its sessions are capped by request count alone
    (`SESSION_MAX_REQUESTS`), counted where each HTTP request is sent.
    """
    metrics = MetricsCollector()
    provider = build_llm_provider(settings, seed=seed, metrics=metrics)
    if settings.werewolf_llm_provider == "anthropic" or (
        settings.werewolf_llm_provider == "openai" and settings.werewolf_openai_model == "standard"
    ):
        budget = EvaluationBudget(
            max_requests=SESSION_MAX_REQUESTS,
            max_estimated_cost=settings.werewolf_session_max_cost_usd,
        )
    elif settings.werewolf_llm_provider == "openai":
        # Standard USD per million tokens, conservatively ignoring cache discounts.
        # https://platform.openai.com/docs/pricing
        prices = {"gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00)}
        input_price, output_price = prices[settings.werewolf_openai_model]
        budget = EvaluationBudget(
            max_requests=SESSION_MAX_REQUESTS,
            max_estimated_cost=settings.werewolf_session_max_cost_usd,
            input_price_per_million=input_price,
            output_price_per_million=output_price,
        )
    elif settings.werewolf_llm_provider == "luna":
        budget = EvaluationBudget(max_requests=SESSION_MAX_REQUESTS)
    else:
        return provider, metrics, None
    return BudgetedProvider(provider, budget), metrics, budget


def _session_cost_usd(session: GameSession) -> float | None:
    """Estimated spend so far, or None when the session's provider is not priced.

    A session with a dollar cap that has not settled a request yet has spent
    nothing, so it reads 0.0 rather than "unknown". A session capped by
    request count alone (luna) has no prices, so its spend stays unknown
    rather than reading as free.
    """
    if session.budget is None or session.budget.max_estimated_cost is None:
        return None
    cost = session.budget.estimated_cost
    return round(cost if cost is not None else 0.0, 6)


def _run(fn: object, *args: object, **kwargs: object) -> Any:
    try:
        return fn(*args, **kwargs)  # type: ignore[operator]
    except GameError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("", response_model=CreateGameResponse)
def create_game(req: CreateGameRequest) -> CreateGameResponse:
    settings = get_settings()
    session_id = _new_session_id()
    human_id = "p0"
    specs = [PlayerSpec(player_id=human_id, name=req.human_name, is_human=True)]
    ai_ids: list[str] = []
    for i in range(1, 17):
        pid = f"p{i}"
        ai_ids.append(pid)
        specs.append(PlayerSpec(player_id=pid, name=AI_NAME_POOL[i - 1], is_human=False))

    seed = req.seed if req.seed is not None else settings.werewolf_rng_seed
    try:
        controller = GameController(session_id=session_id, player_specs=specs, seed=seed)
    except GameError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ws_hub = SessionWSHub()
    controller.events.subscribe(ws_hub.on_event)

    try:
        provider, metrics, budget = build_session_provider(settings, seed=seed)
        transcript_recorder = TranscriptRecorder()
        engine = settings.werewolf_reasoning_engine
        reasoning = build_reasoning_runtime(
            engine, controller.state, ai_ids, seed=seed,
            profile_mode=settings.werewolf_decision_profiles,
        )
        coordinator: AICoordinator | None = AICoordinator(
            controller.state,
            ai_ids,
            provider,
            seed=seed,
            recorder=transcript_recorder,
            reasoning=reasoning,
            social_chat=settings.werewolf_social_chat,
            model_decides=model_decides(engine),
            discussion_segment_size=settings.werewolf_discussion_segment_size,
            pacing_scale=(
                0.0
                if settings.werewolf_llm_provider == "mock"
                else settings.werewolf_ai_pacing_scale
            ),
        )
    except LLMProviderConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    session = GameSession(
        session_id=session_id,
        controller=controller,
        human_id=human_id,
        ai_player_ids=ai_ids,
        ws_hub=ws_hub,
        coordinator=coordinator,
        transcript_recorder=transcript_recorder,
        metrics=metrics,
        budget=budget,
    )
    get_session_store().create(session)
    return CreateGameResponse(
        session_id=session_id,
        human_player_id=human_id,
        player_names={s.player_id: s.name for s in specs},
    )


@router.get("/{session_id}/transcript")
def get_transcript(session_id: str) -> dict[str, Any]:
    """Return the complete analysis log, but only after secrets can no longer affect play."""
    session = _get_session(session_id)
    if session.controller.state.phase != Phase.GAME_OVER:
        raise HTTPException(status_code=409, detail="解析用ログはゲーム終了後に取得できます")
    if session.transcript_recorder is None:
        raise HTTPException(status_code=404, detail="このゲームには解析用ログがありません")
    transcript = session.transcript_recorder.finalize(session.controller.get_debug_view())
    return transcript.to_dict()


@router.post("/{session_id}/start", response_model=OkResponse)
async def start_game(session_id: str) -> OkResponse:
    session = _get_session(session_id)
    _run(session.controller.start_game, protect_first_night=session.human_id)
    await orchestrator.after_night_phase_entered(session)
    return OkResponse()


@router.get("/{session_id}/view")
def get_view(session_id: str, player_id: str | None = Query(default=None)) -> dict[str, Any]:
    session = _get_session(session_id)
    viewer = _resolve_player_id(session, player_id)
    view = session.controller.get_player_view(viewer)
    round_state = session.discussion_round
    settings = get_settings()
    awaiting = bool(round_state and round_state.awaiting_human and viewer == session.human_id)
    view["night_resolving"] = session.night_resolving
    view["awaiting_your_speech"] = awaiting
    view["discussion_paused"] = bool(
        session.discussion_paused or session.discussion_pause_requested
    )
    spoken = len(round_state.outputs) if round_state else 0
    view["discussion_progress"] = {
        "spoken": spoken,
        # The scheduler counts every turn it hands out past the budget in the
        # total; the floor keeps "spoken/total" from ever reading 31/29 should
        # a turn slip through uncounted.
        "total": max(round_state.max_total, spoken) if round_state else 0,
    }
    # The countdown and its identifier only mean anything to the seat being waited
    # on, so they follow `awaiting_your_speech` rather than the raw round state.
    view["speech_wait_remaining_seconds"] = 0
    # Identifies one specific wait. The client auto-passes at most once per token,
    # so a wait that lingers at zero cannot turn into a stream of pass requests.
    view["speech_wait_token"] = None
    if awaiting and round_state is not None and round_state.awaiting_since is not None:
        elapsed = (session.paused_reply_at or time.time()) - round_state.awaiting_since
        view["speech_wait_remaining_seconds"] = max(
            0, int(settings.werewolf_discussion_wait_seconds - elapsed + 0.999)
        )
        view["speech_wait_token"] = f"{round_state.day}:{round_state.awaiting_since}"
    # Once the spend cap is hit the AI seats stop acting, and the game cannot
    # progress past whatever they owed. Say so, rather than leave the player
    # waiting on votes that will never come.
    view["ai_budget_exhausted"] = bool(session.ai_budget_exhausted)
    view["ai_cost_usd"] = _session_cost_usd(session)
    return view


@router.get("/{session_id}/debug")
def get_debug(session_id: str) -> dict[str, Any]:
    session = _get_session(session_id)
    return session.controller.get_debug_view()


@router.post("/{session_id}/chat", response_model=ChatResponse)
async def chat(
    session_id: str, req: ChatRequest, player_id: str | None = Query(default=None)
) -> ChatResponse:
    session = _get_session(session_id)
    if session.night_resolving:
        raise HTTPException(status_code=409, detail="夜の処理中は発言できません")
    if session.controller.state.phase == Phase.NIGHT and req.channel == "public":
        raise HTTPException(status_code=400, detail="夜は仲間とのチャットのみ使えます")
    author = _resolve_player_id(session, player_id)
    message_id = _run(
        session.controller.chat,
        author,
        req.content,
        req.channel,
        req.reply_to,
        req.quote,
        req.references,
    )
    if req.channel == "public":
        state = session.controller.state
        if session.coordinator is not None:
            session.coordinator.register_public_claim(
                session.controller,
                author,
                DiscussionOutput(public_message=req.content),
                message_id,
            )
            # Corrections are checked once, in code, for the whole table.
            session.coordinator.note_human_message(state, author, req.content, message_id)
        else:
            # Same conversion the coordinator uses, so a human claim becomes the
            # same kind of event whether or not AI players are in the game.
            drafts = build_claim_drafts(
                DiscussionOutput(public_message=req.content),
                PublicFactLedger(state),
                speaker_id=author,
            )
            _run(register_claim_drafts, session.controller, author, drafts, message_id)
        await orchestrator.after_human_chat(session)
    else:
        await orchestrator.after_human_private_chat(session, req.channel)
    return ChatResponse(message_id=message_id)


@router.post("/{session_id}/vote", response_model=OkResponse)
async def vote(
    session_id: str, req: VoteRequest, player_id: str | None = Query(default=None)
) -> OkResponse:
    session = _get_session(session_id)
    voter = _resolve_player_id(session, player_id)
    _run(session.controller.vote, voter, req.target_id)
    await orchestrator.after_human_vote(session)
    return OkResponse()


def _require_open_night(session: GameSession) -> None:
    # Check before a second tab can overwrite an already committed choice.
    if session.night_resolving:
        raise HTTPException(status_code=409, detail="すでに夜の処理中です")
    if session.controller.state.phase != Phase.NIGHT:
        raise HTTPException(status_code=400, detail="現在は夜ではありません")


async def _finish_ai_night(session: GameSession) -> None:
    await orchestrator.after_human_night_action(session)
    if session.controller.state.phase == Phase.NIGHT and not session.ai_budget_exhausted:
        raise HTTPException(status_code=409, detail="夜の処理に失敗しました。再度お試しください")


@router.post("/{session_id}/night-action", response_model=OkResponse)
async def night_action(
    session_id: str, req: NightActionRequest, player_id: str | None = Query(default=None)
) -> OkResponse:
    session = _get_session(session_id)
    _require_open_night(session)
    actor = _resolve_player_id(session, player_id)
    _run(session.controller.submit_night_action, actor, req.action_type, req.target_id)
    if session.coordinator is not None and actor == session.human_id:
        await _finish_ai_night(session)
    return OkResponse()


@router.post("/{session_id}/co", response_model=OkResponse)
async def co(
    session_id: str, req: CoRequest, player_id: str | None = Query(default=None)
) -> OkResponse:
    session = _get_session(session_id)
    claimant = _resolve_player_id(session, player_id)
    _run(session.controller.co, claimant, req.claimed_role)
    return OkResponse()


@router.post("/{session_id}/end-discussion", response_model=OkResponse)
async def end_discussion(session_id: str) -> OkResponse:
    session = _get_session(session_id)
    _run(session.controller.end_discussion)
    session.paused_reply_at = None
    session.discussion_paused = session.discussion_pause_requested = False
    session.discussion_step_budget = None
    await orchestrator.after_voting_phase_entered(session)
    return OkResponse()


@router.post("/{session_id}/start-night", response_model=OkResponse)
async def start_night(session_id: str) -> OkResponse:
    session = _get_session(session_id)
    _run(session.controller.start_night)
    await orchestrator.after_night_phase_entered(session)
    return OkResponse()


@router.post("/{session_id}/resolve-night", response_model=OkResponse)
async def resolve_night(session_id: str) -> OkResponse:
    session = _get_session(session_id)
    _require_open_night(session)
    if session.coordinator is not None and orchestrator.needs_night_target(session):
        raise HTTPException(status_code=400, detail="夜の行動の対象を選んでください")
    if session.coordinator is None or session.ai_budget_exhausted:
        _run(session.controller.resolve_night)
    else:
        await _finish_ai_night(session)
    return OkResponse()


@router.post("/{session_id}/resolve-votes", response_model=OkResponse)
async def resolve_votes(session_id: str) -> OkResponse:
    session = _get_session(session_id)
    _run(session.controller.resolve_votes)
    return OkResponse()


@router.post("/{session_id}/start-discussion", response_model=OkResponse)
async def start_discussion(session_id: str) -> OkResponse:
    session = _get_session(session_id)
    _run(session.controller.start_discussion)
    await orchestrator.after_discussion_phase_entered(session)
    return OkResponse()


@router.post("/{session_id}/pass-turn", response_model=OkResponse)
async def pass_turn(session_id: str) -> OkResponse:
    session = _get_session(session_id)
    if session.discussion_paused or session.discussion_pause_requested:
        return OkResponse()
    await orchestrator.resume_discussion(session)
    return OkResponse()


@router.post("/{session_id}/discussion-control", response_model=OkResponse)
async def discussion_control(session_id: str, req: DiscussionControlRequest) -> OkResponse:
    session = _get_session(session_id)
    current = session.discussion_round
    if req.action == "pause":
        if current and current.awaiting_human and session.paused_reply_at is None:
            session.paused_reply_at = time.time()
        session.discussion_pause_requested = True
        task = session.discussion_advance_task
        if task is None or task.done():
            session.discussion_pause_requested = False
            session.discussion_paused = True
        return OkResponse()
    if req.action not in ("resume", "step"):
        raise HTTPException(status_code=400, detail="unknown discussion control action")
    session.discussion_pause_requested = False
    session.discussion_paused = False
    session.discussion_step_budget = 1 if req.action == "step" else None
    frozen = session.paused_reply_at
    session.paused_reply_at = None
    if (
        req.action == "resume"
        and frozen is not None
        and current
        and current.awaiting_human
        and current.awaiting_since is not None
    ):
        current.awaiting_since += time.time() - frozen
        return OkResponse()
    await orchestrator.resume_discussion(session)
    return OkResponse()
