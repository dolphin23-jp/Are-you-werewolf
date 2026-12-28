from types import SimpleNamespace

import pytest

from app.ai import pack
from app.ai.coordinator import AICoordinator
from app.ai.reasoning.runtime import ReasoningRuntime
from app.ai.schemas import WolfChatOutput
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType
from app.engine.state import ChatChannel, VoteRecord
from tests.ai.test_v3_coordinator import AI_IDS, InsistentProvider
from tests.conftest import make_controller


def table():
    ctl = make_controller(seed=4)
    s = ctl.state
    s.day = 2
    s.phase = Phase.NIGHT
    for p in s.players.values():
        p.role = R.VILLAGER
    for pid in ["p1", "p2", "p3"]:
        s.players[pid].role = R.WEREWOLF
    s.players["p4"].role = R.MADMAN
    s.players["p5"].role = R.FOX
    s.vote_records.extend([VoteRecord("p6", "p2", 2, 1), VoteRecord("p7", "p2", 2, 1)])
    return ctl


def test_private_offer_then_acceptance_only_and_revocable():
    ctl = table()
    s = ctl.state
    assert pack.pressure(s, "p1", 2) == "p2"
    ctl.chat("p2", "私に黒出しOK", "public")
    ctl.chat("p1", "Player2に黒出す", "wolf")
    assert pack.consent(s, "p1", 2) is None
    ctl.chat("p2", "私に黒出しOK", "wolf")
    ctl.chat("p1", "Player2に黒出す？", "wolf")
    assert pack.consent(s, "p1", 2) is None
    ctl.chat("p2", "私に黒出しOK", "wolf")
    ctl.chat("p1", "Player2に黒出す", "wolf")
    assert pack.consent(s, "p1", 2) == "p2"
    assert pack.consent(s, "p3", 2) is None
    assert pack.consent(s, "p1", 3) is None
    ctl.chat("p3", "やっぱり中止", "wolf")
    assert pack.consent(s, "p1", 2) is None


def test_bussing_safeguards():
    s = table().state
    s.players["p3"].alive = False
    assert not pack.pressure(s, "p1", 2)
    s.players["p3"].alive = True
    s.vote_records.append(VoteRecord("p7", "p3", 2, 2))
    assert not pack.pressure(s, "p1", 2)
    s.vote_records.append(VoteRecord("p7", "p2", 2, 3))
    s.append_speech_event(
        "p1", SpeechEventType.ABILITY_RESULT, role=R.SEER, target_id="p2", result_is_werewolf=False
    )
    assert not pack.pressure(s, "p1", 2)


def test_independent_covers_and_privacy():
    ctl = table()
    s = ctl.state
    for role, pid in [(R.MADMAN, "p4"), (R.FOX, "p5")]:
        assert {pack.cover(i, role) for i in range(300)} == {None, R.MEDIUM, R.SEER}
        before = pack.tactics(s, pid, None)
        ctl.chat("p2", "内緒の相談", "wolf")
        assert pack.tactics(s, pid, None) == before
        assert "内緒" not in before
    assert not pack.tactics(s, "p6", None)
    assert "狩人CO" in pack.tactics(s, "p5", None)
    assert "誤爆" in pack.tactics(s, "p4", None)
    assert "霊媒騙り" in pack.tactics(s, "p5", R.MEDIUM)


@pytest.mark.asyncio
async def test_standard_first_night_private_planning():
    ctl = make_controller(seed=4)
    s = ctl.state
    ctl.start_game()
    provider = InsistentProvider("p3")
    provider.model = "standard"
    runtime = ReasoningRuntime(s, AI_IDS, seed=4)
    coordinator = AICoordinator(s, AI_IDS, provider, seed=4, reasoning=runtime, model_decides=True)
    wolves = [p.player_id for p in s.players_by_role(R.WEREWOLF) if p.player_id in AI_IDS]
    await coordinator.run_night_phase(SimpleNamespace(controller=ctl))
    assert s.phase == Phase.DAWN
    prompts = [system for schema, system, _ in provider.prompts if schema is WolfChatOutput]
    assert len(prompts) == len(wolves) >= 2
    assert all("襲撃先は固定" in system for system in prompts)
    assert len([m for m in s.chat_log if m.channel == ChatChannel.WOLF]) == len(wolves)


def test_private_inferences_are_seat_specific():
    s = table().state
    s.append_speech_event("p6", SpeechEventType.ROLE_CLAIM, role=R.SEER)
    s.append_speech_event(
        "p6", SpeechEventType.ABILITY_RESULT, role=R.SEER, target_id="p5", result_is_werewolf=False
    )
    assert "自分視点で偽" in pack.tactics(s, "p5", None)
    assert "判定は偽" not in pack.tactics(s, "p1", None)
    s.append_speech_event(
        "p6", SpeechEventType.ABILITY_RESULT, role=R.SEER, target_id="p2", result_is_werewolf=False
    )
    assert "判定は偽" in pack.tactics(s, "p1", None)
    assert "判定は偽" not in pack.tactics(s, "p4", None)
    assert "真の白と狼の囲い" in pack.tactics(s, "p4", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("agreed", [False, True])
async def test_partner_black_is_checked_before_publication(agreed):
    from app.ai.coordinator import _ComposedTurn
    from app.ai.schemas import DiscussionOutput, PublicResultClaim

    ctl = table()
    s = ctl.state
    seed = next(
        i
        for i in range(100)
        if pack.deal(["p1", "p2", "p3"], i).fake_role_by_player.get("p1") == R.SEER
    )
    provider = InsistentProvider("p3")
    provider.model = "standard"
    runtime = ReasoningRuntime(s, AI_IDS, seed=seed)
    coordinator = AICoordinator(
        s, AI_IDS, provider, seed=seed, reasoning=runtime, model_decides=True
    )
    s.append_speech_event("p1", SpeechEventType.ROLE_CLAIM, role=R.SEER)
    if agreed:
        ctl.chat("p2", "私に黒出しOK", "wolf")
        ctl.chat("p1", "Player2に黒出す", "wolf")
    s.day = 3
    s.phase = Phase.DISCUSSION
    result = PublicResultClaim(
        result_type="seer", target_id="p2", is_werewolf=True, referenced_day=2
    )
    output = DiscussionOutput(public_message="占い結果 Player2黒", public_results=[result])
    turn = _ComposedTurn(output, None, [], None, False, None, False, False, False, (s.phase, s.day))
    assert ("身内切り可" in coordinator._context._layer_b_role(s, "p1")) == agreed
    await coordinator._post_turn(ctl, s, "p1", "immediate", turn)
    assert bool(s.public_result_claims) == agreed
    assert any(m.channel == ChatChannel.PUBLIC for m in s.chat_log) == agreed
