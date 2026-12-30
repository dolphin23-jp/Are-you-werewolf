import pytest

from app.ai import village
from app.ai.coordinator import AICoordinator
from app.ai.reasoning.runtime import ReasoningRuntime
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import (
    ChatChannel,
    ChatMessage,
    DivineRecord,
    GuardRecord,
    MediumRecord,
    VoteRecord,
)
from tests.ai.test_v3_coordinator import AI_IDS, InsistentProvider
from tests.conftest import make_controller


def scene(role):
    ctl = make_controller(seed=4)
    s = ctl.state
    s.day = 2
    s.phase = Phase.NIGHT
    owner = s.players_by_role(role)[0]
    owner.role, s.players["p1"].role = s.players["p1"].role, owner.role
    return ctl


def test_seer_information_and_private_boundaries():
    s = scene(R.SEER).state
    s.divine_records.append(DivineRecord("p1", "p2", 1, False))
    s.vote_records.append(VoteRecord("p4", "p3", 2, 1))
    s.append_speech_event("p5", E.ROLE_CLAIM, role=R.FREEMASON)
    choices = ["p2", "p3", "p4", "p5"]
    assert village.priorities(s, "p1", choices, []) == ["p4", "p3", "p5"]
    assert village.fresh(s, "p1", ["p2"]) == ["p2"]
    s.chat_log.append(ChatMessage("secret", "p3", "秘密", ChatChannel.WOLF, 2))
    s.players["p4"].role = R.WEREWOLF
    assert village.priorities(s, "p1", choices, []) == ["p4", "p3", "p5"]


def test_medium_cross_checks_own_record_only():
    s = scene(R.MEDIUM).state
    s.day = 3
    s.phase = Phase.DISCUSSION
    s.medium_records.extend(
        [
            MediumRecord("p1", "p2", 1, True),
            MediumRecord("p1", "p3", 2, True),
            MediumRecord("p4", "p7", 2, False),
        ]
    )
    s.vote_records.extend([VoteRecord("p5", "p3", 2, 1), VoteRecord("p6", "p3", 2, 2)])
    s.append_speech_event(
        "p8", E.ABILITY_RESULT, role=R.SEER, target_id="p3", result_is_werewolf=False
    )
    text = village.guidance(s, "p1")
    assert "Player5" in text and "Player6" not in text
    assert "Player8" in text and "矛盾" in text and "最後の狼" in text


def test_guard_phase_and_diary():
    s = scene(R.HUNTER).state
    s.append_speech_event("p2", E.ROLE_CLAIM, role=R.SEER)
    s.append_speech_event("p3", E.ROLE_CLAIM, role=R.FREEMASON)
    s.guard_records.extend([GuardRecord("p1", "p3", 1), GuardRecord("p9", "p6", 1)])
    assert village.priorities(s, "p1", ["p2", "p3"], []) == ["p2", "p3"]
    s.day = 4
    assert village.priorities(s, "p1", ["p2", "p3"], []) == ["p3", "p2"]
    note = village.guidance(s, "p1")
    assert "1夜Player3" in note and "Player6" not in note and "狐噛み" in note


def standard(ctl):
    provider = InsistentProvider("p2")
    provider.model = "standard"
    runtime = ReasoningRuntime(ctl.state, AI_IDS, seed=4)
    return AICoordinator(ctl.state, AI_IDS, provider, seed=4, reasoning=runtime, model_decides=True)


def test_partner_dead_before_first_claim():
    ctl = scene(R.FREEMASON)
    s = ctl.state
    pair = s.players_by_role(R.FREEMASON)
    other = next(p for p in pair if p.player_id != "p1")
    if other.player_id == "p0":
        other.role, s.players["p2"].role = s.players["p2"].role, other.role
    ai = standard(ctl)
    leader, partner, _ = ai._freemason_public_plan
    s.players[partner].alive = False
    assert "死亡" in ai._freemason_opening(s, leader)
    s.phase = Phase.DISCUSSION
    s.day = 1
    assert "グレラン" in village.guidance(s, leader)
    s.day = 2
    assert "仮指定" in village.guidance(s, leader)


@pytest.mark.asyncio
async def test_repeated_model_pick_is_replaced_with_fresh_target():
    ctl = scene(R.SEER)
    s = ctl.state
    s.divine_records.append(DivineRecord("p1", "p2", 1, False))
    await standard(ctl)._cast_divine(ctl, s, "p1")
    assert s.pending_divine and s.pending_divine[1] not in ("p1", "p2")


def test_delayed_reveal_is_stable_and_needs_a_public_partner(monkeypatch):
    ctl = scene(R.FREEMASON)
    s = ctl.state
    ai = standard(ctl)
    partner = next(p.player_id for p in s.players_by_role(R.FREEMASON) if p.player_id != "p1")
    ai._freemason_public_plan = ("p1", partner, False)
    monkeypatch.setattr(village, "DELAYED_REVEAL", 1.0)
    assert ai._freemason_must_hide(s, partner)
    s.append_speech_event("p1", E.ROLE_CLAIM, role=R.FREEMASON)
    s.day = 1
    assert ai._freemason_must_hide(s, partner)
    s.day = 2
    assert not ai._freemason_must_hide(s, partner)
    assert ai._owes_freemason_report(s, partner)
    assert "Player1" in ai._freemason_opening(s, partner)


def test_other_seats_cannot_read_private_history():
    s = scene(R.HUNTER).state
    others = [p for p in s.alive_ids() if p != "p1"]
    before = [village.guidance(s, p) for p in others]
    s.guard_records.append(GuardRecord("p1", "p3", 1))
    s.chat_log.append(ChatMessage("hidden", "p4", "内緒", ChatChannel.FREEMASON, 2))
    assert [village.guidance(s, p) for p in others] == before
