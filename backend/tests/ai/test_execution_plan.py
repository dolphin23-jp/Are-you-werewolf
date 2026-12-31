"""Counterfactual 17A boards. No archive, names or model required."""

from types import SimpleNamespace

import pytest

from app.ai.execution_plan import verification_plan, village_plan
from app.ai.reasoning.runtime import ReasoningRuntime
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import (
    ChatChannel,
    ChatMessage,
    DeathRecord,
    DivineRecord,
    GameState,
    PlayerState,
)
from app.engine.state import DeathCause as D
from app.pages.bots import Bots
from app.pages.history_bots import HistoryBots


def retire(s, p, cause, day):
    s.players[p].alive = False
    s.players[p].death_day = day
    s.players[p].death_cause = cause
    s.death_records.append(DeathRecord(p, cause, day))


def report(s, who, role, target, black):
    s.append_speech_event(
        who,
        E.ABILITY_RESULT,
        role=role,
        target_id=target,
        result_is_werewolf=black,
        referenced_day=s.day - 1,
    )


def example():
    players = {str(i): PlayerState(str(i), f"席{i}", R.VILLAGER) for i in range(17)}
    s = GameState("sample", players, phase=Phase.VOTING, first_victim_id="16")
    retire(s, "16", D.FIRST_VICTIM, 0)
    for p, r in [("1", R.MEDIUM), ("2", R.SEER), ("3", R.SEER)]:
        s.append_speech_event(p, E.ROLE_CLAIM, role=r)
    for day in range(1, 5):
        s.day = day + 1
        retire(s, str(16 - 2 * day), D.EXECUTED, day)
        retire(s, str(17 - 2 * day), D.ATTACKED, day)
        report(s, "1", R.MEDIUM, str(16 - 2 * day), day in (2, 3))
    report(s, "2", R.SEER, "4", True)
    report(s, "3", R.SEER, "5", False)
    return s


@pytest.mark.parametrize("cls", [Bots, HistoryBots])
def test_release_only_after_public_double_death(cls):
    s = example()
    bot = cls(SimpleNamespace(state=s), 7)
    if isinstance(bot, HistoryBots):
        bot.declared_votes["0"] = "4"
    assert bot._suspect("0", s.votable_ids("0")) in {"5", "6", "7"}
    retire(s, "5", D.EXECUTED, s.day)
    retire(s, "3", D.CURSED, s.day)
    s.day += 1
    # One overnight death does not disclose its cause to the village.
    assert "4" not in village_plan(s, "0", R.VILLAGER).targets
    retire(s, "7", D.ATTACKED, s.day - 1)
    assert bot._suspect("0", s.votable_ids("0")) == "4"


def test_recompute_and_runoff_preserve_legal_candidates():
    s = example()
    rt = ReasoningRuntime(s, ["0"], seed=19)
    rt.refresh(s)
    chosen, why = rt.vote_decision("0", s.votable_ids("0"))
    assert chosen in {"5", "6", "7"} and "飼い" in why
    assert rt.seats["0"].belief.state.current_execution_target == chosen
    assert rt.vote_decision("0", ["4"])[0] == "4"
    retire(s, "5", D.EXECUTED, s.day)
    retire(s, "7", D.ATTACKED, s.day)
    retire(s, "3", D.CURSED, s.day)
    s.day += 1
    rt.refresh(s)
    assert rt.vote_decision("0", s.votable_ids("0"))[0] == "4"


def test_roles_and_hidden_information():
    s = example()
    base = village_plan(s, "0", R.VILLAGER)
    assert base.targets == {"5", "6", "7"}
    s.players["7"].role = R.WEREWOLF
    s.divine_records.append(DivineRecord("3", "7", 1, True))
    s.pending_votes["7"] = "5"
    assert village_plan(s, "0", R.VILLAGER) == base
    for r in (R.FOX, R.MADMAN, R.WEREWOLF):
        assert not village_plan(s, "0", r).targets
    assert not village_plan(s, "0", R.VILLAGER, known_wolves=frozenset({"5", "7"})).targets


def test_disputed_claims_and_retractions():
    s = example()
    s.append_speech_event("6", E.ROLE_CLAIM, role=R.MEDIUM)
    assert not village_plan(s, "0", R.VILLAGER).targets
    s.append_speech_event("6", E.ROLE_RETRACTION, role=R.MEDIUM)
    assert village_plan(s, "0", R.VILLAGER).targets
    s.append_speech_event("1", E.ROLE_RETRACTION, role=R.MEDIUM)
    assert not village_plan(s, "0", R.VILLAGER).targets
    for channel, text in [(ChatChannel.WOLF, "LWCO"), (ChatChannel.PUBLIC, "LWCOなの？")]:
        s.chat_log.append(ChatMessage("m", "4", text, channel, s.day))
        assert not village_plan(s, "0", R.VILLAGER).targets
    s.chat_log.append(ChatMessage("c", "4", "LWCO", ChatChannel.PUBLIC, s.day))
    assert "4" not in village_plan(s, "0", R.VILLAGER).targets
    assert village_plan(s, "0", R.VILLAGER).targets
    s.chat_log.append(ChatMessage("r", "4", "LWCO撤回", ChatChannel.PUBLIC, s.day))
    assert not village_plan(s, "0", R.VILLAGER).targets


def test_cross_check_uses_only_own_readings():
    s = example()
    s.phase = Phase.NIGHT
    s.divine_records.append(DivineRecord("2", "4", s.day - 1, True))
    assert verification_plan(s, "2", R.SEER).targets == {"3"}
    assert verification_plan(s, "3", R.SEER).targets == {"4"}
    s.divine_records.append(DivineRecord("3", "4", s.day, False))
    assert not verification_plan(s, "3", R.SEER).targets
    assert not verification_plan(s, "3", R.FOX).targets


def test_no_hold_at_last_rope_or_with_an_impossible_claim():
    s = example()
    for p in ("3", "5", "6", "7"):
        retire(s, p, D.EXECUTED, s.day)
    assert not village_plan(s, "0", R.VILLAGER).targets
    s = example()
    retire(s, "3", D.ATTACKED, s.day)
    retire(s, "5", D.CURSED, s.day)
    assert not village_plan(s, "0", R.VILLAGER, nonwolves=frozenset({"4"})).targets


def test_lw_verification_requires_one_unexamined_claim():
    s = example()
    retire(s, "3", D.EXECUTED, s.day)
    s.phase = Phase.NIGHT
    s.chat_log.append(ChatMessage("a", "6", "LWCO", ChatChannel.PUBLIC, s.day))
    assert verification_plan(s, "2", R.SEER).targets == {"6"}
    assert verification_plan(s, "5", R.HUNTER).targets == {"6"}
    s.chat_log.append(ChatMessage("b", "7", "LWCO", ChatChannel.PUBLIC, s.day))
    assert not verification_plan(s, "5", R.HUNTER).targets
    s.chat_log.append(ChatMessage("c", "7", "撤回", ChatChannel.PUBLIC, s.day))
    report(s, "2", R.SEER, "6", False)
    assert not verification_plan(s, "5", R.HUNTER).targets


def test_shared_grey_vote_is_reversible_and_never_overrides_own_black():
    s = GameState(
        "opening",
        {str(i): PlayerState(str(i), f"席{i}", R.VILLAGER) for i in range(17)},
        phase=Phase.DISCUSSION,
    )
    s.day = 1
    for actor in ("2", "3"):
        s.append_speech_event(actor, E.ROLE_CLAIM, role=R.SEER)
    report(s, "2", R.SEER, "4", True)
    s.append_speech_event("5", E.ROLE_CLAIM, role=R.FREEMASON)
    report(s, "3", R.SEER, "4", False)
    s.chat_log.append(ChatMessage("g", "5", "今日はグレラン", ChatChannel.PUBLIC, s.day))
    assert village_plan(s, "0", R.VILLAGER).targets == set(s.alive_ids()) - {
        "0",
        "2",
        "3",
        "4",
        "5",
    }
    s.divine_records.append(DivineRecord("0", "4", 0, True))
    assert not village_plan(s, "0", R.SEER).targets
    s.chat_log.append(ChatMessage("r", "5", "撤回", ChatChannel.PUBLIC, s.day))
    assert not village_plan(s, "0", R.VILLAGER).targets
