"""Alternative 17A deals. No archive, name-based decisions or trained model."""

from types import SimpleNamespace

import pytest

from app.ai.execution_plan import village_plan
from app.ai.reasoning.facts import PublicFactLedger
from app.ai.reasoning.runtime import ReasoningRuntime
from app.ai.seer_evaluation import Reading, compare_executions, read_seers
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


def publish(s, who, target, black, role=R.SEER, source=""):
    s.append_speech_event(
        who,
        E.ABILITY_RESULT,
        role=role,
        target_id=target,
        result_is_werewolf=black,
        referenced_day=s.day - 1,
        source_message_id=source,
    )


def board(weak="c"):
    players = {p: PlayerState(p, f"席{p}", R.VILLAGER) for p in "abcdefghijklmnopq"}
    s = GameState("test", players, phase=Phase.VOTING, first_victim_id="q", day=1)
    for p, role in [("m", R.MEDIUM), ("a", R.SEER), ("b", R.SEER), ("c", R.SEER)]:
        s.append_speech_event(p, E.ROLE_CLAIM, role=role)
    for p, day, cause in [
        ("q", 0, D.FIRST_VICTIM),
        ("p", 1, D.EXECUTED),
        ("o", 1, D.ATTACKED),
        ("n", 2, D.EXECUTED),
        ("l", 2, D.ATTACKED),
    ]:
        players[p].alive = False
        players[p].death_day = day
        players[p].death_cause = cause
        s.death_records.append(DeathRecord(p, cause, day))
    publish(s, "a", "o", False)
    s.day = 2
    publish(s, "m", "p", False, R.MEDIUM)
    publish(s, weak, "o", False)
    s.day = 3
    publish(s, "m", "n", False, R.MEDIUM)
    publish(s, weak, "g", True)
    return s


@pytest.mark.parametrize("weak", ["b", "c"])
def test_credit_follows_the_reports_and_two_independent_blacks_can_win(weak):
    s = board(weak)
    assert village_plan(s, "f", R.VILLAGER).targets == {weak}
    for bot in (Bots, HistoryBots):
        assert bot(SimpleNamespace(state=s), 2)._suspect("f", s.votable_ids("f")) == weak
    # Credit is unchanged. Two other stories now share a wolf.
    before = read_seers(s)[weak]
    for p in set("abc") - {weak}:
        publish(s, p, "h", True)
    assert read_seers(s)[weak] == before
    assert village_plan(s, "f", R.VILLAGER).targets == {"h"}
    assert not village_plan(s, "f", R.VILLAGER, pressure=False).targets
    assert "h" not in village_plan(s, "f", R.VILLAGER, nonwolves=frozenset("h")).targets
    assert not village_plan(s, "f", R.VILLAGER, known_wolves=frozenset("i")).targets
    assert not village_plan(s, "f", R.SEER).targets
    s.runoff_candidates = ["a", "c"]
    assert not village_plan(s, "f", R.VILLAGER).targets


def test_conflicting_results_and_missing_seer_are_distinct_branches():
    readings = {"a": Reading({"x": True}, 0, ()), "b": Reading({"x": False}, 0, ())}
    candidates = {"a", "b", "x"}
    result = compare_executions(readings, candidates, possible=lambda _: True)
    assert sum(result.weights.values()) == pytest.approx(1)
    assert result.payoffs["a"]["a"] < result.payoffs["x"]["b"] < result.payoffs["x"][None] < 0
    assert result.payoffs["x"]["a"] > 0
    assert result.preferred() is None
    constrained = compare_executions(readings, candidates, possible=lambda p: p != "b")
    assert "b" not in constrained.weights
    # With a missing seer still possible, x and the proven rival are too close.
    assert constrained.preferred() is None
    certain = compare_executions(readings, candidates, possible=lambda p: p == "a")
    assert certain.preferred() == "x"
    assert not compare_executions(readings, candidates, possible=lambda _: False).preferred()


def test_only_active_independent_evidence_can_change_credit():
    s = board()
    initial = read_seers(s)
    assert initial["c"].credit < initial["b"].credit == initial["a"].credit
    s.players["g"].role = R.WEREWOLF
    s.divine_records.append(DivineRecord("b", "g", 1, True))
    s.pending_votes["g"] = "c"
    s.death_records[2].cause = D.CURSED
    assert read_seers(s) == initial
    publish(s, "b", "n", True)
    first = read_seers(s)
    assert first["b"].credit < first["c"].credit
    publish(s, "b", "n", True)
    assert read_seers(s) == first
    s.append_speech_event("i", E.ROLE_CLAIM, role=R.MEDIUM)
    assert read_seers(s)["b"].credit == 0
    assert not village_plan(s, "f", R.VILLAGER).targets
    s.append_speech_event("i", E.ROLE_RETRACTION, role=R.MEDIUM)
    s.append_speech_event(
        "b", E.RESULT_CORRECTION, role=R.SEER, target_id="n", result_is_werewolf=False
    )
    assert read_seers(s)["b"].credit > 0
    s.append_speech_event("b", E.RESULT_RETRACTION, role=R.SEER, target_id="n")
    assert read_seers(s) == initial


def test_credit_requires_a_linked_public_reason_and_is_reversible_in_runtime():
    s = board()
    publish(s, "b", "i", False, source="link")
    text = "占い結果は○。昨日の投票と発言が矛盾している"
    for author, day, channel in [
        ("a", 3, ChatChannel.PUBLIC),
        ("b", 2, ChatChannel.PUBLIC),
        ("b", 3, ChatChannel.WOLF),
    ]:
        s.chat_log.append(ChatMessage("link", author, text, channel, day))
    assert read_seers(s)["b"].credit == 0
    s.chat_log.append(ChatMessage("link", "b", text, ChatChannel.PUBLIC, 3))
    assert read_seers(s)["b"].credit > 0
    rt = ReasoningRuntime(s, ["f"], seed=0)
    rt.refresh(s)
    belief = rt.seats["f"].belief
    trust = belief.state.claim_trust.copy()
    assert trust["b"] > trust["a"] > trust["c"]
    belief.recompute(PublicFactLedger(s))
    assert belief.state.claim_trust == trust
    s.append_speech_event("b", E.RESULT_RETRACTION, role=R.SEER, target_id="i")
    rt.refresh(s)
    assert belief.state.claim_trust["b"] == trust["a"]
    s.append_speech_event("a", E.ROLE_RETRACTION, role=R.SEER)
    rt.refresh(s)
    assert belief.state.claim_trust["b"] == belief.state.claim_trust["c"]


def test_black_on_voter_invalidates_only_that_story():
    s = board()
    # Even a claimant with a good record cannot tell the truth about
    # a village voter's own role if they declare that voter a wolf.
    publish(s, "a", "f", True)
    assert village_plan(s, "f", R.VILLAGER).targets == {"a"}
    assert village_plan(s, "i", R.VILLAGER).targets != {"a"}
    s.append_speech_event("a", E.RESULT_RETRACTION, role=R.SEER, target_id="f")
    assert village_plan(s, "f", R.VILLAGER).targets == {"c"}


def test_empty_or_tied_reports_do_not_force_a_cut():
    s = board()
    s.append_speech_event("c", E.RESULT_RETRACTION, role=R.SEER, target_id="o")
    s.append_speech_event("c", E.RESULT_RETRACTION, role=R.SEER, target_id="g")
    assert not village_plan(s, "f", R.VILLAGER).targets
    publish(s, "b", "g", True)
    publish(s, "a", "h", True)
    assert not village_plan(s, "f", R.VILLAGER).targets
