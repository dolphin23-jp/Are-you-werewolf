"""Public pivots are uncertain, observer-dependent evidence, never a role reveal."""

import pytest

from app.ai.progression import estimate
from app.ai.reasoning.belief.state import PlayerBeliefState
from app.ai.reasoning.belief.traits import TRAIT_PROFILES
from app.ai.reasoning.facts import PublicFactLedger
from app.ai.reasoning.observations import ObservationSet
from app.ai.reasoning.perspectives import PlayerPrivatePerspective
from app.ai.reasoning.solver.queries import build_solver
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import ChatChannel, ChatMessage, DivineRecord, VoteRecord
from app.engine.state import DeathCause as D
from app.pages.reasoning import BrowserReasoning, reasoning_note
from app.pages.solver import BrowserSolver
from tests.ai.test_fox_history import death, table
from tests.ai.test_fox_risk import evaluate
from tests.ai.test_progression import board


def setup_pivot(role=R.VILLAGER):
    s = table(role)
    s.vote_records.append(VoteRecord("p2", "p3", 2, 1))
    return s


def say(s, text="今日はPlayer4さんに投票します。", channel=ChatChannel.PUBLIC):
    s.chat_log.append(ChatMessage(str(len(s.chat_log)), "p2", text, channel, s.day))


def outlook(s, backend=BrowserSolver, suspicion=1.6):
    solver = backend(ObservationSet.from_state(s), PlayerPrivatePerspective("p1"))
    b = PlayerBeliefState("p1", "test")
    b.public_suspicion_scores["p2"] = suspicion
    o = estimate(s, solver, b, TRAIT_PROFILES["evidence_driven"])
    assert o
    return o


@pytest.mark.parametrize("backend", [BrowserSolver, build_solver])
def test_pivot_then_public_corroboration_not_pending_or_forced_votes(backend):
    s = setup_pivot()
    base = outlook(s, backend)
    say(s)
    pivot = outlook(s, backend)
    assert pivot.fox_weight > base.fox_weight
    assert pivot.fox_bite_weight > base.fox_bite_weight
    assert "Player3からPlayer4" in pivot.fox_note(s)
    s.pending_votes["p2"] = "p4"
    s.vote_records.append(VoteRecord("p2", "p4", 3, 1))
    assert outlook(s, backend) == pivot
    s.phase, s.vote_round = Phase.RUNOFF, 2
    s.runoff_candidates = ["p4", "p5"]
    opened = outlook(s, backend)
    assert opened.fox_bite_weight > pivot.fox_bite_weight
    assert opened.shifts[0].kind == "誘導と投票"
    s.vote_records.append(VoteRecord("p2", "p5", 3, 2))
    assert outlook(s, backend) == opened
    s.vote_records[1] = VoteRecord("p2", "p3", 3, 1)
    assert not outlook(s, backend).shifts


def test_only_sustained_vote_change_counts_for_an_unconfirmed_source():
    s = setup_pivot()
    s.phase, s.vote_round = Phase.RUNOFF, 2
    s.vote_records.append(VoteRecord("p2", "p4", 3, 1))
    assert not outlook(s).shifts
    s.vote_records.insert(0, VoteRecord("p2", "p3", 1, 1))
    assert outlook(s).shifts[0].kind == "投票"
    assert not outlook(s, suspicion=0).shifts
    s.vote_records.insert(2, VoteRecord("p2", "p4", 2, 2))
    assert not outlook(s).shifts


def test_no_private_quotes_retractions_or_repeats():
    s = setup_pivot()
    base = outlook(s)
    say(s, channel=ChatChannel.WOLF)
    for text in ("「Player4を吊ろう」", "Player4を吊る？", "Player4を吊らない", "指定：Player3"):
        say(s, text)
    assert outlook(s) == base
    say(s, "指定：Player4")
    changed = outlook(s)
    assert changed.shifts
    say(s, "Player4吊り")
    assert outlook(s) == changed
    say(s, "投票先を撤回します。")
    assert outlook(s) == base


def test_alternative_public_explanations_reduce_the_signal():
    s = setup_pivot()
    say(s)
    strong = outlook(s).shifts[0].strength
    s.append_speech_event(
        "p7",
        E.ABILITY_RESULT,
        role=R.SEER,
        target_id="p4",
        referenced_day=2,
        result_is_werewolf=True,
    )
    assert outlook(s).shifts[0].strength < strong
    s.vote_records[0] = VoteRecord("p2", "p13", 2, 1)
    assert not outlook(s).shifts
    s = setup_pivot()
    say(s)
    s.last_resolved_night = 1
    assert not outlook(s).shifts
    s.last_resolved_night = 2
    death(s, "p8", 2, D.ATTACKED)
    assert not outlook(s).shifts


@pytest.mark.parametrize("known_white", ["p2", "p4"])
def test_observer_can_rule_out_either_side_of_the_pair(known_white):
    s = setup_pivot(R.SEER)
    say(s)
    assert outlook(s).shifts
    s.divine_records.append(DivineRecord("p1", known_white, 2, False))
    assert not outlook(s).shifts


def test_old_pivot_tracks_the_execution_but_does_not_explain_a_later_night():
    s = setup_pivot()
    say(s)
    initial = outlook(s)
    death(s, "p4", 3, D.EXECUTED)
    death(s, "p6", 3, D.ATTACKED)
    s.day, s.last_resolved_night = 4, 3
    later = outlook(s)
    assert later.fox_bite_weight is None
    assert later.shifts[0].strength < initial.shifts[0].strength
    s.chat_log.clear()
    base = outlook(s)
    assert later.fox_executions[-1].weight > base.fox_executions[-1].weight
    assert later.fox_weight < base.fox_weight


def test_private_black_changes_action_scores_without_feedback_on_refresh():
    s = setup_pivot(R.SEER)
    s.divine_records.append(DivineRecord("p1", "p2", 2, True))
    ai = BrowserReasoning(s, 1)
    seat = ai.think("p1")
    before = seat.state.divine_utility_scores["p4"]
    say(s)
    seat = ai.think("p1")
    assert "狐を把握" in reasoning_note(seat, "p4", "vote", s)
    assert "狐を把握" in reasoning_note(seat, "p4", "divine", s)
    assert "狐を把握" not in reasoning_note(seat, "p5", "divine", s)
    after = seat.state.divine_utility_scores["p4"]
    assert after > before
    seat.recompute(PublicFactLedger(s))
    assert seat.state.divine_utility_scores["p4"] == after


def test_endgame_projects_pressure_onto_the_matching_fox_placement():
    s, seat = board(5, cards="VVW")
    death(s, "p6", 2, D.EXECUTED)
    s.last_resolved_night = 2
    seat.belief.state.public_suspicion_scores["p2"] = 1.6
    s.vote_records.append(VoteRecord("p2", "p3", 2, 1))
    base, risks, _ = evaluate(s, seat)
    say(s)
    changed, new, _ = evaluate(s, seat)
    assert changed.fox_weight > base.fox_weight
    assert (
        new["p4"].fox_removed / new["p3"].fox_removed
        > risks["p4"].fox_removed / risks["p3"].fox_removed
    )


def test_published_intent_before_peace_can_supply_the_baseline_without_a_vote():
    s = table()
    say(s, "Player4に一票")
    assert not outlook(s).shifts
    s.chat_log.insert(0, ChatMessage("old", "p2", "Player3を吊ろう", ChatChannel.PUBLIC, 2))
    assert outlook(s).shifts[0].previous == "p3"
    s.chat_log[0].content = "Player4を吊ろう"
    assert not outlook(s).shifts


def test_changing_private_attack_and_guard_records_cannot_change_a_villagers_inference():
    from app.engine.state import AttackRecord, GuardRecord

    s = setup_pivot()
    say(s)
    s.attack_records.append(AttackRecord("p2", "p4", 2, False))
    first = outlook(s)
    s.attack_records[0] = AttackRecord("p5", "p7", 2, False)
    s.guard_records.append(GuardRecord("p8", "p7", 2))
    assert outlook(s) == first
