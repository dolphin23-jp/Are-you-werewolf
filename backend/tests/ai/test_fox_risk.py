"""Endgame counterfactuals on partial and fully constrained deals."""

import pytest

from app.ai.fox_risk import compare_risks, linked_blacks, recent_peace, risk_plan
from app.ai.progression import estimate
from app.ai.reasoning.solver.backend import LabelledConstraint, RoleIs
from app.ai.reasoning.solver.z3_backend import Z3ConstraintBackend
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import AttackRecord, DeathCause, DeathRecord, GuardRecord, VoteRecord
from tests.ai.test_progression import board


def evaluate(state, seat):
    outlook = estimate(state, seat.solver, seat.belief.state, seat.traits)
    assert outlook is not None
    risks = compare_risks(state, seat.solver, seat.belief.state, outlook)
    return outlook, risks, risk_plan(state, seat.belief.state.player_id, risks)


def test_peace_needs_a_completed_night_and_expires():
    state, seat = board(5, cards="VV")
    state.death_records.append(DeathRecord("p6", DeathCause.EXECUTED, 2))
    normal = evaluate(state, seat)[0]
    assert not normal.peace
    state.last_resolved_night = 0
    assert not recent_peace(state)
    state.last_resolved_night = 2
    peace = evaluate(state, seat)[0]
    assert normal.fox_weight < peace.fox_weight < 1
    state.day = 2
    state.append_speech_event("p2", E.ROLE_CLAIM, role=R.FREEMASON)
    state.day = 3
    guarded = evaluate(state, seat)[0]
    assert normal.fox_weight < guarded.fox_weight < peace.fox_weight
    state.death_records.append(DeathRecord("p5", DeathCause.EXECUTED, 3))
    assert not recent_peace(state)


def test_private_attack_guard_cards_and_pending_ballots_cannot_identify_the_fox():
    state, seat = board(5, cards="VV")
    state.last_resolved_night = 2
    state.death_records.append(DeathRecord("p6", DeathCause.EXECUTED, 2))
    before = evaluate(state, seat)
    state.guard_records.append(GuardRecord("p2", "p3", 2))
    state.attack_records.append(AttackRecord("p4", "p3", 2, False))
    state.pending_votes["p2"] = "p4"
    state.players["p3"].role = R.FOX
    assert evaluate(state, seat) == before
    state.death_records.append(DeathRecord("p7", DeathCause.ATTACKED, 2))
    ordinary = evaluate(state, seat)
    state.death_records[-1].cause = DeathCause.CURSED
    assert evaluate(state, seat) == ordinary
    assert not ordinary[0].peace


@pytest.mark.parametrize("cards", ["WVFVV", "VVWVF", "VVFWVV"])
def test_last_wolf_is_held_and_only_a_possible_fox_is_prioritised(cards):
    state, seat = board(len(cards), cards=cards)
    wolf, fox = (f"p{cards.index(c)}" for c in "WF")
    _, risks, plan = evaluate(state, seat)
    assert risks[wolf].last_wolf_with_fox == 1
    assert risks[fox].fox_removed == 1
    assert plan.targets == {fox}
    state.runoff_candidates = [wolf, fox]
    assert evaluate(state, seat)[2].targets == {fox}


@pytest.mark.parametrize("cards", ["WVWVF", "WVWVFV"])
def test_two_wolves_need_the_rope_even_if_fox_alive(cards):
    state, seat = board(len(cards), cards=cards)
    _, risks, plan = evaluate(state, seat)
    assert risks["p4"].parity == (len(cards) == 5)
    assert risks["p4"].rope_shortage == (len(cards) == 6)
    assert risks["p4"].value < risks["p0"].value
    assert not plan.targets


def test_no_hold_on_last_rope_and_no_false_win_with_fox():
    state, seat = board(3, cards="WVV")
    _, risks, plan = evaluate(state, seat)
    assert risks["p0"].village_win == 1
    assert plan.targets == {"p0"}
    state, seat = board(3, cards="WVF")
    _, risks, plan = evaluate(state, seat)
    assert risks["p0"].last_wolf_with_fox == risks["p2"].parity == 1
    assert not plan.targets


def test_cross_checked_executions_support_a_soft_wolf_read():
    state, seat = board(5, profile="evidence_driven")
    # The claimant is dead, so the solver also needs the non-living seats.
    seat.solver = Z3ConstraintBackend(
        tuple(state.players), [LabelledConstraint("self", RoleIs("p1", R.VILLAGER), "known")]
    )
    state.death_records.extend(
        [
            DeathRecord("p8", DeathCause.EXECUTED, 1),
            DeathRecord("p7", DeathCause.EXECUTED, 2),
            DeathRecord("p6", DeathCause.ATTACKED, 2),
        ]
    )
    for target in ("p8", "p7"):
        state.append_speech_event(
            "p6", E.ABILITY_RESULT, role=R.SEER, target_id=target, result_is_werewolf=True
        )
    assert not linked_blacks(state)
    state.append_speech_event(
        "p5", E.ABILITY_RESULT, role=R.MEDIUM, target_id="p7", result_is_werewolf=True
    )
    assert linked_blacks(state) == {"p8", "p7"}
    state.vote_records.extend([VoteRecord("p2", "p0", 1, 1), VoteRecord("p2", "p0", 2, 1)])
    outlook, risks, _ = evaluate(state, seat)
    assert risks["p2"].last_wolf_with_fox > risks["p3"].last_wolf_with_fox > 0
    assert sum(r.last_wolf_with_fox for r in risks.values()) == pytest.approx(
        sum(s.weight for s in outlook.scenarios if s.wolves == 1 and s.fox)
    )


def test_surviving_divination_targets_lower_fox_weight_without_forcing_death():
    state, seat = board(5, cards="VV")
    baseline = evaluate(state, seat)[0].fox_weight
    state.append_speech_event(
        "p2", E.ABILITY_RESULT, role=R.SEER, target_id="p3", result_is_werewolf=False
    )
    outlook, risks, _ = evaluate(state, seat)
    assert 0 < outlook.fox_weight < baseline
    assert risks["p3"].fox_removed < risks["p4"].fox_removed
    state.append_speech_event(
        "p2", E.ABILITY_RESULT, role=R.SEER, target_id="p3", result_is_werewolf=False
    )
    assert evaluate(state, seat)[0].fox_weight == outlook.fox_weight
