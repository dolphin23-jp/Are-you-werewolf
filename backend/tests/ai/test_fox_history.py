"""A seat carries all earlier executions into the next peace and ballot."""

from dataclasses import replace

import pytest

from app.ai.progression import estimate
from app.ai.reasoning.belief.state import PlayerBeliefState
from app.ai.reasoning.belief.traits import TRAIT_PROFILES
from app.ai.reasoning.observations import ObservationSet
from app.ai.reasoning.perspectives import PlayerPrivatePerspective
from app.ai.reasoning.solver.queries import build_solver
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import AttackRecord, DeathRecord, DivineRecord, GuardRecord
from app.engine.state import DeathCause as D
from app.pages.reasoning import BrowserReasoning, reasoning_note
from app.pages.solver import BrowserSolver
from tests.ai.test_village import scene


def death(s, p, day, cause):
    s.players[p].alive = False
    s.players[p].death_day = day
    s.death_records.append(DeathRecord(p, cause, day))


def table(role=R.VILLAGER):
    s = scene(role).state
    s.phase = Phase.VOTING
    s.first_victim_id = "p16"
    death(s, "p16", 0, D.FIRST_VICTIM)
    death(s, "p15", 1, D.EXECUTED)
    death(s, "p14", 1, D.ATTACKED)
    death(s, "p13", 2, D.EXECUTED)
    s.day = 3
    s.last_resolved_night = 2
    return s


def read(s, backend=BrowserSolver):
    solver = backend(ObservationSet.from_state(s), PlayerPrivatePerspective("p1"))
    b = PlayerBeliefState("p1", "test")
    o = estimate(s, solver, b, TRAIT_PROFILES["evidence_driven"])
    assert o is not None
    return o


def test_an_earlier_execution_remains_a_candidate_across_multiple_days_and_runoffs():
    s = table()
    first = read(s)
    assert [x.day for x in first.fox_executions] == [1, 2]
    assert 0 < sum(x.weight for x in first.fox_executions) <= 1 - first.fox_weight
    s.phase = Phase.RUNOFF
    s.vote_round = 2
    s.runoff_candidates = ["p2", "p3"]
    assert read(s) == first
    death(s, "p2", 3, D.EXECUTED)
    death(s, "p4", 3, D.ATTACKED)
    s.day, s.last_resolved_night = 4, 3
    later = read(s)
    assert later.fox_bite_weight is None
    assert [x.day for x in later.fox_executions] == [1, 2, 3]
    assert later.fox_executions[0].weight > 0
    assert sum(x.weight for x in later.fox_executions) + later.fox_weight <= 1


def test_correction_and_retraction_reallocate_the_same_fox():
    s = table()
    original = read(s)
    fields = dict(role=R.MEDIUM, target_id="p15", referenced_day=1)
    s.append_speech_event("p3", E.ABILITY_RESULT, **fields, result_is_werewolf=False)
    white = read(s)
    s.append_speech_event("p3", E.ABILITY_RESULT, **fields, result_is_werewolf=False)
    assert read(s) == white
    s.append_speech_event("p3", E.ABILITY_RESULT, **fields, result_is_werewolf=True)
    black = read(s)
    assert white.fox_executions[0].weight > black.fox_executions[0].weight
    assert white.fox_weight < original.fox_weight < black.fox_weight
    assert white.fox_bite_weight < black.fox_bite_weight
    s.append_speech_event("p3", E.RESULT_RETRACTION, **fields)
    assert read(s) == original


@pytest.mark.parametrize("backend", [BrowserSolver, build_solver])
def test_private_divination_excludes_only_the_examined_execution(backend):
    s = table(R.SEER)
    s.divine_records.append(DivineRecord("p1", "p13", 1, False))
    first, second = read(s, backend).fox_executions
    assert first.weight > 0
    assert second.weight == 0


def test_public_curse_beats_any_previous_execution_and_current_peace():
    s = table()
    death(s, "p12", 1, D.CURSED)
    o = read(s)
    assert o.peace and o.fox_weight == o.fox_bite_weight == 0
    assert all(x.weight == 0 for x in o.fox_executions)
    assert "護衛成功100.0%" in o.fox_note()


def test_bite_and_survival_are_separate_and_no_hidden_information_leaks():
    s = table()
    s.day = 2
    s.append_speech_event("p5", E.ROLE_CLAIM, role=R.FREEMASON)
    s.append_speech_event("p6", E.ROLE_CLAIM, role=R.SEER)
    s.day = 3
    original = read(s)
    assert 0 < original.fox_bite_weight < 0.5 < original.fox_weight
    assert original == read(s, build_solver)
    s.attack_records.append(AttackRecord("p2", "p3", 2, False))
    s.guard_records.append(GuardRecord("p4", "p3", 2))
    s.pending_votes["p3"] = "p2"
    s.players["p15"].role, s.players["p2"].role = R.FOX, R.WEREWOLF
    s.death_records[2].cause = D.CURSED
    assert read(s) == original
    seat = BrowserReasoning(s, 1).think("p1")
    note = reasoning_note(seat, "p3", "vote")
    assert "狐を処刑済み" in note and "護衛成功" in note and "狐噛み" in note


def test_guard_favoured_peace_requires_joint_support_for_a_hold():
    o = read(table())
    base = o.scenarios[0]
    mixed = replace(
        o,
        wolves=1,
        fox=1,
        fox_weight=0.6,
        fox_bite_weight=0.2,
        scenarios=(
            replace(base, wolves=1, fox=1, weight=0.35),
            replace(base, wolves=1, fox=0, weight=0.4),
            replace(base, wolves=2, fox=1, weight=0.25),
        ),
    )
    assert not mixed.hold_for_fox
    assert replace(
        mixed,
        scenarios=(
            replace(base, wolves=1, fox=1, weight=0.6),
            replace(base, wolves=1, fox=0, weight=0.4),
        ),
    ).hold_for_fox
