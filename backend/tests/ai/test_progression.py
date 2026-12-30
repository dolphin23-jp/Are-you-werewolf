from types import SimpleNamespace

import pytest

from app.ai.progression import cut_now, estimate, guidance
from app.ai.progression_counts import BOARDS, FIRST_CUT
from app.ai.reasoning.belief.state import PlayerBeliefState
from app.ai.reasoning.belief.traits import TRAIT_PROFILES
from app.ai.reasoning.solver.backend import LabelledConstraint, RoleIs
from app.ai.reasoning.solver.z3_backend import Z3ConstraintBackend
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from tests.ai.test_village import scene, standard
from tests.conftest import make_controller


def board(size, profile="cautious", cards=""):
    s = scene(R.VILLAGER).state
    s.phase = Phase.DISCUSSION
    s.day = 3
    for i, p in enumerate(s.players.values()):
        p.alive = i < size
    ids = tuple(s.alive_ids())
    roles = {"W": R.WEREWOLF, "F": R.FOX, "V": R.VILLAGER, "C": R.MADMAN, "S": R.SEER}
    constraints = [
        LabelledConstraint(p, RoleIs(p, roles[c]), "known")
        for p, c in zip(ids, cards, strict=False)
    ]
    solver = Z3ConstraintBackend(ids, constraints)
    b = PlayerBeliefState("p1", "test")
    seat = SimpleNamespace(
        solver=solver, belief=SimpleNamespace(state=b), traits=TRAIT_PROFILES[profile]
    )
    return s, seat


def test_data_and_day_alignment():
    assert sum(map(sum, BOARDS.values())) == 1597
    assert FIRST_CUT[3, 3] == (26, 49)
    assert FIRST_CUT[3, 2] == (19, 92)
    assert not cut_now(1, 3, 2, TRAIT_PROFILES["impulsive"], True)
    assert cut_now(1, 4, 2, TRAIT_PROFILES["cautious"], True)


def test_same_board_different_cut_and_trust():
    s, seat = board(12)
    for p in ("p2", "p3", "p4"):
        s.append_speech_event(p, E.ROLE_CLAIM, role=R.SEER)
    assert "一日待ち" in guidance(s, "p1", seat)
    seat.traits = TRAIT_PROFILES["impulsive"]
    seat.belief.state.claim_trust["p4"] = -1
    assert "占い切りはPlayer4" in guidance(s, "p1", seat)
    seat.belief.state.claim_trust["p3"] = -2
    assert "占い切りはPlayer3" in guidance(s, "p1", seat)
    s.phase = Phase.RUNOFF
    s.runoff_candidates = ["p5", "p6"]
    assert "決選候補内" in guidance(s, "p1", seat)
    assert "Player3" not in guidance(s, "p1", seat)


def test_independent_estimates_and_hidden_cards():
    s, seat = board(6)
    b = seat.belief.state
    a = estimate(s, seat.solver, b, seat.traits)
    z = estimate(s, seat.solver, b, TRAIT_PROFILES["impulsive"])
    assert a.fox_weight > 0.5 > z.fox_weight and a.margin != z.margin
    before = guidance(s, "p1", seat)
    s.players["p3"].role = R.FOX
    s.pending_votes["p2"] = "p3"
    assert guidance(s, "p1", seat) == before


def test_medium_trust_affects_estimate():
    s, seat = board(10)
    b = seat.belief.state
    for p in ("p12", "p13"):
        s.append_speech_event(
            "p3", E.ABILITY_RESULT, role=R.MEDIUM, target_id=p, result_is_werewolf=True
        )
    b.source_trust["p3"] = -2
    a = estimate(s, seat.solver, b, seat.traits)
    b.source_trust["p3"] = 1
    z = estimate(s, seat.solver, b, seat.traits)
    assert a.wolves > z.wolves == 1


@pytest.mark.parametrize(
    "cards,expected",
    [
        ("WVVFVV", "狐候補を先に"),
        ("WVVFWV", "狼を一人減らす"),
        ("WVVF", "引き分け"),
        ("WVVVCV", "狐処理済み"),
        ("WVVFWVWV", "狼を一人減らす"),
    ],
)
def test_forced_world(cards, expected):
    s, seat = board(len(cards), cards=cards)
    assert expected in guidance(s, "p1", seat)
    o = estimate(s, seat.solver, seat.belief.state, seat.traits)
    assert o.fox_weight == int("F" in cards)
    assert o.margin == o.worst == (len(cards) - 1) // 2 - sum(c != "V" for c in cards)


def test_memo_reaches_both_phases():
    ctl = make_controller(seed=4)
    ctl.start_game()
    ctl.resolve_night()
    ctl.start_discussion()
    s = ctl.state
    ai = standard(ctl)
    for phase in (Phase.DISCUSSION, Phase.VOTING):
        s.phase = phase
        assert "非公開の進行仮説" in ai._memo_for(s, "p1")


def test_public_double_death_outweighs_the_archive():
    ctl = make_controller(seed=4)
    ctl.start_game()
    s = ctl.state
    seer = s.players_by_role(R.SEER)[0].player_id
    fox = s.players_by_role(R.FOX)[0].player_id
    ctl.submit_night_action(seer, "divine", fox)
    ctl.resolve_night()
    ctl.start_discussion()
    observer = next(
        p.player_id for p in s.alive_players() if p.role == R.VILLAGER and not p.is_human
    )
    ai = standard(ctl)
    assert "残3狼・狐死亡・" in ai._memo_for(s, observer)


@pytest.mark.parametrize(
    "role,cards,phrase",
    [
        (R.FOX, "WFVVVV", "予告を避ける"),
        (R.WEREWOLF, "WWFVVV", "再襲撃"),
        (R.MADMAN, "WCFVVV", "LW候補を庇い"),
    ],
)
def test_cover_survives_private_plan(role, cards, phrase):
    s, seat = board(6, cards=cards)
    s.players["p1"].role = role
    plan = guidance(s, "p1", seat)
    assert phrase in plan and "私情報" in plan
