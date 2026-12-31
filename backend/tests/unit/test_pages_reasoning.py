"""Check the portable solver against Z3 and exercise actual browser decisions."""

from itertools import product

import pytest

from app.ai.reasoning.belief.utility import RoleCertainty
from app.ai.reasoning.observations import ObservationSet
from app.ai.reasoning.perspectives import PlayerPrivatePerspective
from app.ai.reasoning.solver.backend import Hypothesis, RoleCountAmong, has_role, not_role
from app.ai.reasoning.solver.queries import build_solver
from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import ChatChannel, ChatMessage, DeathCause, DeathRecord, DivineRecord
from app.pages.bots import Bots
from app.pages.history_bots import HistoryBots
from app.pages.solver import BrowserSolver


def table():
    specs = [PlayerSpec(f"p{i}", f"席{i}", i == 0) for i in range(17)]
    game = GameController(
        "test", specs, seed=13, forced_roles={"p1": R.VILLAGER, "p2": R.SEER, "p3": R.WEREWOLF}
    )
    s = game.state
    s.phase = Phase.VOTING
    s.day = 2
    s.first_victim_id = "p16"
    for pid, cause, day in [
        ("p16", DeathCause.FIRST_VICTIM, 0),
        ("p15", DeathCause.EXECUTED, 1),
        ("p14", DeathCause.ATTACKED, 1),
        ("p13", DeathCause.CURSED, 1),
    ]:
        s.players[pid].alive = False
        s.players[pid].death_day = day
        s.death_records.append(DeathRecord(pid, cause, day))
    return game


@pytest.mark.parametrize("pid", ["p1", "p2", "p3"])
def test_browser_queries_match_server_with_two_deaths_and_rival_claims(pid):
    game = table()
    s = game.state
    s.divine_records.append(DivineRecord("p2", "p13", 1, False))
    for actor, target in [("p2", "p13"), ("p4", "p5")]:
        game.co(actor, R.SEER)
        game.public_result(actor, "seer", target, False, referenced_day=1)
    s.append_speech_event("p6", E.PARTNER_CLAIM, role=R.FREEMASON, target_id="p7")
    view = PlayerPrivatePerspective(pid)
    obs = ObservationSet.from_state(s)
    local, server = BrowserSolver(obs, view), build_solver(obs, view)
    for p in s.players:
        assert local.assess(has_role(p, R.WEREWOLF)) == server.assess(has_role(p, R.WEREWOLF))
    assert not local.is_possible(has_role("p4", R.SEER))
    assert not local.is_possible(has_role("p6", R.FREEMASON) & not_role("p7", R.FREEMASON))
    for w, f, c in product(range(4), range(2), range(2)):
        query = Hypothesis(
            tuple(
                RoleCountAmong(tuple(s.alive_ids()), r, n, n)
                for r, n in [(R.WEREWOLF, w), (R.FOX, f), (R.MADMAN, c)]
            )
        )
        for extra in [Hypothesis(), has_role("p3", R.WEREWOLF) & has_role("p4", R.WEREWOLF)]:
            assert local.is_possible(query & extra) == server.is_possible(query & extra)


@pytest.mark.parametrize("kind", [Bots, HistoryBots])
def test_private_results_and_retractions_update_only_the_right_seat(kind):
    game = table()
    s = game.state
    bots = kind(game, 13)
    first = bots.reasoning.think("p1")
    scores = first.state.execution_utility_scores.copy()
    s.divine_records.append(DivineRecord("p2", "p3", 0, True))
    s.pending_votes["p4"] = "p3"
    s.chat_log.append(ChatMessage("w", "p3", "指定：席4", ChatChannel.WOLF, s.day))
    assert bots.reasoning.think("p1") is first
    assert first.state.execution_utility_scores == scores
    assert first.state.certainty_of("p3") == RoleCertainty.UNKNOWN
    assert bots._suspect("p2", ["p3", "p4"]) == "p3"
    assert bots.reasoning.seats["p2"].state.certainty_of("p3") == RoleCertainty.CONFIRMED
    if isinstance(bots, HistoryBots):
        assert "人狼確定" in str(bots.decisions[-1]["inference"])
        assert "mock_decisions" not in game.get_player_view("p0")
    game.public_result("p2", "seer", "p3", True, referenced_day=0)
    bots._suspect("p1", s.votable_ids("p1"))
    assert first.state.public_suspicion_scores["p3"] > 0
    assert first.state.certainty_of("p3") == RoleCertainty.UNKNOWN
    game.retract_public_result("p2", "seer", "p3")
    assert bots.reasoning.think("p1").state.execution_utility_scores == scores
