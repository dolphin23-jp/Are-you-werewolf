"""Role-local information and review records for the optional Pages opponents."""

from app.ai.reasoning.belief.utility import RoleCertainty
from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import DivineRecord
from app.pages.history_bots import HistoryBots


def game_with_actor(role: RoleName) -> GameController:
    specs = [PlayerSpec(f"p{i}", f"村人{i}", i == 0) for i in range(17)]
    return GameController("local", specs, seed=7, forced_roles={"p1": role})


def test_live_proposals_retract_and_ignore_other_seats_private_information() -> None:
    game = game_with_actor(RoleName.VILLAGER)
    bots = HistoryBots(game, 3)
    baseline = bots._assessment("p1")
    state = game.state
    wolves = state.players_by_role(RoleName.WEREWOLF)
    game.chat(wolves[0].player_id, "村人2を吊ろう", "wolf")
    state.pending_votes["p0"] = "p2"
    state.pending_attack = (wolves[0].player_id, "p2")
    state.divine_records.append(DivineRecord("p3", "p2", 0, True))
    assert bots._assessment("p1") == baseline
    game.chat("p0", "村人2を吊ろう")
    assert bots._assessment("p1")[0].public_suspicion["p2"] > 0
    game.chat("p0", "吊り先を撤回")
    assert bots._assessment("p1") == baseline


def test_seer_checks_own_verdict_while_wolf_avoids_an_ally() -> None:
    game = game_with_actor(RoleName.SEER)
    bots = HistoryBots(game, 2)
    wolves = game.state.players_by_role(RoleName.WEREWOLF)
    wolf, ally = wolves[0].player_id, wolves[1].player_id
    innocent = game.state.players_by_role(RoleName.VILLAGER)[0].player_id
    game.state.divine_records.append(DivineRecord("p1", ally, 0, True))
    game.public_result(innocent, "seer", ally, False)
    assert bots._assessment("p1")[0].wolf_certainty[ally] == RoleCertainty.CONFIRMED
    assert bots._suspect("p1", [ally, innocent]) == ally
    assert bots._suspect(wolf, [ally, innocent]) == innocent
    assert not bots.decisions


def test_review_matches_night_actions_and_runoff_ballots() -> None:
    game = game_with_actor(RoleName.SEER)
    bots = HistoryBots(game, 5)
    state = game.state
    game.start_game()
    bots.night()
    assert state.pending_divine is not None
    assert len(bots.decisions) == 1
    item = bots.decisions[0]
    assert item["action"] == "divine"
    assert (item["actor"], item["target"]) == state.pending_divine
    assert item["target"] not in ("p0", state.first_victim_id)
    game.resolve_night()
    game.start_discussion()
    game.end_discussion()
    state.vote_round = 2
    state.phase = Phase.RUNOFF
    state.runoff_candidates = state.alive_ids()[:2]
    bots.vote()
    before = len(bots.decisions)
    bots.vote()
    assert len(bots.decisions) == before == len(state.pending_votes) + 1
    for decision in bots.decisions[1:]:
        assert decision["phase"] == "runoff"
        assert decision["round"] == 2
        assert decision["reason"]
        assert decision["actor"] != "p0"
        assert decision["target"] == state.pending_votes[str(decision["actor"])]
        assert decision["target"] in state.runoff_candidates
    assert "mock_decisions" not in game.get_player_view("p0")
