"""The role journal must be usable without the unfiltered debug endpoint."""

import pytest

from app.engine.game import GameError
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.pages.session import _Session
from tests.conftest import make_controller


def test_night_logs_are_resolved_role_scoped_and_do_not_reveal_causes() -> None:
    game = make_controller()
    state = game.state
    hunter = state.players_by_role(RoleName.HUNTER)[0].player_id
    medium = state.players_by_role(RoleName.MEDIUM)[0].player_id
    seer = state.players_by_role(RoleName.SEER)[0].player_id
    mason = state.players_by_role(RoleName.FREEMASON)[0].player_id
    wolf = game.alpha_wolf_id
    mate = next(
        p.player_id for p in state.players_by_role(RoleName.WEREWOLF) if p.player_id != wolf
    )
    first, executed, target, other = state.players_by_role(RoleName.VILLAGER)[:4]
    game.start_game()
    state.first_victim_id = first.player_id
    game.chat(mason, "相談", "freemason")
    game.submit_night_action(seer, "divine", wolf)
    assert game.get_player_view(seer)["last_resolved_night"] is None
    assert not game.get_player_view(seer)["your_divine_results"]
    game.resolve_night()
    assert game.get_player_view(seer)["your_divine_results"][0]["day"] == 0
    game.chat(mate, f"襲撃先：{other.name}", "wolf")
    game.start_discussion()
    game.end_discussion()
    for actor in state.alive_ids():
        game.vote(actor, executed.player_id if actor != executed.player_id else wolf)
    game.resolve_votes()
    game.start_night()
    game.submit_night_action(hunter, "guard", target.player_id)
    with pytest.raises(GameError):
        game.resolve_night()  # A failed resolution must not mark this night complete.
    assert game.get_player_view(hunter)["last_resolved_night"] == 0
    assert not game.get_player_view(hunter)["your_guard_records"]
    game.submit_night_action(wolf, "attack", target.player_id)
    assert not game.get_player_view(wolf)["your_pack_attacks"]
    game.resolve_night()

    assert state.phase == Phase.DAWN
    assert target.alive
    for player_id in [*state.players, "unknown"]:
        view = game.get_player_view(player_id)
        assert view["last_resolved_night"] == 1
        assert bool(view["your_divine_results"]) == (player_id == seer)
        assert bool(view["your_medium_results"]) == (player_id == medium)
        assert bool(view["your_guard_records"]) == (player_id == hunter)
        if view["your_role"] == RoleName.WEREWOLF:
            assert view["your_pack_candidates"] == [
                {"day": 1, "wolf_id": mate, "target_id": other.player_id}
            ]
            assert view["your_pack_attacks"] == [
                {"day": 1, "wolf_id": wolf, "target_id": target.player_id}
            ]
            assert {m["phase"] for m in view["private_chat"]} == {"dawn"}
        else:
            assert view["your_pack_attacks"] == view["your_pack_candidates"] == []
            if view["your_role"] == RoleName.FREEMASON:
                assert {m["phase"] for m in view["private_chat"]} == {"night"}
            else:
                assert view["private_chat"] == []
    assert game.get_player_view(hunter)["your_guard_records"] == [
        {"day": 1, "hunter_id": hunter, "target_id": target.player_id}
    ]
    result = game.get_player_view(medium)["your_medium_results"][0]
    assert result["day"] == 1 and result["target_id"] == executed.player_id
    game.start_discussion()
    game.end_discussion()
    game.resolve_votes()  # Empty ballot ends the game without resolving a second night.
    debug = game.get_debug_view()
    assert debug["phase"] == "game_over" and debug["last_resolved_night"] == 1
    assert debug["attack_records"][0]["succeeded"] is False
    assert debug["pack_candidates"] == game.get_player_view(wolf)["your_pack_candidates"]
    assert [m["phase"] for m in debug["chat_log"]] == ["night", "dawn"]


@pytest.mark.parametrize("mode", ["standard", "history"])
def test_pages_wolf_chat_keeps_suggestions_separate_from_the_attack(mode: str) -> None:
    table = _Session("ミナト", 3, mode)
    table.dispatch("start", {})
    assert table.dispatch("view", {})["last_resolved_night"] is None
    table.dispatch("resolve-night", {})
    assert table.dispatch("view", {})["last_resolved_night"] == 0
    table.dispatch("start-discussion", {})
    table.dispatch("chat", {"content": "襲撃先：ソウタ", "channel": "wolf"})
    view = table.dispatch("view", {})
    suggestion = {"day": 1, "wolf_id": "p0", "target_id": "p4"}
    assert suggestion in view["your_pack_candidates"]
    assert view["your_pack_attacks"] == []
    table.dispatch("chat", {"content": "襲撃先を撤回します。", "channel": "wolf"})
    assert suggestion not in table.dispatch("view", {})["your_pack_candidates"]
    table.dispatch("chat", {"content": "ソウタを噛もう", "channel": "wolf"})
    table.dispatch("end-discussion", {})
    state = table.game.state
    while state.phase in (Phase.VOTING, Phase.RUNOFF):
        table.dispatch("vote", {"target_id": state.votable_ids("p0")[0]})
    table.dispatch("start-night", {})
    assert table.dispatch("view", {})["your_pack_attacks"] == []
    table.dispatch("resolve-night", {})
    view = table.dispatch("view", {})
    assert suggestion in view["your_pack_candidates"]
    assert view["your_pack_attacks"][0]["target_id"] == state.attack_records[0].target_id
    assert "succeeded" not in view["your_pack_attacks"][0]
