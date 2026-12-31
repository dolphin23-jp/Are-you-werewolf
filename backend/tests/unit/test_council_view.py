from app.engine.roles import RoleName
from tests.conftest import make_controller


def test_pack_alone_knows_the_alpha_including_after_the_first_vote() -> None:
    game = make_controller()
    game.start_game()
    state = game.state
    old_alpha = game.alpha_wolf_id
    wolves = [p.player_id for p in state.players_by_role(RoleName.WEREWOLF)]
    for player_id in [*state.players, "unknown"]:
        view = game.get_player_view(player_id)
        if player_id in wolves:
            assert view["alpha_wolf_id"] == old_alpha
            assert view["is_alpha_wolf"] == (old_alpha == player_id)
        else:
            assert "alpha_wolf_id" not in view
            assert "is_alpha_wolf" not in view
        if view["your_role"] == RoleName.SEER:
            assert view["first_victim_id"] == state.first_victim_id
        else:
            assert view["first_victim_id"] is None
    game.resolve_night()
    game.start_discussion()
    game.end_discussion()
    for player in state.alive_ids():
        game.vote(
            player, old_alpha if player != old_alpha else next(w for w in wolves if w != old_alpha)
        )
    game.resolve_votes()
    assert game.alpha_wolf_id != old_alpha
    for wolf in wolves:
        assert game.get_player_view(wolf)["alpha_wolf_id"] == game.alpha_wolf_id
        assert game.get_player_view(wolf)["is_alpha_wolf"] == (game.alpha_wolf_id == wolf)


def test_protecting_the_interactive_seat_changes_only_a_scripted_opening_loss() -> None:
    game = make_controller()
    game.start_game()
    first = game.state.first_victim_id
    assert first
    protected = make_controller()
    protected.start_game(protect_first_night=first)
    assert protected.state.first_victim_id != first
    protected.resolve_night()
    assert protected.state.players[first].alive
    other = make_controller()
    other.start_game(protect_first_night=game.alpha_wolf_id)
    assert other.state.first_victim_id == first
