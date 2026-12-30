"""The static game should be playable without provider libraries or network access."""

from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import ChatChannel
from app.pages.bots import Bots


def test_browser_bots_finish_games_and_leave_human_actions_alone() -> None:
    specs = [PlayerSpec(f"p{i}", f"Player{i}", i == 0) for i in range(17)]
    for seed, role in enumerate(RoleName):
        game = GameController("local", specs, seed, forced_roles={"p0": role})
        bots = Bots(game, seed)
        game.start_game()
        state = game.state
        while state.phase != Phase.GAME_OVER:
            assert state.day < 17
            if state.phase == Phase.NIGHT:
                bots.night()
                if state.day == 0:
                    assert state.pending_attack is None and state.pending_guard is None
                    if state.pending_divine:
                        assert "p0" not in state.pending_divine
                if state.day and game.alpha_wolf_id == "p0" and state.players["p0"].alive:
                    assert state.pending_attack is None
                    victim = next(p for p in state.alive_players() if p.role != RoleName.WEREWOLF)
                    game.submit_night_action("p0", "attack", victim.player_id)
                game.resolve_night()
            elif state.phase == Phase.DAWN:
                game.start_discussion()
                for pid in bots.discussion():
                    assert pid != "p0" and state.players[pid].alive
                    before = len(state.chat_log)
                    bots.speak(pid)
                    assert len(state.chat_log) == before + 1
                    assert state.chat_log[-1].channel == ChatChannel.PUBLIC
                    assert state.chat_log[-1].author_id == pid
                game.end_discussion()
            elif state.phase in (Phase.VOTING, Phase.RUNOFF):
                bots.vote()
                assert "p0" not in state.pending_votes
                if state.players["p0"].alive:
                    game.vote("p0", state.votable_ids("p0")[0])
                assert len(state.pending_votes) == len(state.alive_players())
                game.resolve_votes()
            else:
                assert state.phase == Phase.VOTE_RESULT
                game.start_night()

        assert state.winner or state.is_draw
        for claim in state.public_result_claims:
            source = next(m for m in state.chat_log if m.message_id == claim.source_message_id)
            assert source.author_id == claim.claimant_id
            assert source.day == claim.day
            assert claim.referenced_day == source.day - 1
            if state.players[claim.claimant_id].role == RoleName.SEER:
                assert any(
                    r.day == claim.referenced_day
                    and r.target_id == claim.target_id
                    and r.is_werewolf == claim.is_werewolf
                    for r in state.divine_records
                )
