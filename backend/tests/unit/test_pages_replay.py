"""Input and spectator regressions from the Pages playtests."""

from typing import Any

from app.engine.phases import Phase
from app.engine.state import ChatChannel
from app.pages.history_bots import HistoryBots
from app.pages.session import _Session


def _table(seed: int = 2) -> _Session:
    table = _Session("ミナト", seed, "history")
    table.dispatch("start", {})
    table.dispatch("resolve-night", {})
    table.dispatch("start-discussion", {})
    table.dispatch("discussion-control", {"action": "pause"})
    return table


def test_withdrawal_changes_live_board_not_chat_history() -> None:
    table = _table()
    state = table.game.state
    assert isinstance(table.bots, HistoryBots)

    def send(text: str) -> dict[str, Any]:
        table.dispatch("chat", {"content": text})
        return table.dispatch("view", {})

    assert send("今日はダイキを吊ろう。")["mock_proposal"] == "p12"
    assert send("吊り先を撤回します。")["mock_proposal"] is None
    assert "p12" not in table.bots._assessment("p9")[0].public_suspicion
    assert send("指定：ダイキ")["mock_proposal"] == "p12"
    assert send("指定を取り消します。")["mock_proposal"] is None
    first = send("占い師CO、昨夜はダイキを占って黒でした。")
    assert "ダイキは黒" in first["mock_notice"]["text"]
    assert any(r.claimant_id == "p0" and r.is_werewolf for r in state.public_result_claims)
    send("訂正。ダイキは白でした。")
    assert not any(r.claimant_id == "p0" and r.is_werewolf for r in state.public_result_claims)
    send("ハルトは黒。")
    send("ダイキの判定を撤回します。")
    assert [r.target_id for r in state.public_result_claims if r.claimant_id == "p0"] == ["p2"]
    end = send("COを撤回します。")
    assert not any(r.claimant_id == "p0" for r in state.public_result_claims)
    assert not any(c.player_id == "p0" for c in state.co_declarations)
    assert "p2" not in table.bots._assessment("p9")[0].public_suspicion
    assert any("ダイキを占って黒" in m["content"] for m in end["public_chat"])


def test_ordinary_remarks_are_not_claims_or_withdrawals() -> None:
    table = _table()
    for text in ("指定：ダイキ", "指定を撤回しないで。", "占い師CO。", "ダイキは黒ですか？"):
        table.dispatch("chat", {"content": text})
    assert table.dispatch("view", {})["mock_proposal"] == "p12"
    assert not any(r.claimant_id == "p0" for r in table.game.state.public_result_claims)


def test_spectator_advance_preserves_remaining_speeches_and_ballots() -> None:
    def play(fast: bool) -> dict[str, Any]:
        table = _table()
        # Reproduce the first spectated day after the human has dropped out.
        table.human.alive = False
        table.paused = False
        if fast:
            table.dispatch("end-discussion", {})
        else:
            while table.game.state.phase == Phase.DISCUSSION:
                table._poll(table.due + 1)
        result = table.dispatch("debug", {})
        result.pop("session_id")
        return result

    regular = play(False)
    assert len(regular["chat_log"]) > 15
    assert regular["vote_records"]
    assert play(True) == regular


def test_first_ballot_does_not_inherit_yesterdays_runoff() -> None:
    table = _Session("ミナト", 2, "history")
    table.dispatch("start", {})
    table.dispatch("resolve-night", {})
    table.game.state.vote_round = 3
    table.game.state.runoff_candidates = ["p2", "p5"]
    table.dispatch("start-discussion", {})
    assert table.game.state.vote_round == 1
    assert not table.game.state.runoff_candidates


def test_pack_feedback_and_retraction_are_private_and_expire() -> None:
    table = _table(3)
    bots = table.bots
    assert isinstance(bots, HistoryBots)
    state = table.game.state
    before = table.dispatch("view", {})["public_chat"]
    question = table.dispatch(
        "chat", {"content": "今夜はソウタを襲いたい。どう思う？", "channel": "wolf"}
    )
    assert bots.pack_target == "p4"
    reply = state.chat_log[-1]
    assert reply.channel == ChatChannel.WOLF
    assert reply.reply_to == question["message_id"]
    assert "ソウタ" in reply.content
    assert table.dispatch("view", {})["public_chat"] == before
    table.dispatch("chat", {"content": "襲撃先を撤回します。", "channel": "wolf"})
    assert bots.pack_target is None
    table.dispatch("chat", {"content": "レンを襲おう", "channel": "wolf"})
    assert bots.pack_target is None
    table.dispatch("chat", {"content": "襲撃先：ソウタ", "channel": "wolf"})
    table.dispatch("end-discussion", {})
    while state.phase in (Phase.VOTING, Phase.RUNOFF):
        table.dispatch("vote", {"target_id": state.votable_ids("p0")[0]})
    table.dispatch("start-night", {})
    assert bots.pack_target == "p4"
    assert state.pending_attack is None
    assert not any(m["action"] == "attack" for m in bots.decisions)
    table.dispatch("resolve-night", {})
    assert bots.pack_target is None
    assert any(m["action"] == "attack" for m in bots.decisions)
