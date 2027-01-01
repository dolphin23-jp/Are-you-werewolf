"""Offline exchanges, actual tie-breaks, source corrections and seat isolation."""

import pytest

from app.ai.reasoning.belief.traits import TRAIT_PROFILES
from app.ai.reasoning.belief.utility import RoleCertainty
from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, ChatMessage, VoteRecord
from app.pages.bots import Bots
from app.pages.exchange import Exchange
from app.pages.history_bots import HistoryBots
from app.pages.session import _Session


def table(kind: type[Bots] = Bots, seed: int = 0) -> Bots:
    specs = [PlayerSpec(f"p{i}", f"席{i}", i == 0) for i in range(17)]
    game = GameController("unit", specs, seed=7, forced_roles={"p1": RoleName.VILLAGER})
    game.state.day = game.state.vote_round = 1
    game.state.phase = Phase.DISCUSSION
    return kind(game, seed)


@pytest.mark.parametrize(("kind", "seed"), [(Bots, 0), (HistoryBots, 3)])
def test_real_ballot_changes_and_is_traceable(kind: type[Bots], seed: int) -> None:
    bots = table(kind, seed)
    candidates = ["p2", "p3"]
    assert bots._suspect("p1", candidates) == "p3"
    source = bots.game.chat("p0", "席2が怪しい")
    bots.state.phase = Phase.VOTING
    assert bots._suspect("p1", candidates) == "p2"
    audit = bots.debate.reviews[-1]
    assert (audit["baseline"], audit["target"]) == ("p3", "p2")
    assert source in str(audit["summary"])
    if isinstance(bots, HistoryBots):
        assert source in str(bots.decisions[-1]["inference"])
    with pytest.raises(ValueError):
        bots.debate.export()


def test_replies_retraction_and_noise_are_not_independent_votes() -> None:
    bots = table()
    s, d = bots.state, bots.debate
    s.chat_log.append(ChatMessage("private", "p4", "席2は怪しい", ChatChannel.WOLF, 1))
    for text in ("「席2は怪しい」", "席2は怪しい？", "席2を吊るなら", "コーヒー飲む？"):
        bots.game.chat("p0", text)
    assert not d.active()
    mid = bots.game.chat("p0", "席2は怪しい")
    bots.game.chat("p0", "席2は怪しい")
    assert len(d.active()) == 1
    bots.game.chat("p4", "反対", reply_to=mid, quote="席3が怪しい")
    assert d.active()[-1].target == "p2" and d.active()[-1].direction == -1
    bots.game.chat("p0", "撤回")
    assert not d.active()
    assert all(p.message_id != "private" for p in d.positions)


def test_traits_change_soft_weights_but_not_solver_or_shortlist() -> None:
    bots = table()
    seat = bots.reasoning.think("p1")
    scores = {"p2": 1.0, "p3": 1.0}
    bots.game.chat("p0", "席2が怪しい")
    seat.traits = TRAIT_PROFILES["sceptic"]
    assert bots.debate.compare(seat, "p3", scores, scores).choice == "p3"
    seat.traits = TRAIT_PROFILES["conformist"]
    assert bots.debate.compare(seat, "p3", scores, scores).choice == "p2"
    assert bots.debate.compare(seat, "p3", scores, {"p3": 1.0}).choice == "p3"
    for pid, certainty in [("p3", RoleCertainty.CONFIRMED), ("p2", RoleCertainty.EXCLUDED)]:
        seat.state.private_role_certainties[pid] = certainty
        assert bots.debate.compare(seat, "p3", scores, scores).choice == "p3"
        del seat.state.private_role_certainties[pid]
    for i in range(4, 12):
        bots.game.chat(f"p{i}", "席2を疑ってる")
    wide = {"p2": 0.0, "p3": 1.0}
    assert bots.debate.compare(seat, "p3", wide, wide).choice == "p3"
    assert scores == {"p2": 1.0, "p3": 1.0}


def test_reversal_and_mismatch_use_only_published_statements_and_first_ballot() -> None:
    bots = table()
    old = bots.game.chat("p2", "席3は白い")
    declaration = bots.game.chat("p4", "私は席5に入れる")
    bots.state.day = 2
    bots.state.pending_votes["p2"] = "p4"
    bots.state.vote_records.extend([VoteRecord("p4", "p6", 1, 1), VoteRecord("p4", "p5", 1, 2)])
    bots.game.chat("p2", "席3が怪しい")
    ex = Exchange(bots)
    ex.speaker = "p1"
    turn = ex._open("p2", bots.debate.active())
    assert turn and turn.basis == "意見の反転" and turn.reply_to == old
    turn = ex._open("p4", bots.debate.active())
    assert turn and turn.basis == "発言と初票のずれ" and turn.reply_to == declaration
    assert "席6" in bots.state.chat_log[-1].content


@pytest.mark.parametrize("mode", ["standard", "history"])
def test_thread_uses_public_links_and_leaves_announcements_intact(mode: str) -> None:
    game = _Session("プレイヤー", 37, mode)
    for action in ("start", "resolve-night", "start-discussion"):
        game.dispatch(action, {})
    initial = set(game.speakers)
    while game.spoken < len(game.speakers):
        game.dispatch("discussion-control", {"action": "step"})
        assert game.spoken < 50
    view = game.dispatch("view", {})
    assert "debate" not in view and "debate" not in game.dispatch("debug", {})
    chat = {m["message_id"]: m for m in view["public_chat"]}
    assert initial <= {m["author_id"] for m in chat.values()}
    game.bots.debate.sync()
    replies = [p for p in game.bots.debate.positions if p.intent == "rebut"]
    assert replies
    for p in replies:
        assert p.reply_to in chat and chat[p.message_id]["reply_to"] == p.reply_to
        assert chat[p.reply_to]["author_id"] != p.actor


@pytest.mark.parametrize("mode", ["standard", "history"])
def test_human_question_interrupts_an_exchange_without_wasting_a_turn(mode: str) -> None:
    game = _Session("プレイヤー", 37, mode)
    for action in ("start", "resolve-night", "start-discussion"):
        game.dispatch(action, {})
    game.dispatch("discussion-control", {"action": "pause"})
    while not game.exchange.speaker and game.spoken < len(game.speakers):
        game.dispatch("discussion-control", {"action": "step"})
    assert game.exchange.speaker
    actor = next(pid for pid in game.bots._bots() if pid != game.exchange.speaker)
    before = game.spoken
    source = game.dispatch("chat", {"content": f"@{game.names[actor]} 今は誰が気になる？"})
    game.dispatch("discussion-control", {"action": "step"})
    assert game.spoken == before + 1
    answer = game.game.state.chat_log[-1]
    assert answer.author_id == actor and answer.reply_to == source["message_id"]


def test_actual_vote_influence_can_be_recalled_by_the_voter_next_day() -> None:
    bots = table()
    mid = bots.game.chat("p0", "席2が怪しい")
    bots.state.phase = Phase.VOTING
    choice = bots._suspect("p1", ["p2", "p3"])
    assert choice == "p2"
    bots.state.vote_records.append(VoteRecord("p1", choice, 1, 1))
    bots.state.day = 2
    bots.state.phase = Phase.DISCUSSION
    ex = Exchange(bots)
    ex.speaker = "p4"
    ex.lead = ex.pending = ex._open("p1", bots.debate.active())
    assert ex.lead
    lead_id = ex.lead.message_id
    ex.speaker = "p1"
    ex.speak()
    msg = bots.state.chat_log[-1]
    assert msg.references == [mid] and msg.reply_to == lead_id
    assert "席0" in msg.content and "席2" in msg.content
