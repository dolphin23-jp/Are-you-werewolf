"""Cross-phase regressions from the council playtests."""

from typing import Any

import pytest

from app.pages.session import _Session


def start(seed: int) -> _Session:
    g = _Session("あなた", seed, "history")
    g.dispatch("start", {})
    return g


def say(g: _Session, text: str, channel: str = "public") -> str:
    return str(g.dispatch("chat", {"content": text, "channel": channel})["message_id"])


def discussion(g: _Session) -> dict[str, Any]:
    g.dispatch("resolve-night", {})
    g.dispatch("start-discussion", {})
    for _ in range(32):
        g.dispatch("discussion-control", {"action": "step"})
    return g.dispatch("view", {})


def night(g: _Session) -> None:
    discussion(g)
    g.dispatch("end-discussion", {})
    while g.game.state.phase in ("voting", "runoff"):
        g.dispatch("vote", {"target_id": g.game.state.votable_ids("p0")[0]})
    g.dispatch("start-night", {})


@pytest.mark.parametrize(
    "plan,co,partner", [("潜伏", False, False), ("片方CO", True, False), ("両方CO", True, True)]
)
def test_mason_agreement(plan: str, co: bool, partner: bool) -> None:
    g = start(1)
    say(g, plan + "。指定：アカリ。質問：ハルト", "freemason")
    v = discussion(g)
    mate = v["allies"][0]
    assert any(x["player_id"] == mate for x in v["co_declarations"]) == co
    assert any(x["claimant_id"] == mate for x in v["freemason_partner_claims"]) == partner
    assert any(
        x["author_id"] == mate and "ハルト、今は誰" in x["content"] for x in v["public_chat"]
    )
    g.dispatch("end-discussion", {})
    g.dispatch("vote", {"target_id": "p1"})
    assert any(x.voter_id == mate and x.target_id == "p1" for x in g.game.state.vote_records)


@pytest.mark.parametrize("command", ["反対", "explicit"])
def test_pack_objection(command: str) -> None:
    g = start(3)
    night(g)
    s = g.game.state
    alpha = g.game.alpha_wolf_id
    target = s.pack_candidates[(1, alpha)]
    name = g.names[target]
    say(g, command if command == "反対" else f"{name}は噛まないで。", "wolf")
    assert target in g.dispatch("view", {})["counsel"]["avoid"]
    g.dispatch("resolve-night", {})
    v = g.dispatch("view", {})
    assert v["your_pack_attacks"][0]["target_id"] != target
    assert not v["counsel"]["avoid"]
    assert "反対" in v["counsel"]["notes"][1][-1]


def test_pack_role_and_ballot() -> None:
    g = start(3)
    say(g, "ツムギが占いを騙る", "wolf")
    say(g, "身内切り：レン", "wolf")
    v = discussion(g)
    assert any(
        x["player_id"] == "p11" and x["claimed_role"] == "seer" for x in v["co_declarations"]
    )
    g.dispatch("end-discussion", {})
    g.dispatch("vote", {"target_id": "p6"})
    assert any(x.voter_id == "p11" and x.target_id == "p6" for x in g.game.state.vote_records)


def test_reply_order() -> None:
    g = start(2)
    discussion(g)
    before = g.dispatch("view", {})
    assert "counsel" not in before
    ids = [
        say(g, t)
        for t in ["アカリ、誰を疑ってる？", "アカリ、占い師を誰と見てる？", "ミオ、誰が真占い？"]
    ]
    for i in range(3):
        assert [x["source"] for x in g.dispatch("view", {})["outgoing_questions"]] == ids[i:]
        g.dispatch("discussion-control", {"action": "step"})
    after = g.dispatch("view", {})
    assert not after["outgoing_questions"]
    assert [m["reply_to"] for m in after["public_chat"][-3:]] == ids
    assert "判定" in after["public_chat"][-2]["content"]


def test_no_duplicate_names() -> None:
    with pytest.raises(ValueError, match="使用中"):
        _Session("カイト", 2, "history")
