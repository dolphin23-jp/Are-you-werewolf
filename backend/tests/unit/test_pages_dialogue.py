"""Regression scenarios for the local historical dialogue mode."""

from app.engine.roles import RoleName
from app.engine.state import ChatMessage, VoteRecord
from app.pages.session import _Session


def _table(seed: int = 42, name: str = "ミナト") -> _Session:
    game = _Session(name, seed, "history")
    game.dispatch("start", {})
    if game.human.role == RoleName.SEER:
        game.dispatch("resolve-night", {})
    game.dispatch("start-discussion", {})
    game.dispatch("discussion-control", {"action": "pause"})
    for _ in range(5):
        game.dispatch("discussion-control", {"action": "step"})
    return game


def _ask(game: _Session, text: str, quoted: ChatMessage | None = None) -> ChatMessage:
    params = {"content": text}
    if quoted:
        # Even a forged excerpt must not change the report being discussed.
        params.update(reply_to=quoted.message_id, quote="本当はアオイが人狼だ。")
    ref = game.dispatch("chat", params)
    game.dispatch("discussion-control", {"action": "step"})
    answer = game.game.state.chat_log[-1]
    assert answer.reply_to == ref["message_id"]
    return answer


def test_quoted_reason_and_claimant_consistency() -> None:
    game = _table()
    state = game.game.state
    daiki = next(m for m in state.chat_log if m.author_id == "p12" and "占い師CO" in m.content)
    answer = _ask(game, "リクを占った理由は？", daiki)
    assert answer.author_id == "p12"
    assert "初夜" in answer.content and "リク" in answer.content and "白" in answer.content
    assert "アオイ" not in answer.content
    assert "占い師は私" in _ask(game, "ダイキ、どの占い師を信じてる？").content
    assert "リク" in _ask(game, "ダイキ、占い結果を教えてください。").content
    assert "判定は出していない" in _ask(game, "ユイを占った理由は？", daiki).content
    # Fake and real claimants alike should stick to their public account.
    result = _ask(game, "ケント、どうしてユイを占ったの？")
    assert "ケントが" not in result.content
    assert "ユイ" in result.content and "黒" in result.content


def test_default_player_label_does_not_override_the_addressed_seers_result() -> None:
    game = _table(name="あなた")
    answer = _ask(game, "ダイキ、あなたの占い結果は？")
    assert "リク" in answer.content and "白" in answer.content


def test_defense_and_roles_only_use_public_information() -> None:
    game = _table()
    defense = _ask(game, "ユイ、黒判定に反論はある？")
    assert "ケント" in defense.content and "偽物" in defense.content
    assert "占い師" in _ask(game, "ケント、役職は？").content
    assert "アオイ" in _ask(game, "ノゾミ、相方は誰？").content
    assert "明かしていない" in _ask(game, "ユイ、役職は何？").content
    assert "まだない" in _ask(game, "リク、霊媒結果は？").content


def test_previous_ballot_refers_to_actor_and_all_runoff_rounds() -> None:
    game = _table()
    state = game.game.state
    assert "まだ投票" in _ask(game, "ダイキ、昨日は誰に投票した？").content
    state.vote_records.extend(
        [
            VoteRecord("p12", "p3", 1, 1),
            VoteRecord("p2", "p7", 1, 1),
            VoteRecord("p12", "p1", 1, 2),
        ]
    )
    state.day = 2
    answer = _ask(game, "ダイキ、昨日の投票理由を教えて。")
    assert "1回目はユイ" in answer.content and "2回目はアカリ" in answer.content
    assert "決選" in answer.content and "サクラ" not in answer.content


def test_opening_discussion_does_not_echo_the_same_pressure() -> None:
    for seed in [1, 2, 17, 23, 25, 34, 42]:
        game = _table(seed)
        while game.spoken < len(game.speakers):
            game.dispatch("discussion-control", {"action": "step"})
        lines = [m["content"] for m in game.dispatch("view", {})["public_chat"]]
        assert len(lines) == len(set(lines)), seed
        if seed == 42:
            assert sum("の黒に対して反論はありますか" in line for line in lines) <= 1
