"""The same public history should sound different without revealing hidden facts."""

from app.engine.roles import RoleName
from app.engine.speech_events import SpeechEvent, SpeechEventType
from app.engine.state import (
    ChatChannel,
    ChatMessage,
    DivineRecord,
    GameState,
    PlayerState,
    VoteRecord,
)
from app.pages.dialogue import answer_question
from app.pages.voices import tone


def _table() -> GameState:
    names = ["ミナト", "アカリ", "ハルト", "ユイ", "ソウタ", "ミオ", "レン"]
    players = {
        f"p{i}": PlayerState(f"p{i}", name, RoleName.VILLAGER) for i, name in enumerate(names)
    }
    return GameState("synthetic", players, day=2)


def _ask(state: GameState, pid: str, question: str) -> str:
    text = f"{state.players[pid].name}、{question}"
    message = ChatMessage("q", "p0", text, ChatChannel.PUBLIC, state.day)
    answer = answer_question(state, pid, "p4", message, {}, {})
    assert answer is not None
    return answer


def _verdict(actor: str, target: str, black: bool) -> SpeechEvent:
    return SpeechEvent(
        "e2",
        "m2",
        actor,
        SpeechEventType.ABILITY_RESULT,
        1,
        target_id=target,
        role=RoleName.SEER,
        result_is_werewolf=black,
        referenced_day=0,
    )


def test_consistent_voices_restate_a_bluff_using_only_the_announced_result() -> None:
    claims, reports = {}, {}
    for pid in ("p1", "p2", "p3"):
        state = _table()
        state.players[pid].role = RoleName.WEREWOLF
        state.speech_events = [
            SpeechEvent("e1", "m1", pid, SpeechEventType.ROLE_CLAIM, 1, role=RoleName.SEER),
            _verdict(pid, "p4", False),
        ]
        claim = _ask(state, pid, "役職は？")
        report = _ask(state, pid, "なぜソウタを占ったの？")
        assert "占い師" in claim and "人狼" not in claim
        assert "初夜" in report and "ソウタ" in report and "白" in report
        # Neither the real assignment nor an unpublished result can change the answer.
        state.players[pid].role = RoleName.SEER
        state.divine_records.append(DivineRecord(pid, "p4", 0, True))
        assert _ask(state, pid, "役職は？") == claim
        assert _ask(state, pid, "なぜソウタを占ったの？") == report
        claims[tone(pid)], reports[tone(pid)] = claim, report
    for lines in (claims, reports):
        assert len(set(lines.values())) == 3
        assert len(lines["brief"]) < len(lines["plain"])
        assert "です" in lines["polite"] or "ます" in lines["polite"]


def test_public_black_allows_different_defenses_without_disclosing_roles() -> None:
    defenses = set()
    for pid in ("p1", "p2", "p3"):
        state = _table()
        state.speech_events.append(_verdict("p5", pid, True))
        defense = _ask(state, pid, "黒判定に反論はある？")
        assert "ミオ" in defense and "偽物" in defense and "黒" in defense
        state.players[pid].role = RoleName.WEREWOLF
        assert _ask(state, pid, "黒判定に反論はある？") == defense
        assert "明かしていない" in _ask(state, pid, "役職は？")
        defenses.add(defense)
    assert len(defenses) == 3


def test_ballot_answers_keep_all_rounds_and_ignore_private_chat_and_pending_votes() -> None:
    answers = set()
    for pid in ("p1", "p2", "p3"):
        state = _table()
        state.vote_records.append(VoteRecord(pid, "p4", 1, 1))
        question = "昨日の投票理由は？"
        first = _ask(state, pid, question)
        state.pending_votes[pid] = "p6"
        state.chat_log.append(ChatMessage("m1", "p4", "相談", ChatChannel.WOLF, 1))
        assert _ask(state, pid, question) == first
        state.vote_records.extend([VoteRecord(pid, "p5", 1, 2), VoteRecord(pid, "p4", 1, 3)])
        answer = _ask(state, pid, question)
        assert "1回目はソウタ、2回目はミオ、3回目はソウタ" in answer
        assert "決選" in answer and "レン" not in answer
        answers.add(answer)
    assert len(answers) == 3


def test_speakers_refer_to_themselves_in_the_first_person_when_questioning_a_vote() -> None:
    for pid in ("p1", "p2", "p3"):
        state = _table()
        state.vote_records.append(VoteRecord("p4", pid, 1, 1))
        answer = _ask(state, pid, "ソウタが気になる理由は？")
        assert "ソウタ" in answer and "私に" in answer
        assert state.players[pid].name not in answer


def test_polite_voice_does_not_attach_honorifics_to_the_default_human_pronoun() -> None:
    state = _table()
    state.players["p0"].name = "あなた"
    state.vote_records.append(VoteRecord("p1", "p0", 1, 1))
    answer = _ask(state, "p1", "昨日は誰に投票した？")
    assert "あなたに" in answer
