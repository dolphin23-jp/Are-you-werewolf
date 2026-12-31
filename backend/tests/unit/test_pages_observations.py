"""Facts mentioned by the new voices must come from this table's public history."""

from __future__ import annotations

import pytest

from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import DeathCause, DeathRecord, VoteRecord
from app.pages.history_bots import HistoryBots
from app.pages.phrases import PhraseBook, _ballot_line, _overnight, _read
from app.pages.voices import BALLOT_TOPICS, profile


def table() -> tuple[HistoryBots, PhraseBook]:
    game = GameController(
        "local",
        [PlayerSpec(f"p{i}", f"村人{i}", i == 0) for i in range(17)],
        seed=7,
        forced_roles={"p1": RoleName.VILLAGER},
    )
    game.state.phase = Phase.DISCUSSION
    game.state.day = 2
    bots = HistoryBots(game, 42)
    assert bots.book
    return bots, bots.book


def test_opening_and_endgame_do_not_use_the_same_profile() -> None:
    assert profile(1, 16).short > profile(2, 11).short > profile(4, 6).short
    assert profile(1, 16).overnight < profile(2, 10).overnight
    assert profile(1, 16).comparison < profile(4, 6).comparison


def test_death_observation_cannot_leak_how_the_two_victims_died() -> None:
    def line(a: DeathCause, b: DeathCause) -> str:
        bots, book = table()
        bots.state.death_records.extend([DeathRecord("p3", a, 1), DeathRecord("p7", b, 1)])
        result = _overnight(bots, book, "p1")
        assert not _overnight(bots, book, "p2")
        return result

    text = line(DeathCause.ATTACKED, DeathCause.CURSED)
    assert "二人" in text and "村人" not in text
    assert line(DeathCause.CURSED, DeathCause.ATTACKED) == text


def test_the_last_vote_is_not_inferred_from_a_pending_vote() -> None:
    bots, book = table()
    ballots = [VoteRecord("p3", "p4", 1, 1), VoteRecord("p3", "p5", 1, 2)]
    bots.state.pending_votes["p3"] = "p6"
    text = _ballot_line(bots, book, "p1", "p3", ballots, question=False)
    assert "村人4" in text and "村人5" in text and "村人6" not in text
    assert not book.proposals
    assert not book.sources
    assert book.patterns[-1] == {"message_id": "m1", "topic": "switch", "tone": "polite"}


def test_comments_compare_only_still_active_claims() -> None:
    bots, book = table()
    bots.game.co("p3", RoleName.SEER)
    bots.game.public_result("p3", RoleName.SEER, "p4", True)
    assert "村人3" in book.report_comment(bots, "p1", "p4", False, RoleName.SEER)
    bots.game.retract_public_result("p3", RoleName.SEER, "p4", "retraction")
    assert not book.report_comment(bots, "p1", "p4", False, RoleName.SEER)
    assert not _read(bots, book, "p1", "p4")


@pytest.mark.parametrize("topic", BALLOT_TOPICS)
def test_original_ballot_lines_are_binding_and_not_cited_as_archive_quotes(
    monkeypatch: pytest.MonkeyPatch, topic: str
) -> None:
    bots, book = table()

    def propose(pid: str, target: str, _reply: object) -> str:
        return book.say(bots, pid, topic, target)

    monkeypatch.setattr(bots, "_custom_line", propose)
    bots.speak("p1")
    message = bots.state.chat_log[-1]
    promised = bots.declared_votes["p1"]
    assert bots.state.players[promised].name in message.content
    assert book.proposals[message.message_id] == promised
    assert not book.sources
    assert bots._calls("p2")["p1"][0] == promised
    bots.state.phase = Phase.VOTING
    assert bots._suspect("p1", bots.state.votable_ids("p1")) == promised
