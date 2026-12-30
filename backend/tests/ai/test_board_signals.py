"""Regression cases for the public-only replay path."""

from app.ai.board_signals import cut_signals, signals
from app.ai.progression import cut_now
from app.ai.reasoning.belief.engine import BeliefEngine
from app.ai.reasoning.belief.traits import TRAIT_PROFILES
from app.ai.reasoning.facts import PublicFactLedger
from app.ai.reasoning.observations import ObservationSet
from app.ai.reasoning.perspectives import GenericVillagerPerspective
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import VoteRecord
from tests.ai.test_progression import board


def test_previous_votes_can_split_an_otherwise_equal_board():
    s, _ = board(12)
    s.vote_records.extend(
        [VoteRecord("p1", "p2", 2, 1), VoteRecord("p5", "p3", 2, 1), VoteRecord("p6", "p3", 2, 1)]
    )
    # The highest vote getter was executed. Compare the two surviving runners-up.
    s.vote_records.extend(VoteRecord(p, "p14", 2, 1) for p in ("p7", "p8", "p9"))
    view = GenericVillagerPerspective("p1")

    def choice(style):
        b = BeliefEngine("p1", view, TRAIT_PROFILES[style])
        b.observe(PublicFactLedger(s), observations=ObservationSet.from_state(s))
        return b.state.current_execution_target

    assert choice("stubborn") == "p2"
    assert choice("conformist") == "p3"


def test_cut_depends_on_evidence_at_fixed_size_and_day():
    s, _ = board(12)
    for pid in ("p2", "p3", "p4"):
        s.append_speech_event(pid, E.ROLE_CLAIM, role=R.SEER)
    traits = TRAIT_PROFILES["evidence_driven"]

    def cut():
        return cut_now(3, 3, 1, traits, True, state=s)

    assert not cut()
    orig = signals(s), cut_signals(s)
    s.players["p2"].role = R.WEREWOLF
    s.pending_votes["p1"] = "p2"
    assert orig == (signals(s), cut_signals(s))
    s.vote_records.extend(VoteRecord(p, "p2", 2, 1) for p in ("p1", "p5", "p6", "p7", "p8"))
    assert cut()


def test_calls_are_public_current_and_one_per_speaker():
    from app.ai.board_signals import proposals
    from app.engine.state import ChatChannel, ChatMessage

    s, _ = board(12)
    s.append_speech_event("p4", E.ROLE_CLAIM, role=R.FREEMASON)
    s.chat_log = [
        ChatMessage("1", "p4", "指定：Player2", ChatChannel.PUBLIC, 3),
        ChatMessage("2", "p4", "指定：Player3", ChatChannel.PUBLIC, 3),
        ChatMessage("3", "p7", "Player3吊り", ChatChannel.PUBLIC, 3),
        ChatMessage("4", "p7", "Player3吊り", ChatChannel.PUBLIC, 3),
        ChatMessage("5", "p8", "Player2吊り", ChatChannel.WOLF, 3),
        ChatMessage("6", "p1", "Player2吊り", ChatChannel.PUBLIC, 3),
        ChatMessage("7", "p9", "Player2吊り", ChatChannel.PUBLIC, 2),
        ChatMessage("8", "p5", "Player2吊りたくない", ChatChannel.PUBLIC, 3),
    ]
    assert proposals(s, "p1") == {"p3": 3}
