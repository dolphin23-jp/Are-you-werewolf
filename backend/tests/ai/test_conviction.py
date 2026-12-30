from types import SimpleNamespace

from app.ai.conversation import Conversation
from app.ai.conviction import Conviction, retention
from app.ai.personalities import PERSONALITIES
from app.ai.reasoning.belief.traits import TRAIT_PROFILES, CognitiveTraits
from app.ai.reasoning.solver.backend import LabelledConstraint, RoleIs
from app.ai.reasoning.solver.z3_backend import Z3ConstraintBackend
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, ChatMessage, VoteRecord
from tests.conftest import make_controller


def setup_board():
    state = make_controller(seed=4).state
    state.day = 2
    state.phase = Phase.DISCUSSION
    state.players["p1"].role = RoleName.VILLAGER
    state.vote_records.append(VoteRecord("p1", "p2", 1, 1))
    return state, Z3ConstraintBackend(state.alive_ids(), [])


def test_calibration_and_commitment():
    assert retention(CognitiveTraits(), False, 0) == 384 / 1213
    assert retention(CognitiveTraits(), True, 0) == 392 / 465
    assert retention(CognitiveTraits(), False, 0, endgame=True) == 52 / 101
    firm = TRAIT_PROFILES["stubborn"]
    assert (
        retention(firm, False, 1)
        > retention(firm, False, 0)
        > retention(TRAIT_PROFILES["impulsive"], False, 0)
    )
    memory = Conviction(4)
    memory.remember("p1", 1, "p3")
    memory.remember("p1", 2, "p3")
    assert memory.reads["p1"] == (2, "p3", 1)
    memory.remember("p1", 2, "p4")
    assert memory.reads["p1"] == (2, "p4", 0)


def test_vote_is_not_private_read_and_disproof_beats_stubbornness():
    state, solver = setup_board()
    memory = Conviction(4)
    memory.remember("p1", 1, "p3")
    traits = TRAIT_PROFILES["stubborn"]
    note = memory.note(state, "p1", traits, solver)
    assert state.players["p3"].name in note and state.players["p2"].name in note
    state.players["p3"].role = RoleName.WEREWOLF
    state.chat_log.append(ChatMessage("a", "p3", "違うよ", "wolf", 2))
    assert memory.note(state, "p1", traits, solver) == note
    known = Z3ConstraintBackend(
        state.alive_ids(), [LabelledConstraint("known", RoleIs("p3", RoleName.VILLAGER), "private")]
    )
    assert "訂正" in memory.note(state, "p1", traits, known)
    state.phase = Phase.RUNOFF
    state.runoff_candidates = ["p4", "p5"]
    assert not memory.note(state, "p1", traits, solver)
    state.vote_records.append(VoteRecord("p1", "p4", 2, 1))
    assert state.players["p4"].name in memory.note(state, "p1", traits, solver)


def test_objection_and_response_are_specific_to_the_recipient():
    state, solver = setup_board()
    state.chat_log.extend(
        [
            ChatMessage("1", "p1", "票替えが気になる", ChatChannel.PUBLIC, 2),
            ChatMessage("2", "p3", "むしろ逆じゃない？", ChatChannel.PUBLIC, 2, reply_to="1"),
        ]
    )
    memory = Conviction(9)
    assert "譲れない" in memory.note(state, "p1", TRAIT_PROFILES["stubborn"], solver)
    assert "どの指摘" in memory.note(state, "p1", TRAIT_PROFILES["conformist"], solver)
    (cue,) = Conversation(4).select(
        state,
        SimpleNamespace(speech_counts={}, outputs=[]),
        {"p1": PERSONALITIES[0]},
        ["p1"],
        {"p1": "p2"},
    )
    assert "説得" in cue.angle and cue.source.message_id == "2"
    assert cue.focus == state.players["p2"].name and not cue.short
