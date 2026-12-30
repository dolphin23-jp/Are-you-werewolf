from app.ai.reaction_context import Line, adjusted, current, scenes
from app.ai.reaction_rates import DELTAS
from app.ai.speech_context import response_biases
from app.engine.roles import RoleName as R
from app.engine.state import ChatChannel, ChatMessage
from tests.conftest import make_controller


def test_overlap_and_expiration():
    lines = [
        Line.make("甲", t) for t in ("乙●", "指定：乙", "丙が怪しい", "乙の発言が矛盾してる笑")
    ]
    for true, key in [(True, "true_seer"), (False, "false_seer")]:
        ev = scenes(lines, "乙", True, true, ("丙",), True, 6)
        assert set(ev) == {
            "black",
            "designated",
            "contradiction",
            "partner",
            "endgame",
            "social",
            "miss",
            key,
        }
        row = adjusted((0.1, 0.1, 0.1, 0.7, 0.5), ev, DELTAS)
        assert abs(sum(row[:4]) - 1) < 1e-8 and abs(row[-1]) <= 0.12
    assert not scenes(lines + [Line.make("乙", "違う")], "乙", True, True, ("丙",), False, 7)


def test_only_known_mates_and_public_lines():
    s = make_controller(seed=4).state
    s.day = 2
    s.players["p2"].role = R.WEREWOLF
    s.players["p1"].role = R.WEREWOLF
    m = ChatMessage("1", "p3", s.players["p2"].name + "が怪しい", ChatChannel.WOLF, 2)
    assert not current(s, "p1", [m])
    m.channel = ChatChannel.PUBLIC
    assert "partner" in current(s, "p1", [m])
    assert response_biases(s, "p1", [m])[-1] != 0
    s.players["p1"].role = R.SEER
    before = response_biases(s, "p1", [m])
    assert before[-1] == 0
    s.players["p2"].role = R.SEER
    assert before == response_biases(s, "p1", [m])
