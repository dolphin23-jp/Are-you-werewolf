from app.ai.speech_context import situation, tendencies
from app.ai.speech_rates import RATES
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from tests.conftest import make_controller


def test_context_uses_only_public_position():
    s = make_controller(seed=4).state
    s.day = 2
    first = tendencies(s, "p1", [])
    s.players["p1"].role = R.WEREWOLF
    assert tendencies(s, "p1", []) == first
    s.append_speech_event("p1", E.ROLE_CLAIM, role=R.FREEMASON)
    public = tendencies(s, "p1", [])
    assert public != first
    assert max(map(abs, public)) <= 0.08


def test_keys_and_probability_mass():
    assert situation(1, 16, None, "A", [], 0) == "first/other/opening"
    assert situation(3, 10, R.SEER, "A", ["A吊り"], 35) == "middle/seer/named"
    assert situation(6, 5, None, "A", ["B吊り"], 20) == "late/other/vote"
    for row in RATES.values():
        assert abs(sum(row[:4]) - 1) < 0.00003
        assert all(0 <= x <= 1 for x in row)
