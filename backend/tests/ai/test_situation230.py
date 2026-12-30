import pytest

from app.ai.ballot_counts import COUNTS
from app.ai.reasoning.belief.traits import CognitiveTraits
from app.ai.situation import guidance, repeat_prior
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import VoteRecord
from tests.conftest import make_controller


def test_cells():
    assert set(COUNTS) == set(R)
    assert sum(n for _, n in COUNTS[R.VILLAGER]) == 1314
    assert (
        repeat_prior(R.VILLAGER, 12, False)
        < repeat_prior(R.VILLAGER, 11, False)
        < repeat_prior(R.VILLAGER, 6, False)
    )
    assert repeat_prior(R.VILLAGER, 7, True) > repeat_prior(R.VILLAGER, 7, False)
    assert 0 < repeat_prior(R.FREEMASON, 6, False) < 1
    assert repeat_prior(R.SEER, 9, True) < repeat_prior(R.VILLAGER, 9, True)


@pytest.mark.parametrize("role", list(R))
def test_seat_view(role):
    s = make_controller(seed=4).state
    s.day = 2
    s.phase = Phase.VOTING
    s.players["p1"].role = role
    s.append_speech_event("p2", E.ROLE_CLAIM, role=R.SEER)
    s.vote_records.extend([VoteRecord("p4", "p2", 1, 1), VoteRecord("p4", "p3", 1, 2)])

    def hint():
        return guidance(s, "p1", CognitiveTraits(), {"p2": -0.5})

    original = hint()
    assert "懐疑的" in original and "0票" in original
    s.players["p2"].role = R.FOX
    s.pending_votes["p3"] = "p2"
    assert hint() == original
    s.phase = Phase.RUNOFF
    s.vote_records.append(VoteRecord("p3", "p2", 2, 1))
    assert "1票" in hint() and "懐疑的" not in hint()
    assert "信用寄り" in guidance(s, "p1", CognitiveTraits(), {"p2": 0.5})
    s.append_speech_event("p3", E.ROLE_CLAIM, role=R.MEDIUM)
    for p, r in [("p2", R.SEER), ("p3", R.MEDIUM)]:
        s.append_speech_event(
            p, E.ABILITY_RESULT, role=r, target_id="p4", result_is_werewolf=p == "p2"
        )
    assert "不一致" in hint()
    s.players["p2"].alive = False
    assert "占CO不在" in hint() and "不一致" not in hint()


def test_standard_memo_follows_personal_trust_and_phase():
    from tests.ai.test_village import scene, standard

    ctl = scene(R.VILLAGER)
    s = ctl.state
    s.append_speech_event("p2", E.ROLE_CLAIM, role=R.SEER)
    s.vote_records.append(VoteRecord("p3", "p2", 1, 1))
    ai = standard(ctl)
    ai.reasoning.seats["p1"].belief.state.source_trust["p2"] = 0.5
    for phase in (Phase.DISCUSSION, Phase.VOTING):
        s.phase = phase
        assert "信用寄り" in ai._memo_for(s, "p1")
    s.phase = Phase.NIGHT
    s.vote_records.append(VoteRecord("p3", "p4", 2, 1))
    assert "信用寄り" not in ai._memo_for(s, "p1")
