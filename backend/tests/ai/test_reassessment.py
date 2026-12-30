from app.ai.reasoning.belief.traits import TRAIT_PROFILES
from app.ai.reasoning.belief.utility import RoleCertainty
from app.ai.reasoning.facts import PublicFactLedger
from app.ai.reassessment import persuasion, review
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import ChatChannel, ChatMessage, VoteRecord
from tests.ai.test_ballot_links import setup


def test_public_argument_weight_and_retraction():
    s, _, b = setup()

    def say(p, text):
        s.chat_log.append(ChatMessage(str(len(s.chat_log)), p, text, ChatChannel.PUBLIC, s.day))

    name = s.players["p3"].name
    say("p2", name + "吊り")

    def strength():
        return persuasion(s, b.state, b.traits).get("p3", 0)

    start = strength()
    say("p2", name + "吊り")
    assert strength() == start > 0
    b.state.source_trust["p2"] = 0.5
    assert strength() > start
    trusted = strength()
    s.vote_records.append(VoteRecord("p3", "p2", 2, 1))
    assert strength() < trusted
    counter = strength()
    say("p5", name + "吊り反対")
    opposed = strength()
    assert opposed < counter
    s.append_speech_event(
        "p6", E.ABILITY_RESULT, role=R.SEER, target_id="p3", result_is_werewolf=True
    )
    assert strength() > opposed
    say("p2", "指定撤回")
    assert strength() == 0


def test_decay_is_once_per_day_and_not_for_solver_knowledge():
    s, rt, b = setup()
    for p in ["p3", "p4"]:
        s.append_speech_event(p, E.ROLE_CLAIM, role=R.SEER)
    rt.refresh(s)
    initial = b.state.public_suspicion_scores["p3"]
    s.day += 1
    rt.refresh(s)
    reduced = b.state.public_suspicion_scores["p3"]
    b.recompute(PublicFactLedger(s))
    assert 0 < reduced == b.state.public_suspicion_scores["p3"] < initial
    s.vote_records.append(VoteRecord("p1", "p3", 3, 1))
    b.state.private_role_certainties["p3"] = RoleCertainty.CONFIRMED
    score = b.state.execution_utility_scores["p3"]
    review(PublicFactLedger(s), b.state, b.traits, {"p4": 2})
    assert b.state.execution_utility_scores["p3"] == score


def test_reflection_and_personality():
    s, rt, b = setup()
    s.vote_records.extend([VoteRecord("p1", "p13", 2, 1), VoteRecord("p1", "p3", 3, 1)])
    s.day = 4
    s.append_speech_event(
        "p2", E.ABILITY_RESULT, role=R.MEDIUM, target_id="p13", result_is_werewolf=False
    )
    for p in ["p13", "p3"]:
        s.append_speech_event(
            "p4", E.ABILITY_RESULT, role=R.SEER, target_id=p, result_is_werewolf=True
        )
    rt.refresh(s)
    assert "食い違う" in b.review_note
    ledger = PublicFactLedger(s)

    def threshold(profile):
        return review(ledger, b.state, TRAIT_PROFILES[profile], {})[0]

    assert threshold("evidence_driven") < threshold("stubborn")


def test_executed_choice_leads_to_immediate_source_review():
    s, rt, b = setup()
    s.vote_records.append(VoteRecord("p1", "p13", 2, 1))
    s.append_speech_event(
        "p4", E.ABILITY_RESULT, role=R.SEER, target_id="p13", result_is_werewolf=True
    )
    s.append_speech_event(
        "p2", E.ABILITY_RESULT, role=R.MEDIUM, target_id="p13", result_is_werewolf=False
    )
    rt.refresh(s)
    assert "昨日の投票先" in b.review_note
    score = b.state.execution_utility_scores["p4"]
    b.recompute(PublicFactLedger(s))
    assert b.state.execution_utility_scores["p4"] == score
    b.state.source_trust["p2"] = -1
    b.recompute(PublicFactLedger(s))
    assert b.review_note == ""
    assert b.state.execution_utility_scores["p4"] < score
