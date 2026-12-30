from app.ai.reasoning.belief.traits import TRAIT_PROFILES
from app.ai.reasoning.runtime import ReasoningRuntime
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import ChatChannel, ChatMessage, DeathCause, DeathRecord, VoteRecord
from tests.ai.test_village import scene


def setup():
    s = scene(R.VILLAGER).state
    s.day = 3
    s.phase = Phase.DISCUSSION
    for p in ["p17", "p16", "p15", "p14", "p13"]:
        if p in s.players:
            s.players[p].alive = False
            s.death_records.append(
                DeathRecord(p, DeathCause.EXECUTED if p == "p13" else DeathCause.ATTACKED, 2)
            )
    rt = ReasoningRuntime(s, ["p1"], seed=1)
    b = rt.seats["p1"].belief
    b.traits = TRAIT_PROFILES["sceptic"]
    return s, rt, b


def test_cover_is_retracted_and_votes_follow_revisions():
    s, rt, b = setup()
    b.state.source_trust["p2"] = -1
    for p in ["p2", "p3"]:
        s.append_speech_event(p, E.ROLE_CLAIM, role=R.SEER)
    s.append_speech_event(
        "p2",
        E.ABILITY_RESULT,
        role=R.SEER,
        target_id="p4",
        result_is_werewolf=False,
        referenced_day=1,
    )
    rt.refresh(s)
    assert any(x.kind == "cover" and x.delta > 0 for x in b.links["p4"])
    assert rt.vote_decision("p1", s.votable_ids("p1"))[0] == "p4"
    assert "囲った" in rt.ballot_note(s, "p1")
    rt.record_stated_target("p1", "p4", s.day)
    s.append_speech_event("p2", E.ROLE_RETRACTION, role=R.SEER)
    rt.refresh(s)
    assert not b.links.get("p4")
    assert rt.vote_decision("p1", s.votable_ids("p1"))[0] != "p4"
    assert "崩れた" in rt.ballot_note(s, "p1")


def test_switch_for_public_designation_and_runoff():
    s, rt, b = setup()
    b.traits = TRAIT_PROFILES["conformist"]
    rt.refresh(s)
    old = b.state.current_execution_target
    new = next(p for p in ["p5", "p6"] if p != old)
    s.chat_log.append(ChatMessage("a", "p2", "指定：" + s.players[new].name, ChatChannel.WOLF, 3))
    rt.refresh(s)
    assert b.state.current_execution_target == old
    s.chat_log.append(ChatMessage("b", "p2", "指定：" + s.players[new].name, ChatChannel.PUBLIC, 3))
    rt.refresh(s)
    assert rt.vote_decision("p1", s.votable_ids("p1"))[0] == new
    assert rt.vote_decision("p1", ["p7", "p8"])[0] in ["p7", "p8"]
    s.chat_log.pop()
    rt.refresh(s)
    assert rt.vote_decision("p1", s.votable_ids("p1"))[0] == old


def test_late_bus_and_narrow_decisive_vote():
    s, rt, b = setup()
    s.append_speech_event("p2", E.ROLE_CLAIM, role=R.MEDIUM)
    s.append_speech_event(
        "p2", E.ABILITY_RESULT, role=R.MEDIUM, target_id="p13", result_is_werewolf=True
    )
    s.vote_records.extend(
        [
            VoteRecord("p3", "p13", 2, 1),
            VoteRecord("p4", "p5", 2, 1),
            VoteRecord("p3", "p13", 2, 2),
            VoteRecord("p4", "p13", 2, 2),
            VoteRecord("p6", "p5", 2, 2),
        ]
    )
    rt.refresh(s)
    assert b.links["p3"][0].kind == "pressure" and b.links["p3"][0].delta < 0
    assert b.links["p4"][0].kind == "bus" and b.links["p4"][0].delta > 0
