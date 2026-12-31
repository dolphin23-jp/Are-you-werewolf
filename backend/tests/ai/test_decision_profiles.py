"""Personality affects decisions only through the selected v3 experiment."""

from collections import Counter

import pytest

from app.ai.coordinator import AICoordinator
from app.ai.decision_profiles import PREFERENCES, assign_profiles, match_profiles
from app.ai.engine_mode import build_reasoning_runtime
from app.ai.personalities import PERSONALITIES, assign_personalities
from app.ai.provider.mock import MockProvider
from app.ai.reasoning.belief.traits import assign_traits, profile_name
from app.ai.reasoning.skill import assign_skills
from app.config import Settings
from app.eval.transcript import (
    GameTranscript,
    NightActionAuditRecord,
    TranscriptRecorder,
    Utterance,
)
from app.eval.transcript_render import render_transcript_full
from app.pages.reasoning import BrowserReasoning
from tests.conftest import make_controller


def _check_matches(profiles):
    primaries = 0
    for seat in profiles.values():
        pref = PREFERENCES[seat.persona.name]
        assert seat.kind in (pref.primary, pref.secondary)
        primaries += seat.kind == pref.primary
    return primaries


def test_full_table_keeps_pool_and_matches_every_persona():
    ids = [f"p{i}" for i in range(17)]
    seed = 18908691
    profiles = assign_profiles(ids, seed)
    assert profiles == assign_profiles(ids, seed)
    assert {pid: p.persona for pid, p in profiles.items()} == assign_personalities(ids, seed)
    assert Counter(p.kind for p in profiles.values()) == Counter(
        profile_name(t) for t in assign_traits(ids, seed).values()
    )
    assert _check_matches(profiles) == 15


def test_all_sixteen_seat_omissions_are_covered():
    ids = [f"p{i}" for i in range(1, 17)]
    pool = [profile_name(t) for t in assign_traits(ids, 8).values()]
    counts = Counter()
    for omitted in PERSONALITIES:
        personas = dict(zip(ids, (p for p in PERSONALITIES if p != omitted), strict=True))
        profiles = match_profiles(personas, pool, 8)
        assert Counter(p.kind for p in profiles.values()) == Counter(pool)
        counts[_check_matches(profiles)] += 1
    assert counts == {16: 4, 15: 9, 14: 4}


def _session(mode="full", *, role_seed=4):
    state = make_controller(seed=role_seed).state
    state.day = 1
    ids = list(state.players)[1:]
    runtime = build_reasoning_runtime("v3", state, ids, seed=4, profile_mode=mode)
    recorder = TranscriptRecorder()
    co = AICoordinator(
        state,
        ids,
        MockProvider(seed=4),
        seed=4,
        reasoning=runtime,
        model_decides=True,
        recorder=recorder,
    )
    return state, co._context, runtime, recorder.transcript


@pytest.mark.parametrize("mode", ["off", "matched", "guidance", "full"])
def test_independent_switches_keep_skills_and_the_same_traits_in_each_layer(mode):
    state, ctx, runtime, transcript = _session(mode)
    ids = list(state.players)[1:]
    assert runtime.skills == assign_skills(ids, 4)
    assert transcript.profile_mode == mode
    assert transcript.profile_version == 1
    profiles = assign_profiles(ids, 4, match=mode in {"matched", "full"})
    for pid, p in profiles.items():
        seat = runtime.seats[pid]
        assert seat.traits == seat.belief.traits == p.traits
        assert p.kind == transcript.trait_profiles[pid]
        assert p.persona.name == transcript.personalities[pid]
    system, messages = ctx.build_discussion_context(state, "p1", stage="initial_view")
    guided = mode in {"guidance", "full"}
    assert messages[0].content.count("【本人だけの判断基準】") == int(guided)
    assert ("口調と話す量だけに表れる" in system) != guided
    assert profiles["p1"].persona.thinking_style not in system


def test_no_role_input_and_same_assignment_in_browser():
    state, _, runtime, _ = _session()
    _, _, changed, _ = _session(role_seed=9)
    browser = BrowserReasoning(state, 4)
    assert changed.profiles == runtime.profiles == browser.profiles
    assert "p0" not in browser.profiles
    assert Settings().werewolf_decision_profiles == "full"
    v2 = build_reasoning_runtime("v2", state, list(browser.profiles), seed=4)
    assert not v2.profiles
    assert build_reasoning_runtime("legacy", state, ["p1"]) is None


def test_preserve_one_own_assessment_across_a_ballot_and_mandatory_report():
    state, ctx, _, _ = _session()
    ctx.set_reasoning_memo(
        "p1",
        {"overall_thought": "見直し条件は証言の撤回", "suspects": ["p3"], "execution_target": "p4"},
        day=1,
        stage="initial_view",
    )
    _, msgs = ctx.build_vote_context(state, "p1", ["p3", "p4", "p5"])
    assert "suspects: Player3" in msgs[0].content
    assert "execution_target: Player4" in msgs[0].content
    assert "指定への追従だけで疑いを更新しない" in msgs[0].content
    ctx.record_ballot("p1", day=1, round_number=1, target_id="p5", reason="票割れを避けた")
    state.day = 2
    for stage in ["immediate", "reaction", "consensus_summary", "final_designation"]:
        ctx.set_reasoning_memo("p1", {"overall_thought": "定型報告"}, day=2, stage=stage)
        _, msgs = ctx.build_discussion_context(state, "p1", stage)
        assert "本人だけの判断基準" not in msgs[0].content
    for pid in ("p1", "p2"):
        _, msgs = ctx.build_discussion_context(state, pid, "open_floor")
        assert msgs[0].content.count("見直し条件は証言の撤回") == int(pid == "p1")
        assert msgs[0].content.count("票割れを避けた") == int(pid == "p1")
    ctx.set_reasoning_memo("p1", {"overall_thought": "証言が撤回された"}, day=2, stage="open_floor")
    _, msgs = ctx.build_discussion_context(state, "p1", "open_floor")
    assert "見直し条件は証言の撤回" not in msgs[0].content
    assert msgs[0].content.count("証言が撤回された") == 1


def test_task_specific_guidance_and_first_night_exception():
    state, ctx, runtime, _ = _session()
    for action in ("divine", "guard", "attack"):
        _, msgs = ctx.build_night_action_context(state, "p1", action, ["p2", "p3"])
        assert msgs[0].content.count(runtime.profiles["p1"].guide(action)) == 1
    for task, build in (
        ("wolf", ctx.build_wolf_chat_context),
        ("shared", ctx.build_freemason_chat_context),
    ):
        _, msgs = build(state, "p1")
        assert msgs[0].content.count(runtime.profiles["p1"].guide(task)) == 1
    state.day = 0
    _, msgs = ctx.build_night_action_context(state, "p1", "divine", ["p2", "p3"])
    assert "本人だけの判断基準" not in msgs[0].content


def test_replay_distinguishes_read_plan_rounds_and_accepted_actions():
    _, _, _, t = _session()

    def add(kind, **kwargs):
        t.utterances.append(
            Utterance(
                day=1,
                phase="discussion",
                kind=kind,
                player_id="p1",
                player_name="Player1",
                role="villager",
                team="village",
                personality=t.personalities["p1"],
                deception_role=None,
                **kwargs,
            )
        )

    add(
        "discussion",
        reasoning_memo={
            "suspects": ["p2"],
            "execution_target": "p3",
            "overall_thought": "見直し条件は撤回",
        },
    )
    add("vote", target="p4", text="指定に従った")
    add("vote_change", target="p4")
    add("vote", target="p4", text="決選")
    add("night_action", target="p5")
    add("night_action", target="p6")
    t.final_state["vote_records"] = [
        dict(day=1, voter_id="p1", target_id="p4", round=i) for i in [1, 2]
    ]
    t.night_action_audits = [
        NightActionAuditRecord("a", "p1", "p5", 1, "guard", False),
        NightActionAuditRecord("b", "p1", "p6", 1, "guard", True),
    ]
    d = t.to_dict()
    read, vote, runoff, night = d["decision_history"]["p1"]
    assert read["suspects"] == ["p2"] and read["intended"] == "p3"
    assert (vote["round"], vote["target"], runoff["round"]) == (1, "p4", 2)
    assert night["kind"] == "guard" and night["target"] == "p6"
    assert GameTranscript.from_dict(d).decision_history() == d["decision_history"]
    assert "個人別の判断履歴" in render_transcript_full(t)
    assert GameTranscript.from_dict({}).decision_history() == {}


@pytest.mark.parametrize("mode", ["off", "full"])
def test_standard_provider_receives_one_policy_and_keeps_a_read_separate_from_the_vote(mode):
    import asyncio

    from app.ai.schemas import ChatDiscussionOutput, VoteOutput
    from app.engine.phases import Phase
    from app.engine.roles import RoleName
    from tests.ai.test_v3_coordinator import InsistentProvider

    class Standard(InsistentProvider):
        model = "standard"

        async def generate_structured(self, **kwargs):
            result = await super().generate_structured(**kwargs)
            if isinstance(result, ChatDiscussionOutput):
                result.plan_note.suspects = [suspect]
                result.plan_note.plan = "本人だけの仮説。見直し条件は撤回。"
            return result

    controller = make_controller(seed=4)
    state = controller.state
    state.phase, state.day = Phase.DISCUSSION, 2
    ids = list(state.players)[1:]
    pid = next(i for i in ids if state.players[i].role == RoleName.VILLAGER)
    suspect, plan, vote = [i for i in ids if i != pid][:3]
    provider = Standard(plan, vote=vote, message="今は判定より昨日の票が気になる。")
    runtime = build_reasoning_runtime("v3", state, ids, seed=4, profile_mode=mode)
    co = AICoordinator(state, ids, provider, seed=4, reasoning=runtime, model_decides=True)
    asyncio.run(co._speak(controller, state, pid, "initial_view"))
    assert runtime.stated_target(pid) == plan
    assert co._conviction.reads[pid][1] == (suspect if mode == "full" else plan)
    assert "本人だけの仮説" not in state.chat_log[-1].content
    state.phase = Phase.VOTING
    asyncio.run(co._cast_vote(controller, state, pid))
    assert state.pending_votes[pid] == vote
    assert co._conviction.reads[pid][1] == (suspect if mode == "full" else plan)
    for schema in (ChatDiscussionOutput, VoteOutput):
        prompts = [(s, u) for t, s, u in provider.prompts if t is schema]
        assert len(prompts) == 1
        system, user = prompts[0]
        assert (co._personalities[pid].thinking_style in system) == (mode == "off")
        assert user.count("【本人だけの判断基準】") == int(mode == "full")
    assert "本人だけの仮説" in user


def test_a_required_result_wins_over_personality():
    state, ctx, _, _ = _session()
    _, msgs = ctx.build_discussion_context(
        state, "p1", "initial_view", required_lines=["占い結果を公開"]
    )
    assert "占い結果を公開" in msgs[0].content
    assert "本人だけの判断基準" not in msgs[0].content
