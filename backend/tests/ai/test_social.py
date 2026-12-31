"""Public table talk, independently of role, ground truth and ballot scores."""

import asyncio
from types import SimpleNamespace

import pytest

from app.ai.conversation import Conversation, Cue, ReactionLine, acceptable, prompt
from app.ai.coordinator import AICoordinator
from app.ai.engine_mode import build_reasoning_runtime
from app.ai.personalities import PERSONALITIES, assign_personalities
from app.ai.provider.mock import MockProvider
from app.ai.social import STYLES, Aside, SocialTable, openness, public_today
from app.ai.social_text import offline_line
from app.ai.table_read import attention
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.speech_events import SpeechEvent, SpeechEventType
from app.engine.state import ChatChannel, ChatMessage
from app.eval.transcript import GameTranscript, TranscriptRecorder
from app.eval.transcript_render import render_transcript_full
from app.sessions.models import DiscussionRoundState
from scripts.check_social_chat import sample
from tests.ai.test_v3_coordinator import AI_IDS
from tests.conftest import make_controller


def board():
    state = make_controller(seed=4).state
    state.day, state.phase = 1, Phase.DISCUSSION
    for i in range(1, 9):
        state.chat_log.append(ChatMessage(f"m{i}", f"p{i}", "グレランで", ChatChannel.PUBLIC, 1))
    return state


def add(state, pid, text, parent=None):
    msg = ChatMessage(
        f"m{len(state.chat_log) + 1}", pid, text, ChatChannel.PUBLIC, state.day, parent
    )
    state.chat_log.append(msg)
    return msg


def test_most_threads_pass_or_end_as_jokes_some_get_a_probe():
    counts = sample()
    assert sum(counts.values()) == 1000
    assert 400 <= counts["ignored"] <= 800
    assert counts["play"] >= 150
    assert 10 <= counts["probe"] <= 100


def test_schedule_ignores_hidden_roles_and_private_messages():
    state = board()
    people = assign_personalities(AI_IDS, 11)

    def choose():
        return SocialTable(1).choose(state, public_today(state), people, AI_IDS)

    first = choose()
    assert first is not None
    state.players["p1"].role = RoleName.FOX
    state.chat_log.append(ChatMessage("secret", "p1", "作戦会議", ChatChannel.WOLF, 1))
    assert choose() == first
    pid, aside = first
    cue = Cue(pid, public_today(state)[-1], "", True, "本人の仮説", aside)
    assert cue.reply_to is None
    messages = str(prompt(state, cue, people[pid]))
    assert "作戦会議" not in messages and "本人の仮説" not in messages
    assert set(STYLES) == {p.name for p in PERSONALITIES}
    for persona in PERSONALITIES:
        text = offline_line("start", persona.name, "", "example")
        assert acceptable(text, state) and aside.valid(text, state, pid)


@pytest.mark.parametrize(
    "line",
    [
        "占い師です",
        "ＣＯします",
        "指定はアオイ",
        "リクに投票した",
        "吊ろう",
        "狩人です",
        "ノゾミは黒",
        "仲間はレン",
        "人狼でした",
        "アオイが怪しい",
        "昨日と矛盾してる",
        "…",
    ],
)
def test_light_turn_cannot_make_a_claim_or_commitment(line):
    assert not Aside("start", "", 8).valid(line, board(), "p1")


def test_interruptions_and_phase_sensitive_limits():
    state = board()
    light = openness(state, public_today(state))
    assert light > 0.5
    aside = Aside("start", "", 8)
    add(state, "p3", "なるほど")
    assert aside.valid("眠いな", state, "p2")
    new = add(state, "p5", "結果を言います")
    state.speech_events.append(
        SpeechEvent("e1", new.message_id, "p5", SpeechEventType.ROLE_CLAIM, 1, role=RoleName.SEER)
    )
    assert not aside.valid("眠いな", state, "p2")
    state.speech_events.append(
        SpeechEvent(
            "e2",
            new.message_id,
            "p5",
            SpeechEventType.ABILITY_RESULT,
            1,
            role=RoleName.SEER,
            target_id="p2",
            result_is_werewolf=True,
            referenced_day=0,
        )
    )
    assert openness(state, public_today(state)) < 0.1
    add(state, "p4", "本指定はアオイ")
    assert openness(state, public_today(state)) == 0
    state = board()
    for p in list(state.players.values())[6:]:
        p.alive = False
    assert openness(state, public_today(state)) == 0
    state = board()
    state.day = 2
    add(state, "p3", "平和だ")
    assert openness(state, public_today(state)) == 0


def test_lagged_post_cannot_cross_a_new_address_or_stale_topic():
    state = board()
    cue = Aside("start", "", 8)
    add(state, "p1", "Player4、どうしたの？")
    assert not cue.valid("お茶にしよう", state, "p4")
    assert cue.valid("お茶にしよう", state, "p5")
    add(state, "p1", "なるほど")
    add(state, "p2", "了解")
    assert not cue.valid("お茶にしよう", state, "p5")


def test_light_contact_is_not_evidence_probe_is_personal_and_expires():
    state = board()
    table = SocialTable(2)
    first = add(state, "p2", "朝ごはん係って誰だっけ")
    table.posted(state, first, Aside("start", "", 8))
    second = add(state, "p3", "Player2の分もよろしく", first.message_id)
    table.posted(state, second, Aside("play", first.message_id, 9, first))
    assert table.contacts["p2", "p3"] == table.contacts["p3", "p2"] == 1
    assert not attention(state, "p2", "冷静な論客", None, quiet=table.quiet_ids)
    assert not table.impressions
    probe = Aside("probe", first.message_id, 10, second)
    assert not probe.valid("それな", state, "p4")
    assert probe.valid("急に乗ってきたね？", state, "p4")
    third = add(state, "p4", "急に乗ってきたね？", second.message_id)
    table.posted(state, third, probe)
    assert third.message_id not in table.quiet_ids
    assert third.message_id in table.reminder(state, "p4")
    assert not table.reminder(state, "p2")
    reply = add(state, "p3", "冗談だよ", third.message_id)
    assert not table.reminder(state, "p4")
    t = GameTranscript(social_chat=True, social_events=table.events)
    t.final_state = state.get_debug_view()
    restored = GameTranscript.from_dict(t.to_dict())
    assert restored.social_events == table.events
    assert f"{reply.message_id} 通常返信" in render_transcript_full(restored)
    assert not GameTranscript.from_dict({}).social_chat
    state.day = 2
    assert not table.reminder(state, "p4")


def test_a_passing_topic_does_not_get_picked_up_by_ordinary_reactions():
    state = board()
    table = SocialTable(1)
    last = add(state, "p1", "お茶をどうぞ")
    table.posted(state, last, Aside("start", "", 8))
    table.considered.add(last.message_id)
    flow = Conversation(1, social=table)
    cues = flow.select(
        state, DiscussionRoundState(1, AI_IDS), assign_personalities(AI_IDS, 1), AI_IDS, {}
    )
    assert cues and all(cue.reply_to != last.message_id for cue in cues)


@pytest.mark.asyncio
@pytest.mark.parametrize("standard", [True, False])
async def test_full_round_social_slots_do_not_replace_required_turns(standard):
    controller = make_controller(seed=4)
    state = controller.state
    state.day, state.phase = 1, Phase.DISCUSSION

    class Player(MockProvider):
        model = "standard" if standard else "other"
        count = 0

        async def generate_structured(self, **kwargs):
            if kwargs["response_schema"] is ReactionLine:
                self.count += 1
                if "会話の種類" not in kwargs["messages"][0].content:
                    return ReactionLine(public_message=f"それはどうかな{self.count}")
            return await super().generate_structured(**kwargs)

    runtime = build_reasoning_runtime("v3", state, AI_IDS, seed=4)
    provider = Player(seed=4)
    recorder = TranscriptRecorder()
    co = AICoordinator(
        state, AI_IDS, provider, seed=4, reasoning=runtime, model_decides=True, recorder=recorder
    )
    session = SimpleNamespace(
        controller=controller, discussion_lock=asyncio.Lock(), discussion_round=None
    )
    await co.run_discussion_round(session)
    assert session.discussion_round.complete
    assert 0 < provider.count <= (106 if standard else 8)
    assert recorder.transcript.social_events
    non_asides = {u.player_id for u in recorder.transcript.utterances if u.stage != "free_exchange"}
    assert non_asides.issuperset(AI_IDS)
    for event in recorder.transcript.social_events:
        assert event["lag"] in (0, 1, 2)
        message = next(m for m in state.chat_log if m.message_id == event["message_id"])
        assert (message.reply_to is None) == (event["kind"] == "start")
    co2 = AICoordinator(
        state, AI_IDS, provider, seed=4, reasoning=runtime, model_decides=True, social_chat=False
    )
    assert co2._social is None
    assert bool(co2._book_for(DiscussionRoundState(1, AI_IDS)).conversation) == standard


def test_pages_human_question_preempts_a_pending_aside():
    from app.pages.session import _Session

    session = _Session("ゲスト", 37)
    session.dispatch("start", {})
    session.dispatch("resolve-night", {})
    session.dispatch("start-discussion", {})
    while not session.aside and session.spoken < len(session.speakers):
        session._speak(0)
    assert session.aside
    target = session.speakers[0]
    session.dispatch("chat", {"content": f"{session.names[target]}、誰が気になる？"})
    assert not session.aside
    assert session.questions[0][0] == target
    source = session.game.state.chat_log[-1]
    session._speak(0)
    answer = session.game.state.chat_log[-1]
    assert answer.author_id == target and answer.reply_to == source.message_id
    assert not session.social.events


def test_quip_preserves_last_assessment_and_public_correction():
    state = board()
    runtime = build_reasoning_runtime("v3", state, AI_IDS, seed=4)
    co = AICoordinator(
        state, AI_IDS, MockProvider(seed=4), seed=4, reasoning=runtime, model_decides=True
    )
    ctx = co._context
    memo = {"overall_thought": "見直し条件は撤回", "execution_target": "p7", "suspects": ["p3"]}
    ctx.set_reasoning_memo("p1", memo, day=1, stage="initial_view")
    initial = add(state, "p1", "確認するね")
    correction = add(state, "p3", "Player1、さっきの話は撤回するね", initial.message_id)
    aside = add(state, "p1", "お茶まだかな")
    co._social.posted(state, aside, Aside("start", "", 10))
    assert correction.content in ctx._layer_since_last_turn(state, "p1")
    assert ctx.get_reasoning_memo("p1") == memo
    assert aside.content in ctx._layer_e_current_log(state, ChatChannel.PUBLIC)
