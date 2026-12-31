"""5-layer prompt context assembly, one method per phase.

  [A] system prompt / personality
  [B] role-specific info
  [C] game state + StrategyAnalyzer board analysis (+ conditional doctrine)
  [D] rolling compressed summaries of past days (DaySummaryManager)
  [E] full current-day chat log verbatim

Bounded rolling-summary memory: `DaySummaryManager.compress_if_needed()`
keeps total summary size bounded instead of ever-growing transcript replay.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from app.ai import pack
from app.ai.deception import FakeClaimGuard, WolfDeceptionAssignment
from app.ai.decision_profiles import DecisionProfile
from app.ai.knowledge_base import KnowledgeBase, KnowledgeContext
from app.ai.personalities import (
    CHAT_STAGE_MAX_CHARS,
    CHAT_TURN_CHARS,
    Personality,
    chat_stage_max_chars,
    discussion_length_range,
)
from app.ai.provider.base import Message
from app.ai.reasoning.board_memo import namify, render_roster, role_label
from app.ai.reasoning.facts import MEDIUM_RESULT, SEER_RESULT, PublicFactLedger
from app.ai.reasoning.observations import ObservationSet
from app.ai.reasoning.summaries import render_day_record, render_question_exchanges
from app.ai.schemas import PLAN_NOTE_MEMO_FIELDS
from app.ai.strategy import (
    StrategyAnalyzer,
    player_label,
    player_labels,
    render_board_analysis,
)
from app.engine.roles import ROLE_DEFINITIONS, RoleName, Team
from app.engine.speech_events import SpeechEventType
from app.engine.state import (
    ChatChannel,
    ChatMessage,
    GameState,
    PendingQuestion,
    PublicDeathCause,
)
from app.eval.reasoning_analyzer import named_seat_ids, split_sentences, stance_excuse

# Night 0 has no attack: the scripted first victim dies (and is never listed
# here), and the only other way to die that night is a seer divining the fox.
# So a body on the first morning is a curse, not "attack or curse" -- saying
# otherwise would hand the table a doubt the rules have already settled. Before
# the night-0 curse existed no such body could appear, so the older prompts
# read exactly as they did on every other morning.
_NIGHT_ZERO_DEATH_CHAT = "。0日目の夜は襲撃がないので、この死体は占われて呪殺された妖狐。"
_NIGHT_ZERO_DEATH_STRUCTURED = (
    "。0日目の夜は襲撃がないため、この死体は占われて呪殺された妖狐です。"
    "どの占いCO者の0日目の占い先かを照合してください。"
)

# Upper bound for the key-point digest layer. The same statements appear in full in
# the current-day log, so an unbounded digest just doubles the prompt as a day runs on.
_MAX_KEY_POINTS_SHOWN = 12

# The "since your last turn" digest points at a few messages; it does not replay
# the log, which the prompt already carries in full.
_DIGEST_ITEMS = 3
_DIGEST_QUOTE_CHARS = 70

# Day 1's log: how much the table had heard from seats without a CO when each
# such seat first spoke (`_day_one_first_line_marks`). Run 16's first view
# (レン, m7) came when one line from a seat without a CO had been said, and
# the grey views called it 「聞いてから決めるだけで薄い」; the log did not show
# that it was said before there was a grey to read. A count, not a reading.
_FIRST_LINE_MARK = "〈この時点でCO無しの発言{count}件〉"
_FIRST_LINE_MARK_LEGEND = (
    "（〈この時点でCO無しの発言N件〉は、CO無しの席が今日はじめて話したとき、"
    "それより前にCO無しの席の発言が何件出ていたか）"
)

# The seat's own lines, ballot reasons and night reasons, as its own later
# prompts quote them: one line each, cut here.
_OWN_LINE_CHARS = 100

# The team channel a role reads, for the next day's carry-over.
_TEAM_CHANNELS: dict[RoleName, ChatChannel] = {
    RoleName.WEREWOLF: ChatChannel.WOLF,
    RoleName.FREEMASON: ChatChannel.FREEMASON,
}

# Each faction's win, for its v3 role card. Checked after every execution and
# every night by `VictoryChecker`; the madman and the fox count as non-wolves.
_WIN_LINES: dict[Team, str] = {
    Team.VILLAGE: (
        "【勝利条件】人狼が0人になった時点で村の勝ち。ただし妖狐が生きていれば妖狐の勝ち。"
        "人狼が人狼以外（狂人・妖狐も数える）と同数以上になれば負け"
    ),
    Team.WEREWOLF: (
        "【勝利条件】人狼が人狼以外（狂人・妖狐も数える）と同数以上になった時点で人狼陣営の勝ち。"
        "ただし妖狐が生きていれば妖狐の勝ち。人狼が0人になれば負け"
    ),
    Team.FOX: (
        "【勝利条件】人狼が0人になった時点、または人狼が人狼以外と同数以上になった時点で、"
        "生きていれば妖狐の勝ち（村・人狼の勝ちを奪う）"
    ),
}

# A day with no living freemason claimant has no facilitator: code appoints
# none (owner's decision 5, after run 14 made a wolf's fake claimant the
# summariser in all three games). The day's turns still come; nobody sums up
# or designates. Said as fact, with no 進行役 to defer to.
_NO_FACILITATOR_DISCUSSION = (
    "【進行役】生存している共有CO者がいないため、今日は進行役がいない"
    "（まとめ・指定の手番はない）。全員が話し、名指しの質問への答えが出たら投票に入る。"
)
_NO_FACILITATOR_VOTE = (
    "【進行役】生存している共有CO者がいないため、今日は進行役のまとめ・指定はなかった。"
    "投票先は各自が決める。"
)


def _has_living_freemason_claimant(state: GameState) -> bool:
    """A living seat that claimed freemason: the only kind of seat that facilitates.

    Read as `AICoordinator._facilitator` reads it, the human counted: a
    living human claimant is not scheduled to sum up, but may lead in talk.
    """
    return any(
        claim.claimed_role == RoleName.FREEMASON
        and claim.player_id in state.players
        and state.players[claim.player_id].alive
        for claim in state.co_declarations
    )


def _ids(value: object) -> list[str]:
    """The seat ids in a stored note field: the strings of a list, nothing else."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


# What a fake claimant may report, said to the wolf and the madman alike: a
# rule of the game, not a choice of colour.
_FAKE_RESULT_COLOURS = "騙りの結果は、白でも黒でも出せます（本当の色に縛られません）。"

# The turns that steer a day, and how a prompt quotes them: the summary and
# the closing designation. A day with several of one keeps the last.
_DIRECTION_STAGES: dict[str, str] = {
    "consensus_summary": "進行役のまとめ",
    "provisional_designation": "仮指定",
    "final_designation": "本指定",
}

DISCUSSION_OUTPUT_INSTRUCTION = """以下のJSON形式で回答してください:
{"public_message": "あなたの発言(人格に合った口調)", \
"reasoning_memo": {"trusted_seer": "信頼する占い師のplayer_idまたはnull", \
"suspects": ["怪しいと思うplayer_idの配列"], "trusted": ["信頼するplayer_idの配列"], \
"execution_target": "処刑したい相手のplayer_idまたはnull", "overall_thought": "現在の考えの要約", \
"role_hypotheses": ["各CO者を真と仮定した内訳・矛盾の短い比較"], \
"fox_candidates": ["妖狐候補のplayer_id"], \
"private_team_thought": "非公開。人狼・狂人は本当の陣営と目的を隠さず書く"}, \
"contains_co_claim": true または false, \
"public_claim_role": "今回公開COする役職(seer/medium/hunter/freemason)またはnull", \
"public_results": [{"result_type": "seerまたはmedium", "target_id": "pN", \
"is_werewolf": trueまたはfalse}], \
"reply_to": "反応する相手の発言ID(mN)。特定の発言に反応するなら必ず入れる", \
"quote": "reply_toを入れたときは相手の該当箇所を10〜40字で原文のまま抜粋。それ以外はnull", \
"key_point": "今回新たに出す論点を1行で。新規論点がなければ空文字", \
"agrees_with": ["同意する既出発言ID(mN)"], \
"directed_questions": [{"target_id": "質問相手pN", "question": "質問", \
"source_message_id": "質問のきっかけになった発言IDまたはnull", \
"topic": "execution_candidate|fox_candidate|claim_reason|timeline|other"}], \
"ready_to_vote": trueまたはfalse, "needs_another_statement": trueまたはfalse, \
"reassessments": [{"player_id": "pN", "accepted_point": \
"反論で妥当だった点", "remaining_reason": "それでも残る独立した疑い。なければ空", \
"changed_mind": trueまたはfalse}], \
"alternative_execution_target": "第二候補のpNまたはnull", \
"strongest_case_against_execution": "第一候補を処刑しない最も強い理由"}
反論を読んだ場合はreassessmentsを入れ、主要処刑候補がいる場合は第二候補と、
第一候補を処刑しない最も強い理由を必ず入れる。
主要候補が反論し、各視点と未解決質問を検討し終えた場合だけready_to_vote=true。
新規論点がなくagrees_withだけの場合はreactionとして60文字以内の短い同意にする。
まだ反論・再評価が必要ならfalseとし、自分も追加発言が必要ならneeds_another_statement=true。"""

BRIEF_DISCUSSION_OUTPUT_INSTRUCTION = """【簡易形式】直前の指定は取り消します。分析欄は不要です。
次のJSONだけを返してください: {"public_message": "あなたの発言(人格に合った口調)"}"""

MORNING_INTENT_OUTPUT_INSTRUCTION = """公開発言前の非公開判断です。JSONで回答してください:
{"timing": "immediate|after_results|normal|hold", \
"intent": "publish_result|claim|lead|question|normal", \
"public_claim_role": "seer|medium|hunter|freemasonまたはnull", \
"priority_reason": "簡潔な内部理由"}
新しい占い・霊媒結果を持つCO済み役職はimmediate。朝一COを決めた役職・騙りもimmediate。
占霊結果を見てから出たい共有などはafter_results。意図的潜伏はholdを選んでください。"""

VOTE_OUTPUT_INSTRUCTION = """以下のJSON形式で回答してください:
{"decisive_evidence": "人数や口調ではない、投票を決めた最も強い独立根拠", \
"vote_target": "投票する相手のplayer_id", "reason": "簡潔な理由", \
"countercase": "その相手が村側・真役職でも説明できる最も強い反対仮説", \
"alternative_target": "次点候補のplayer_idまたはnull"}
多数派、共有指定、他者への同意だけを投票理由にしてはいけません。現在の最多候補を
投票する場合も、自分で確認した独立根拠と反対仮説を比較してください。黒を受けた
占いCO者の生存欲、自吊り拒否、COの短さ、初日占い理由の薄さはdecisive_evidenceに
できません。処刑で得る霊結果だけでなく、真役職だった場合に失う結果も比較します。"""

NIGHT_ACTION_OUTPUT_INSTRUCTION = """以下のJSON形式で回答してください:
{"reason": "簡潔な理由", "target": "対象プレイヤーのplayer_id"}"""

WOLF_CHAT_OUTPUT_INSTRUCTION = """以下のJSON形式で回答してください:
{"message": "内輪チャットでの発言(100文字以内)"}"""

SUMMARY_OUTPUT_INSTRUCTION = """以下のJSON形式で回答してください:
{"summary": "その日の出来事の要約(500文字以内)"}"""

# -- v3 (chat register) contracts --
#
# Deliberately a fraction of `DISCUSSION_OUTPUT_INSTRUCTION`. On the seed-11
# live game the full contract plus a reasoning model's hidden thinking ran out
# of completion budget on half of all turns; every field cut from here is a
# field that cannot truncate the sentence the table was waiting for. The keys
# are those of `ChatDiscussionOutput`, the schema actually sent: it has to stay
# small enough for Anthropic structured outputs to compile, and none of its
# keys or descriptions ask the model to write out its thinking, which can be
# refused as reasoning extraction (see `PlanNote`).
CHAT_DISCUSSION_OUTPUT_INSTRUCTION = """次のJSONだけを返してください（前後に説明文を付けない）。\
plan_noteを先に書き、そのメモに沿ってpublic_messageを書く:
{"plan_note": {"plan": "非公開の方針メモ。内訳の見立て、候補の比べ合い、今日の方針を2〜3文で", \
"execution_target": "今日投票するつもりの相手のplayer_id。決めきれていなくても今の\
いちばんを書き、材料が何もないときだけnull。まだ手番が来ていない席を、話していないことで\
選ばない", \
"suspects": ["卓で疑いを向ける順のplayer_id"], \
"trusted": ["白く見ていて、今日の吊り位置ではないと置くplayer_id(確定白や真と見る役職者も)"], \
"trusted_seer": "真と見ている占いCO者のplayer_idまたはnull", \
"fox_candidates": ["妖狐候補のplayer_id"], \
"team_plan": "非公開。人狼・狂人は陣営としての狙いと次の一手を短く。それ以外は空文字"}, \
"public_message": "卓に送るチャット1通。相手は名前で呼び、player_idは書かない", \
"reply_to": "直前の誰かの発言に返すならその発言ID(mN)、なければnull", \
"public_claim_role": "この発言でCOする役職(seer/medium/hunter/freemason)。しないならnull", \
"public_results": [{"result_type": "seerまたはmedium", "target_id": "pN", \
"is_werewolf": trueまたはfalse, "referenced_day": その結果の夜(霊媒は処刑日)の日数}], \
"directed_questions": [{"target_id": "pN", "question": "名指しで聞く一つの質問"}], \
"ready_to_vote": trueまたはfalse, \
"needs_another_statement": このあともう一言続けたいならtrue(短い補足・相槌・追加の質問)、\
なければfalse}
player_idは【名簿】で引いてください。public_messageの中にはplayer_idを書きません。
public_resultsは本当に自分が持っている結果（騙りなら騙りとして出す結果）だけを入れます。"""

# Wolf and madman seats only, after the contract above. execution_target,
# suspects and trusted are the seat's position at the table for every role (the
# vote prompt and its audit read the first two as that, the seer's night prompt
# reads all three: `_grey_table_layer`); a seat whose real read differs from
# its position is told where the read goes. The schema is unchanged.
CHAT_TEAM_READ_LINE = (
    "execution_target・suspects・trustedは卓での立場。"
    "本当の見立て（真占い・狩人・狐の候補）はteam_planに書く。"
)

CHAT_VOTE_OUTPUT_INSTRUCTION = """次のJSONだけを返してください:
{"decisive_evidence": "決め手になった一つの根拠", \
"vote_target": "投票する相手のplayer_id", "reason": "一言の理由（チャットで言う調子）", \
"countercase": "その相手が村側でも説明がつく最も強い見方", \
"alternative_target": "次点のplayer_idまたはnull"}
卓で名指しした吊り先と違う相手に入れるなら、reasonに理由を書く。\
誰かの発言を聞いて票を変えたなら、誰の発言で変えたのかをreasonに名前で書く\
（例:『〇〇さんの指摘で変えます』）。\
当日のログの自分の発言に無いことを『昼に言った』と書かない。\
【今日のメモの吊り先】に添えた発言はその一部。"""

CHAT_PRIVATE_CHAT_INSTRUCTION = """次のJSONだけを返してください:
{"message": "内輪チャットの1通。1〜2文、80文字以内。相手は名前で呼ぶ"}"""


class DaySummaryManager:
    """Bounded rolling-summary memory: full current-day log stays verbatim,
    older days degrade to compressed summaries instead of ever-growing
    transcript replay.

    Facts and commentary are stored apart. The public-fact block is generated
    deterministically from the ledger and must survive compression intact --
    truncating it would leave the AI recalling half a vote history. Only the
    generated commentary, which is opinion, gets shortened."""

    def __init__(self) -> None:
        self.summaries: dict[int, str] = {}
        self.facts: dict[int, str] = {}
        # v3: each day's named questions and what was said after them
        # (`render_question_exchanges`). Only the latest day's is shown.
        self.exchanges: dict[int, str] = {}

    def set_summary(self, day: int, summary: str, facts: str = "") -> None:
        self.summaries[day] = summary
        if facts:
            self.facts[day] = facts

    def set_exchanges(self, day: int, exchanges: str) -> None:
        if exchanges:
            self.exchanges[day] = exchanges
        else:
            self.exchanges.pop(day, None)

    def compress_if_needed(self, max_total_chars: int = 3000) -> None:
        for day in sorted(self.summaries):
            if self._total_chars() <= max_total_chars:
                return
            current = self.summaries[day]
            if len(current) > 200:
                self.summaries[day] = current[:200] + "…(省略)"

    def render(self, *, chat: bool = False) -> str:
        days = sorted(set(self.facts) | set(self.summaries))
        if not days:
            return "(まだ過去日の要約はありません)"
        blocks = []
        for day in days:
            facts = self.facts.get(day, "")
            summary = self.summaries.get(day, "")
            if chat:
                # v3: the facts block carries its own dated heading; the day's
                # results and COs follow under theirs, never under 【公開事実】.
                blocks.append(facts or f"{day}日目:")
                if summary:
                    blocks.append(f"【{day}日目に出た結果・CO】{summary}")
            elif facts:
                body = "\n".join(part for part in (facts, summary) if part)
                blocks.append(f"{day}日目:\n{body}")
            else:
                blocks.append(f"{day}日目: {summary}")
        if chat and self.exchanges.get(days[-1]):
            # Yesterday's questions and answers, so an answered question is
            # not asked again as if open (run 14, seed 1: the executed seat's
            # 「まだ答えてないぞ」 survived; the answer that followed did not).
            # Older days' are left out: the day after is when they are used.
            blocks.append(self.exchanges[days[-1]])
        return "\n".join(blocks)

    def _total_chars(self) -> int:
        return sum(len(s) for s in self.summaries.values()) + sum(
            len(s) for s in self.facts.values()
        )


@dataclass(frozen=True)
class _LineStance:
    """A posted line, with the stance its turn's plan note held on the seats it names.

    `trusted` is the note's white placements (not today's hang position);
    `doubted` its suspects and hang target. Read with the line itself by
    `_grey_table_layer`: only a seat the line names counts.
    """

    message_id: str
    author_id: str
    trusted: frozenset[str]
    doubted: frozenset[str]


@dataclass(frozen=True)
class _Assessment:
    day: int
    plan: str
    team_plan: str
    lead: str | None


@dataclass(frozen=True)
class _OwnAct:
    """A ballot or a night action a seat took, with the reason it gave then.

    `day` is the day the act belongs to: a ballot's day, or the night's
    (night N is taken while `state.day` is still N). `round` is the ballot's
    round (1, or a runoff's); 0 for a night action.
    """

    day: int
    kind: str
    target_id: str
    reason: str
    round: int = 0


@dataclass(frozen=True)
class _NoteSource:
    """Where a seat's plan note was written: the day, the turn's stage and, once
    the line is posted, its message id."""

    day: int
    stage: str
    message_id: str | None = None


class ContextBuilder:
    def __init__(
        self,
        personalities: dict[str, Personality],
        day_summaries: DaySummaryManager,
        wolf_deception: WolfDeceptionAssignment,
        madman_fake_role: RoleName | None,
        fake_claim_guard: FakeClaimGuard,
        observer_player_ids: set[str] | None = None,
        engine: str = "legacy",
        skills: Mapping[str, str] | None = None,
        standard: bool = False,
        fox_cover: RoleName | None = None,
        profiles: Mapping[str, DecisionProfile] | None = None,
        quiet_ids: set[str] | None = None,
    ) -> None:
        self._personalities = personalities
        # Each seat's skill (`reasoning.skill.Skill` values): which grey-reading
        # doctrine it reads. A seat with none reads as expert, as the runtime's
        # own default does.
        self._skills = dict(skills or {})
        self._day_summaries = day_summaries
        self._analyzer = StrategyAnalyzer()
        # v3 speaks in the chat register: names only, short lines, the board
        # handed over as a memo rather than as a brief. Everything else keeps
        # the structured prompt that legacy and v2 were measured on.
        self._engine = engine
        self._chat = engine == "v3"
        self._standard = standard
        self._profiles = dict(profiles or {}) if self._chat else {}
        self._quiet_ids = quiet_ids if quiet_ids is not None else set()
        # Retain one substantive assessment across mandatory reports, short
        # acknowledgements and the facilitator's procedural designations.
        self._assessments: dict[str, _Assessment] = {}
        self._fox_cover = fox_cover
        self._wolf_deception = wolf_deception
        self._madman_fake_role = madman_fake_role
        self._fake_claim_guard = fake_claim_guard
        self._observer_player_ids = observer_player_ids or set()
        self._reasoning_memos: dict[str, dict[str, Any]] = {}
        self._note_sources: dict[str, _NoteSource] = {}
        self._key_points: dict[int, list[tuple[str, str, str]]] = {}
        # Day -> stage -> the message posted at that stage, for the stages
        # that steer the day (`_DIRECTION_STAGES`). The last one wins.
        self._direction_ids: dict[int, dict[str, str]] = {}
        # Day -> every named question recorded that day, answered or not. The
        # engine drops a pending question once answered; this keeps them.
        self._questions: dict[int, list[PendingQuestion]] = {}
        # Day -> each posted line whose turn wrote a plan note, with that note's
        # stance on seats (`_LineStance`), for the seer's night prompt.
        self._line_stances: dict[int, list[_LineStance]] = {}
        # Each seat's own ballots and night actions with the reasons it gave,
        # for that seat's own later prompts only: the night prompt quotes the
        # day's ballots, the next day's prompts the night's action.
        self._own_ballots: dict[str, list[_OwnAct]] = {}
        self._own_night_acts: dict[str, _OwnAct] = {}
        self._knowledge = KnowledgeBase()

    def record_question(self, question: PendingQuestion) -> None:
        """Keep a named question for the day's 問答 block."""
        self._questions.setdefault(question.day, []).append(question)

    def question_exchanges(self, state: GameState) -> str:
        """v3: today's named questions and what each asked seat said next."""
        return render_question_exchanges(state, state.day, self._questions.get(state.day, ()))

    @staticmethod
    def is_substantive(stage: str) -> bool:
        return stage.split(":", 1)[0] not in {
            "immediate", "freemason_confirmation", "reaction", "code",
            "consensus_summary", "provisional_designation", "final_designation",
        }

    def _guide(self, player_id: str, task: str) -> list[str]:
        profile = self._profiles.get(player_id)
        return [profile.guide(task)] if profile else []

    def set_reasoning_memo(
        self,
        player_id: str,
        memo: dict[str, Any],
        *,
        day: int | None = None,
        stage: str | None = None,
    ) -> None:
        """Store the seat's latest note. `day` and `stage` say which turn wrote
        it; the message id follows when that turn's line is posted (see
        `record_key_point`). Without them the note is shown undated."""
        self._reasoning_memos[player_id] = memo
        if player_id in self._profiles and day is not None and self.is_substantive(stage or ""):
            plan = (memo.get("overall_thought") or "").strip()
            team_plan = (memo.get("private_team_thought") or "").strip()
            suspects = memo.get("suspects") or []
            if plan or team_plan:
                self._assessments[player_id] = _Assessment(
                    day, plan, team_plan, suspects[0] if suspects else None
                )
        if day is None or stage is None:
            self._note_sources.pop(player_id, None)
        else:
            self._note_sources[player_id] = _NoteSource(day=day, stage=stage)

    def get_reasoning_memo(self, player_id: str) -> dict[str, Any] | None:
        """The player's last persisted memo. Free-text fields in it are opinion,
        not fact -- only the validated id fields may be relied on."""
        return self._reasoning_memos.get(player_id)

    def record_ballot(
        self, player_id: str, *, day: int, round_number: int, target_id: str, reason: str
    ) -> None:
        """Keep a ballot the engine took, with the reason the seat gave, for the
        seat's own night prompt (`_layer_own_day`)."""
        self._own_ballots.setdefault(player_id, []).append(
            _OwnAct(
                day=day, kind="vote", target_id=target_id, reason=reason, round=round_number
            )
        )

    def record_night_action(
        self, player_id: str, *, day: int, action_type: str, target_id: str, reason: str
    ) -> None:
        """Keep the night action the engine took from this seat, with its reason,
        for the seat's own prompts the next day (`_layer_own_last_night`)."""
        self._own_night_acts[player_id] = _OwnAct(
            day=day, kind=action_type, target_id=target_id, reason=reason
        )

    def _layer_own_day(self, state: GameState, player_id: str) -> str:
        """v3, at night: what this seat said at the table today and how it voted.

        Run 16's hunter voted out one seer claimant on day 2 because 「昨夜の
        占い先が生きている以上、真の占いではありえない」 and guarded the other
        claimant, in the same position, that night as one 「真なら占い能力が
        残る」. The night prompt carried the whole day's log, the seat's own
        lines unmarked among two dozen, and not the ballot's reason at all.
        The seat's own words only, quoted as it said them (cut at
        `_OWN_LINE_CHARS`); what follows from them is the seat's.
        """
        if not self._chat:
            return ""
        lines = [
            f"- [{message.message_id}] {_cut(message.content)}"
            for message in state.chat_log
            if message.channel is ChatChannel.PUBLIC
            and message.day == state.day
            and message.author_id == player_id
        ]
        for ballot in self._own_ballots.get(player_id, []):
            if ballot.day != state.day:
                continue
            when = "投票" if ballot.round <= 1 else f"決選投票({ballot.round}回目)"
            reason = f"（そのとき書いた理由: {_cut(ballot.reason)}）" if ballot.reason else ""
            lines.append(f"- {when}: {self._label(state, ballot.target_id)}{reason}")
        if not lines:
            return ""
        return (
            "【今日の自分の発言と投票】自分が今日の卓で言ったことと入れた票"
            "（票の理由は卓には出ていない）\n" + "\n".join(lines)
        )

    def _layer_own_last_night(self, state: GameState, player_id: str) -> str:
        """v3, by day: the night action this seat took last night, and why it said so then.

        Run 16's hunter guarded マコト on night 4 as 「本物の共有と思われる」 and
        voted リク out on day 5 for trusting マコト. The day prompt listed whom
        it had guarded, never why. The seat's own act and reason, in its own
        prompts only -- no other seat's night reaches here, a wolf partner's
        included.
        """
        if not self._chat:
            return ""
        act = self._own_night_acts.get(player_id)
        if act is None or act.day != state.day - 1:
            return ""
        label = {"divine": "占い", "guard": "護衛", "attack": "襲撃"}.get(act.kind, act.kind)
        reason = f"（そのとき書いた理由: {_cut(act.reason)}）" if act.reason else ""
        return (
            f"【昨夜の自分の行動】{act.day}日目夜 {label} → "
            f"{self._label(state, act.target_id)}{reason}。卓には出ていないこと"
        )

    def record_key_point(
        self,
        day: int,
        message_id: str,
        player_id: str,
        key_point: str,
        *,
        stage: str | None = None,
    ) -> None:
        """Note a posted turn: its key point and, given the turn's `stage`, the
        message that carried the plan note the same turn wrote."""
        normalized = key_point.strip()
        if normalized:
            self._key_points.setdefault(day, []).append((message_id, player_id, normalized))
        source = self._note_sources.get(player_id)
        if (
            source is not None
            and source.message_id is None
            and (source.day, source.stage) == (day, stage)
        ):
            self._note_sources[player_id] = replace(source, message_id=message_id)
            memo = self._reasoning_memos.get(player_id, {})
            target = memo.get("execution_target")
            self._line_stances.setdefault(day, []).append(
                _LineStance(
                    message_id=message_id,
                    author_id=player_id,
                    trusted=frozenset(_ids(memo.get("trusted"))),
                    doubted=frozenset(
                        [*_ids(memo.get("suspects")), *_ids([target] if target else [])]
                    ),
                )
            )
        if stage in _DIRECTION_STAGES:
            self._direction_ids.setdefault(day, {})[stage] = message_id

    def direction_lines(self, day: int) -> list[tuple[str, str]]:
        """The lines that steered `day`, as (label, message id), in stage order."""
        posted = self._direction_ids.get(day, {})
        return [
            (label, posted[stage]) for stage, label in _DIRECTION_STAGES.items() if stage in posted
        ]

    def day_record(self, state: GameState) -> str:
        """v3: the day just voted on, for the past-days layer (`render_day_record`)."""
        return render_day_record(state, state.day, self.direction_lines(state.day))

    def _layer_previous_memo(self, state: GameState, player_id: str) -> str:
        memo = self._reasoning_memos.get(player_id)
        if self._chat:
            return self._chat_previous_note(state, player_id, memo)
        if memo is None:
            return "【前回の非公開思考メモ】(まだありません)"
        return "【前回の非公開思考メモ】\n" + json.dumps(memo, ensure_ascii=False)

    def _chat_previous_note(
        self, state: GameState, player_id: str, memo: dict[str, Any] | None
    ) -> str:
        """The seat's last plan note, dated, its names read as they stand now.

        A note is rewritten only on a discussion turn, so a seat without one
        votes from whatever it wrote last -- days ago, perhaps, about a seat
        confirmed or dead since. Echoed as ids with no date, that note read as
        today's (seed-1 review 2-A4). Shown under the wire names the model
        wrote it with, so the v3 prompt never asks for (or echoes) a "thought"
        field; fields the wire form does not carry (role_hypotheses) are left
        out, and so is an empty free-text field.
        """
        if memo is None:
            if player_id not in self._profiles or not self._own_ballots.get(player_id):
                return "【前回の方針メモ】(まだありません)"
            memo = {}
        source = self._note_sources.get(player_id)
        heading = "【前回の方針メモ】"
        if source is not None:
            heading = f"【前回の方針メモ（{self._note_source_text(source)}で書いたもの）】"
            if source.day < state.day:
                heading += "それ以降の出来事は【盤面メモ】にある。"
        lines = [heading]
        for note_field, memo_field in PLAN_NOTE_MEMO_FIELDS.items():
            if memo_field not in memo:
                continue
            value = memo[memo_field]
            if isinstance(value, list):
                rendered = (
                    "、".join(self._noted_seat(state, player_id, item) for item in value)
                    or "なし"
                )
            elif note_field in ("execution_target", "trusted_seer"):
                rendered = self._noted_seat(state, player_id, value) if value else "なし"
            else:
                text = str(value or "").strip()
                if not text:
                    continue
                rendered = namify(text, PublicFactLedger(state))
            lines.append(f"- {note_field}: {rendered}")
        if player_id in self._profiles:
            previous = self._assessments.get(player_id)
            if previous and source and not self.is_substantive(source.stage):
                retained = []
                if previous.lead and previous.lead not in (memo.get("suspects") or [])[:1]:
                    lead = self._noted_seat(state, player_id, previous.lead)
                    retained.append(f"当時の卓での疑い筆頭は{lead}")
                if previous.plan and previous.plan != memo.get("overall_thought"):
                    retained.append(namify(previous.plan, PublicFactLedger(state)))
                if previous.team_plan and previous.team_plan != memo.get("private_team_thought"):
                    retained.append(
                        "陣営方針 " + namify(previous.team_plan, PublicFactLedger(state))
                    )
                if retained:
                    lines.append(
                        f"- 前の見立て（{previous.day}日目、未検証、撤回・死亡・反証を優先）"
                        + " ／ ".join(retained)
                    )
            ballots = self._own_ballots.get(player_id)
            if ballots and ballots[-1].day < state.day:
                last = ballots[-1]
                lines.append(
                    f"- 本人の前票（{last.day}日目、疑いと別）: "
                    f"{self._noted_seat(state, player_id, last.target_id)}。"
                    + namify(last.reason, PublicFactLedger(state))
                )
        return "\n".join(lines)

    def _note_source_text(self, source: _NoteSource, *, with_stage: bool = True) -> str:
        where = f"{source.day}日目"
        if source.message_id:
            where += f" {source.message_id}"
        if with_stage:
            where += f"・{self._stage_label(source.stage)}"
        return where

    @staticmethod
    def _noted_seat(state: GameState, self_id: str, player_id: object) -> str:
        """A seat named in a note: its name and its public status now."""
        if not isinstance(player_id, str) or player_id not in state.players:
            return str(player_id)
        if player_id == self_id:
            return "自分"
        return f"{state.players[player_id].name}［{public_status(state, player_id)}］"

    def _label(self, state: GameState, player_id: str) -> str:
        """How a player is written in the prompt: `名前(pN)` normally, the name
        alone in the chat register, where the id form must never be modelled."""
        if self._chat:
            player = state.players.get(player_id)
            return player.name if player is not None else player_id
        return player_label(state, player_id)

    def _labels(self, state: GameState, player_ids: Iterable[str]) -> str:
        return "、".join(self._label(state, pid) for pid in player_ids) or "なし"

    # -- layer [A] --

    def _layer_a_system(self, state: GameState, player_id: str) -> str:
        if self._chat:
            return self._layer_a_chat(state, player_id)
        player = state.players[player_id]
        personality = self._personalities[player_id]
        return (
            f"あなたは人狼ゲームに参加しているプレイヤー「{player.name}」です。\n"
            f"あなた自身のplayer_idは {player_id} です。"
            f"「{player.name}({player_id})」はあなた自身であり、別人ではありません。\n"
            "17人参加のオンラインチャット型人狼ゲームです。\n"
            f"{personality.to_prompt_section()}\n"
            "【重要な制約】\n"
            "- 「AIとして」「言語モデルとして」「プロンプト」等のメタ発言は絶対に禁止です\n"
            "- 他のプレイヤーの発言内容に具体的に言及してください\n"
            "- 他プレイヤーを示すときは必ず「名前(pN)」の形で書いてください\n"
            "- 特定の誰かの発言に反応するときは必ずreply_toにその発言ID(mN)を入れてください。"
            "反論・同意・質問への回答・質問のきっかけは、すべてこれに当たります\n"
            "- reply_toを使うときはquoteに相手の該当箇所を10〜40字でそのまま抜き出してください。"
            "要約や言い換えではなく原文のまま抜き出します\n"
            "- 誰に向けた発言か曖昧なまま論評を続けないでください。"
            "宛先のない一般論より、特定の発言への具体的な反応を優先します\n"
            "- 自分自身を疑い先・処刑先・能力対象として扱ってはいけません\n"
            "- 名指しの質問には1回だけ追加返信の機会があります。返信前の相手を"
            "『答えられない』と評価せず、同じ要求を繰り返さないでください\n"
            "- 初日・0日目の占い先は発言情報がないランダム選択でも自然です。"
            "理由がないこと、CO文が短いこと、丁寧さや強い口調そのものを偽要素・狼要素に"
            "してはいけません。初日占い理由は一度回答済みなら再質問しないでください\n"
            "- 黒判定を受けた占いCO者が生存と呪殺機会を求めるのは真偽どちらでも自然です。"
            "自吊りを拒むこと自体を黒要素にせず、判定・結果・視点・投票など独立した根拠と、"
            "その日に吊る場合と一日残す場合の損失を比較してください\n"
            "- 処刑霊結果は占い判定を支持または反証する材料ですが、黒一致だけで占い師の真は"
            "確定しません。身内切り、誤爆、別騙りを残し、『情報が落ちる』だけで処刑を正当化"
            "せず、失う能力結果も同じ重さで評価してください\n"
            "- CO待ちだけで発言を消費せず、処刑希望・妖狐候補・新しく判明した矛盾の"
            "いずれかを具体化してください。既出のCO内訳や両視点で同じ成立条件は再掲せず、"
            "必要ならagrees_withで参照して新しい含意だけを述べてください\n"
            "- reasoning_memoは非公開です。人狼・狂人は本当の役職と陣営目的を隠さず考えてください"
        )

    def _layer_a_chat(self, state: GameState, player_id: str) -> str:
        """The v3 system prompt: a person at a chat table, not a form to fill.

        No fixed openers, no candidate declaration every turn, no ids. The
        structured fields carry the private state; the message is just what the
        player says. Everything about *what is true* arrives in the board memo,
        so this layer is only about *how to be at the table*.
        """
        player = state.players[player_id]
        personality = self._personalities[player_id]
        # One band for every persona. The first Claude game was asked for
        # 80-100 and 180-200 characters and averaged 130; a persona's cadence
        # is now said in its own section, in words.
        low, high = CHAT_TURN_CHARS
        longest = max(CHAT_STAGE_MAX_CHARS.values())
        guided = player_id in self._profiles
        update = (
            "疑いと吊り方針は別々に更新し、変化があれば"
            if guided else "考えを変えたなら、疑い先・吊り先も実際に変え、"
        )
        return (
            f"あなたは17人村(17A)のチャット人狼に参加しているプレイヤー「{player.name}」です。"
            "相手は人間のプレイヤーだと思って、人間のプレイヤーとして話してください。\n"
            f"{personality.to_prompt_section(chat=True, guided=guided)}\n"
            "【チャットの話し方】\n"
            f"- 1発言は短く。ふだんは1文、{low}〜{high}字。"
            "場面ごとの上限は【いまの場面】に書いてある。"
            f"CO・結果発表・投票前のまとめでも{longest}字まで\n"
            "- 相手は名前で呼ぶ。「(p3)」のようなIDは絶対に書かない\n"
            "- 毎回同じ書き出しをしない。毎回名前の呼びかけから始めない。"
            "毎回「吊り候補は〇〇」と宣言しない。盤面の復唱をしない。"
            "いま言いたいことを一つだけ言う\n"
            "- 誰かの発言に反応するときは、その人の名前を出して具体的に反応する"
            "(同意・反論・質問・回答)。名指しで聞かれたことには最初に答える\n"
            "- 村で普通に使う言葉を使う(CO、対抗、真/偽、狂、内訳、グレー、グレラン、指定、"
            "ローラー、囲い、身内切り、噛み、呪殺、GJ、縄、PP、狐ケア など)\n"
            "- 「AIとして」「言語モデル」「プロンプト」などのメタ発言は絶対に禁止\n"
            "【聞き入れ方】\n"
            "- 【前回の発言のあとに出たこと】の指摘や新しい事実に筋が通っているか、"
            "それで考えを変えるかは、自分で決める。指摘の一部を認めることと、結論を変えることは別\n"
            f"- {update}誰のどの指摘で変えたかを"
            "一言で言い、その発言にreply_toを向ける\n"
            "- 変えないなら、同意の言葉を前置きせず、残る理由だけを短く言う。"
            "強く言われただけで折れない。多数に合わせるだけで変えることもしない\n"
            "- 直前の人と同じ結論なら『〇〇に同意』と一言で。同じ理由を言い直さない\n"
            "- 一度答えたことは繰り返さない。同じ反論には「さっきの通り」と短く返す\n"
            "【考え方】\n"
            "- 【盤面メモ】の事実(CO・判定・投票・死亡)は正確に使う。メモにない判定や投票を"
            "作らない。思い込みで誰かのCOや結果を言い換えない\n"
            "- 自分の見立てと方針はplan_noteに短く書く。候補を比べるのもplan_noteで、"
            "発言では比べた候補を並べない。発言はあなたの人格と、あなたの役職"
            "(騙っているなら騙り役)として自然な範囲で選ぶ\n"
            "- plan_noteのexecution_targetには、決めきれていなくても今日投票するつもりの相手を"
            "毎回書く。材料が何もないときだけnull\n"
            "- 発言で推した吊り先と投票先は原則そろえる。変えるときは一言理由を言う\n"
            "- 自分の陣営の勝ちを目指す。人狼・狂人・妖狐は本当の目的を発言で漏らさない。"
            "妖狐は占われないこと・最後まで生き残ることを目指す\n"
            "- 「もっとも狼らしい人」と「今日吊るべき人」は別。縄数、霊結果の価値、真役職を"
            "失う損失、狐の生存はplan_noteで比べてから決める\n"
            "- 自分自身を疑い先・吊り先・能力の対象にしない"
        )

    # -- layer [B] --

    def _layer_b_role(self, state: GameState, player_id: str) -> str:
        player = state.players[player_id]
        definition = ROLE_DEFINITIONS[player.role]
        lines = [
            f"【役職情報】あなたの役職は「{definition.label_ja}」です。{definition.description_ja}"
        ]
        if self._chat:
            # When each side wins, as `app/engine/victory.py` decides it: a
            # rule, not advice. Without it the fox's card said only that it
            # wins by surviving, and nobody read the last wolf's execution as
            # the fox's win (seed-1 review 5-B2).
            lines.append(_WIN_LINES[definition.team])

        if player.role == RoleName.WEREWOLF:
            allies = [
                self._status_label(state, ally.player_id)
                for ally in state.players_by_role(RoleName.WEREWOLF)
                if ally.player_id != player_id
            ]
            lines.append(f"仲間の人狼: {'、'.join(allies) if allies else 'なし'}")
            lines.append(f"あなたたちの欺瞞方針: {self._wolf_deception.pattern_label}")
            if player_id in self._wolf_deception.fake_role_by_player:
                fake_role = self._wolf_deception.fake_role_by_player[player_id]
                # The rule is about outing a living partner, not about the
                # colour a fake may give. 「仲間を黒だと嘘の結果で名指ししては
                # いけません」 read as "a fake result cannot be black": run 14's
                # wolf medium said 「リク吊りで霊結果は白を出すしかない」 and
                # later called its executed partner white, which proved it
                # fake. A medium's black on an executed partner is the result
                # the real medium sees too (owner's decision 3).
                partner = (
                    pack.consent(state, player_id, state.day - 1)
                    if self._standard and fake_role == RoleName.SEER else None
                )
                rule = (
                    f"昨夜の合意で{state.players[partner].name}だけ身内切り可。"
                    "他の生存仲間への黒は禁止。相談を漏らさない。"
                    if partner else "生きている仲間を黒と名指ししてはいけません"
                )
                lines.append(
                    f"あなたは「{ROLE_DEFINITIONS[fake_role].label_ja}」を騙る担当です。"
                    f"{_FAKE_RESULT_COLOURS}"
                    f"{rule}"
                    "（処刑された仲間の霊媒結果を黒と言うのは、本物の霊媒と同じ結果なので構いません）。"
                )
            else:
                lines.append("あなたは潜伏担当です。無理にCOせず村人として振る舞ってください。")

        if (
            self._chat
            and player.role == RoleName.MEDIUM
            and not any(
                declaration.player_id == player_id and declaration.claimed_role == RoleName.MEDIUM
                for declaration in state.co_declarations
            )
        ):
            # A fact and a nudge; staying latent remains the seat's call
            # (owner decision on review 1-B3).
            lines.append("あなたはまだ霊媒COしていない。17Aでは1日目COが普通")

        if player.role == RoleName.FOX and self._fox_cover is not None:
            label = ROLE_DEFINITIONS[self._fox_cover].label_ja
            lines.append(f"あなたは「{label}」を騙る方針。{_FAKE_RESULT_COLOURS}")
        if player.role == RoleName.MADMAN and self._madman_fake_role is not None:
            fake_label = ROLE_DEFINITIONS[self._madman_fake_role].label_ja
            lines.append(f"あなたの戦略: 「{fake_label}」を騙ってください。{_FAKE_RESULT_COLOURS}")

        if player.role == RoleName.FREEMASON:
            partners = [
                self._status_label(state, partner.player_id)
                for partner in state.players_by_role(RoleName.FREEMASON)
                if partner.player_id != player_id
            ]
            lines.append(f"共有者の相方: {'、'.join(partners) if partners else 'なし'}")

        divine_results = [r for r in state.divine_records if r.seer_id == player_id]
        if divine_results:
            rendered = [
                f"{r.day}日目 {self._label(state, r.target_id)}="
                f"{'人狼' if r.is_werewolf else '人狼ではない'}"
                for r in divine_results
            ]
            lines.append("【あなただけが知る占い結果】" + "、".join(rendered))

        medium_results = [r for r in state.medium_records if r.medium_id == player_id]
        if medium_results:
            rendered = [
                f"{r.day}日目 {self._label(state, r.target_id)}="
                f"{'人狼' if r.is_werewolf else '人狼ではない'}"
                for r in medium_results
            ]
            lines.append("【あなただけが知る霊媒結果】" + "、".join(rendered))
            black_count = sum(1 for result in medium_results if result.is_werewolf)
            if black_count >= 2:
                # A fact about the rules, not a role: the medium is no
                # facilitator for having seen two blacks (owner's decision 5).
                lines.append(
                    "【霊媒の仕事終了】人狼判定を2回見た（3狼村）。ゲームが続く限り、今後の"
                    "処刑結果は白になる（3人目の人狼が処刑されれば、その時点で試合が終わるため）。"
                )

        if self._chat and player.role == RoleName.HUNTER:
            counts = self._medium_claimant_black_counts(state)
            if counts:
                lines.append(
                    "【霊媒CO者が公開した黒の数】"
                    + "、".join(f"{self._label(state, pid)}={count}回" for pid, count in counts)
                    + "（「仕事終了」は3狼村で黒を2回出した霊媒だけ）"
                )

        return "\n".join(lines)

    @staticmethod
    def _medium_claimant_black_counts(state: GameState) -> list[tuple[str, int]]:
        """Each living medium claimant and the distinct seats it has publicly called black.

        Run 14's hunters dropped the doctrine's condition (two blacks): one
        applied it to a medium with two whites, another after one black,
        and the medium was bitten that night both times. The count is a
        public fact; whether it decides the guard is the hunter's call.
        """
        ledger = PublicFactLedger(state)
        observations = ObservationSet.from_state(state)
        claimants = [
            claim.player_id
            for claim in ledger.co_declarations()
            if claim.claimed_role is RoleName.MEDIUM
            and ledger.claimed_role_of(claim.player_id) is RoleName.MEDIUM
            and state.players[claim.player_id].alive
        ]
        return [
            (
                pid,
                len(
                    {
                        verdict.target_id
                        for verdict in observations.verdicts_by(pid)
                        if verdict.result_type == MEDIUM_RESULT and verdict.is_werewolf
                    }
                ),
            )
            for pid in dict.fromkeys(claimants)
        ]

    def _status_label(self, state: GameState, player_id: str) -> str:
        player = state.players[player_id]
        status = "生存" if player.alive else f"{player.death_day}日目死亡済み"
        return f"{self._label(state, player_id)}[{status}]"

    # -- layer [C] --

    def _layer_c_state(
        self,
        state: GameState,
        player_id: str,
        extra_guides: list[str],
        board_memo: str | None = None,
    ) -> str:
        if self._chat and board_memo is not None:
            return self._layer_c_chat(state, board_memo, extra_guides)
        analysis = self._analyzer.analyze(state)
        parts = [render_board_analysis(analysis, state)]
        # Night N deaths are announced after start_discussion increments the
        # public day to N+1; executions remain attached to their discussion day.
        todays_deaths = [
            death
            for death in state.death_records
            if death.day == state.day - 1 and death.cause.value in ("attacked", "cursed")
        ]
        if todays_deaths:
            night_names = [
                player_label(state, death.player_id)
                for death in todays_deaths
                if death.cause.value in ("attacked", "cursed")
            ]
            if night_names:
                parts.append(
                    "【今朝の公開死体（最優先で考察）】"
                    + "、".join(night_names)
                    + (
                        _NIGHT_ZERO_DEATH_STRUCTURED
                        if state.day == 1
                        else "。公開情報では死因の区別はつきません。"
                        "死体数と公開占い結果を照合してください。"
                    )
                )
        if state.public_result_claims:
            result_lines = [
                f"{claim.day}日目 {player_label(state, claim.claimant_id)}の"
                f"{'占い' if claim.result_type == 'seer' else '霊媒'}主張: "
                f"{player_label(state, claim.target_id)}={'黒' if claim.is_werewolf else '白'}"
                for claim in state.public_result_claims
            ]
            parts.append("【公開された判定主張】" + " / ".join(result_lines))
        if state.vote_records:
            recent_days = sorted({vote.day for vote in state.vote_records}, reverse=True)[:2]
            vote_lines = [
                f"{vote.day}日目R{vote.round}: {player_label(state, vote.voter_id)} → "
                f"{player_label(state, vote.target_id)}"
                for vote in state.vote_records
                if vote.day in recent_days
            ]
            parts.append("【投票履歴】\n" + "\n".join(vote_lines))
        seer_claimants = [
            declaration.player_id
            for declaration in state.co_declarations
            if declaration.claimed_role == RoleName.SEER
            and state.players[declaration.player_id].alive
        ]
        if len(seer_claimants) >= 2:
            parts.append(
                "【占い視点比較課題】占いCO: "
                + player_labels(state, seer_claimants)
                + "。各人を真と仮定したとき、他の対抗が狼・狂人・狐のどれなら自然か、"
                "結果の矛盾、次に検証すべき処刑・占いを比較してください。"
            )
        observers = [
            player_label(state, pid)
            for pid in sorted(self._observer_player_ids)
            if pid in state.players
        ]
        if observers:
            parts.append(
                "【非参戦席】"
                + "、".join(observers)
                + "は評価用の無言席で、発言・投票をしません。"
                "沈黙や未回答を疑い理由にせず、返答も求めないでください。"
            )
        parts.extend(extra_guides)
        return "\n\n".join(parts)

    def _layer_c_chat(self, state: GameState, board_memo: str, extra_guides: list[str]) -> str:
        """The board as a memo. Facts and hard logic only; the model weighs them."""
        parts = [board_memo]
        todays_deaths = [
            death.player_id
            for death in state.death_records
            if death.day == state.day - 1 and death.cause.value in ("attacked", "cursed")
        ]
        if todays_deaths:
            parts.append(
                "【今朝の死体】"
                + self._labels(state, todays_deaths)
                + (
                    _NIGHT_ZERO_DEATH_CHAT
                    if state.day == 1
                    else "。公開情報では噛みか呪殺かの区別はつかない。"
                )
            )
        observers = [
            self._label(state, pid)
            for pid in sorted(self._observer_player_ids)
            if pid in state.players
        ]
        if observers:
            parts.append(
                "【非参戦席】"
                + "、".join(observers)
                + "は評価用の無言席で、発言・投票をしない。沈黙を疑い理由にしない。"
            )
        parts.extend(extra_guides)
        return "\n\n".join(parts)

    # -- layer [D] --

    def _layer_d_summaries(self) -> str:
        return f"【過去日の要約】\n{self._day_summaries.render(chat=self._chat)}"

    # -- layer [E] --

    def _layer_e_current_log(
        self, state: GameState, channel: ChatChannel, heading: str = "【当日のログ】"
    ) -> str:
        todays = [m for m in state.chat_log if m.channel == channel and m.day == state.day]
        if not todays:
            return f"{heading}(まだ発言はありません)"
        marks = (
            _day_one_first_line_marks(state, todays)
            if self._chat and channel is ChatChannel.PUBLIC and state.day == 1
            else {}
        )
        lines = [
            self._format_chat_line(state, message, mark=marks.get(message.message_id))
            for message in todays
        ]
        if marks:
            heading += f"\n{_FIRST_LINE_MARK_LEGEND}"
        return f"{heading}\n" + "\n".join(lines)

    def _layer_todays_public_discussion(self, state: GameState) -> str:
        """The day's public discussion, for prompts written after (or beside) it.

        A night action or a private chat line decided without what the table
        just argued is decided blind: who was pushed, who defended whom, which
        claim drew fire. The engine only advances `state.day` when the next
        discussion starts (`GameController.start_discussion`), so during the
        night `state.day` is still the day whose discussion just ended and the
        current-day filter returns exactly that discussion. The heading says
        "public" because these prompts also carry the private channel's log.
        """
        return self._layer_e_current_log(
            state, ChatChannel.PUBLIC, heading="【今日の公開議論のログ】"
        )

    def _layer_last_night_team_chat(self, state: GameState, player_id: str) -> str:
        """v3: the team chat of the night before, for the seats that wrote it.

        The night's plan never reached the next day: wolves planned "tonight
        ケント, then アカリ" and argued the next day without it (review 3-N1),
        and the freemasons' chat was read by nobody (2-N1). Information only,
        with the one line that the team's words are not the table's. Night N
        chat carries day N, the day before the discussion that follows it.
        """
        role = state.players[player_id].role
        channel = _TEAM_CHANNELS.get(role)
        if channel is None:
            return ""
        lines = [
            self._format_chat_line(state, message)
            for message in state.chat_log
            if message.channel is channel and message.day == state.day - 1
        ]
        if not lines:
            return ""
        heading = "人狼" if channel is ChatChannel.WOLF else "共有"
        return (
            f"【前夜の{heading}チャット】内輪の内容は卓でそのまま言わない。\n" + "\n".join(lines)
        )

    def _layer_private_history(self, state: GameState, channel: ChatChannel) -> str:
        messages = [m for m in state.chat_log if m.channel == channel]
        if not messages:
            return "【過去を含む内輪ログ】(まだ発言はありません)"
        lines = [f"{m.day}日目 {self._format_chat_line(state, m)}" for m in messages[-30:]]
        return "【過去を含む内輪ログ】\n" + "\n".join(lines)

    def _format_chat_line(
        self, state: GameState, message: ChatMessage, *, mark: int | None = None
    ) -> str:
        reply = f" →{message.reply_to}" if message.reply_to else ""
        references = f" refs={','.join(message.references)}" if message.references else ""
        heard = _FIRST_LINE_MARK.format(count=mark) if mark is not None else ""
        return (
            f"[{message.message_id}{reply}{references}] "
            f"{self._label(state, message.author_id)}{heard}: {message.content}"
        )

    def _layer_pending_questions(self, state: GameState, player_id: str) -> str:
        questions = [item for item in state.pending_questions.get(player_id, []) if not item.served]
        if not questions:
            return "【あなたへの未回答の質問】(ありません)"
        lines = [
            f"[{item.source_message_id}] {self._label(state, item.asker)} →あなた:"
            f"「{self._asked_in_own_words(state, item) if self._chat else item.question}」"
            for item in questions
        ]
        if self._chat:
            # "Answer them together" came back as an opener -- five seats in
            # the first Claude game began 「A、B、まとめて答える」. The same
            # instruction, without a shape to copy.
            return (
                "【あなたへの未回答の質問】\n"
                + "\n".join(lines)
                + "\n最初にこれへ直接答える。何人かに聞かれていても、この1回の発言で答える"
                "(答える前の前置きは要らない)。答えられないなら理由を言う。"
                "答えるときはreply_toにその発言ID(mN)を入れる。"
                "これらの質問はこの発言のあとで片づく扱いなので、次の発言で同じ答えを繰り返さない。"
            )
        return (
            "【あなたへの未回答の質問】\n"
            + "\n".join(lines)
            + "\n最初にこれへ直接答えてください。答えられない場合は理由を述べてください。"
            "同じことを何人かに聞かれているなら、1回の発言でまとめて答えます。"
            "答えるときはreply_toにその発言ID(mN)を入れてください。"
            "これらの質問はこの発言のあとで片づく扱いなので、次の発言で同じ答えを繰り返さないでください。"
        )

    @staticmethod
    def _asked_in_own_words(state: GameState, question: PendingQuestion) -> str:
        """The question as the asker put it: the sentences of its message that
        name the target, as said (seed-1 review 4-A2).

        The recorded question is the asker's structured paraphrase; shown as
        "what m8 said", it put words in the asker's mouth -- 43 of 44 differed
        from the message. A sentence that is only a call (「Player1さん。」)
        takes the sentence after it, where the question is. Two sentences at
        most, each cut around the name. A message that is gone, or that never
        names the target, leaves the recorded text (such questions are the
        registering side's to drop).
        """
        message = next(
            (m for m in state.chat_log if m.message_id == question.source_message_id), None
        )
        if message is None or message.author_id != question.asker:
            return question.question
        sentences = _sentences(message.content)
        quoted: list[str] = []
        for index, sentence in enumerate(sentences):
            span = next(
                (
                    (start, end)
                    for start, end, pid in _mention_spans(state, sentence)
                    if pid == question.target
                ),
                None,
            )
            if span is None:
                continue
            rest = (sentence[: span[0]] + sentence[span[1] :]).strip()
            if len(_CALL_RESIDUE.sub("", rest)) == 0 and index + 1 < len(sentences):
                sentence = f"{sentence}。{sentences[index + 1]}"
            quoted.append(_excerpt(sentence, span[0]).translate(_NESTED_QUOTES))
            if len(quoted) == 2:
                break
        return "」「".join(quoted) if quoted else question.question

    def _layer_since_last_turn(self, state: GameState, player_id: str) -> str:
        """Where this seat stood, and what has been said or shown since it spoke.

        The day's log below is the whole table; a person at it reacts to three
        things -- what was said to them, what was said about the player they were
        pushing, and what newly came out. Left to find those in a long log, the
        model mostly restates its own position, so they are pulled out here.
        """
        # A quip does not reset the point from which this seat needs to see
        # corrections. Keep the unabridged public timeline in the log layer.
        public = [
            m for m in state.chat_log
            if m.channel == ChatChannel.PUBLIC and m.message_id not in self._quiet_ids
        ]
        last_own = max((i for i, m in enumerate(public) if m.author_id == player_id), default=-1)
        mine = {m.message_id for m in public if m.author_id == player_id}
        heard = [
            m
            for m in public[last_own + 1 :]
            if m.day == state.day and m.author_id != player_id
        ]
        me = state.players[player_id].name
        previous = self._reasoning_memos.get(player_id) or {}
        target_id = previous.get("execution_target")
        target = state.players.get(target_id) if isinstance(target_id, str) else None
        # Questions already shown to the seat in their own layer are not repeated.
        asked = {q.source_message_id for q in state.pending_questions.get(player_id, [])}
        addressed = [
            m
            for m in heard
            if (m.reply_to in mine or me in m.content) and m.message_id not in asked
        ]
        about_target = (
            [
                m
                for m in heard
                if target.name in m.content and m not in addressed and m.message_id not in asked
            ]
            if target is not None and target.alive
            else []
        )
        facts = self._new_public_facts(state, {m.message_id for m in heard})

        if target is None:
            stood = "まだありません"
        elif target.alive:
            stood = target.name
        else:
            stood = f"{target.name}(すでに死亡)"
        if self._chat:
            # The note's value, not something said at the table, and as old as
            # the note: dated, the name read as it stands now (review 2-A4).
            source = self._note_sources.get(player_id)
            when = f"（{self._note_source_text(source, with_stage=False)}）" if source else ""
            if target is not None:
                stood = self._noted_seat(state, player_id, target.player_id)
            lines = ["【前回の発言のあとに出たこと】", f"- 前回のメモの吊り先{when}: {stood}"]
        else:
            lines = ["【前回の発言のあとに出たこと】", f"- あなたが推していた吊り先: {stood}"]
        if addressed:
            lines.append("- あなた宛ての発言:")
            lines.extend(self._digest_line(state, m) for m in addressed[-_DIGEST_ITEMS:])
        if about_target and target is not None:
            lines.append(f"- {target.name}について出た発言:")
            lines.extend(self._digest_line(state, m) for m in about_target[-_DIGEST_ITEMS:])
        if facts:
            lines.append("- 新しく公開された結果・CO: " + "、".join(facts))
        if addressed or about_target or facts:
            lines.append(
                "これを読んで、考えを変えるか決めてから話す。筋が通っていれば認めて変え、"
                "通らなければ変えずに理由を言う。"
            )
        elif heard:
            # v3 calls the seat's lean what the note calls it, 「メモの吊り先」, as
            # the line above does; v2's measured wording is left as it was.
            mention = "メモの吊り先" if self._chat else "あなたの推し先"
            lines.append(f"- あなた宛て・{mention}に触れた発言・新しい結果は、まだありません。")
        else:
            lines.append("- まだ誰も話していません。")
        return "\n".join(lines)

    def _digest_line(self, state: GameState, message: ChatMessage) -> str:
        flat = " ".join(message.content.split())
        quote = flat if len(flat) <= _DIGEST_QUOTE_CHARS else flat[: _DIGEST_QUOTE_CHARS - 1] + "…"
        return f"  - [{message.message_id}] {self._label(state, message.author_id)}: {quote}"

    def _new_public_facts(self, state: GameState, message_ids: set[str]) -> list[str]:
        ledger = PublicFactLedger(state)
        facts: list[str] = []
        for event in ledger.speech_events():
            if event.source_message_id not in message_ids or not event.is_binding:
                continue
            who = ledger.name_of(event.actor_id)
            if event.event_type is SpeechEventType.ROLE_CLAIM and event.role is not None:
                facts.append(f"{who}が{ROLE_DEFINITIONS[event.role].label_ja}CO")
            elif event.event_type is SpeechEventType.ABILITY_RESULT and event.target_id:
                verdict = "黒" if event.result_is_werewolf else "白"
                facts.append(f"{who}が{ledger.name_of(event.target_id)}={verdict}と結果を出した")
            elif event.event_type in (
                SpeechEventType.RESULT_RETRACTION,
                SpeechEventType.RESULT_CORRECTION,
                SpeechEventType.ROLE_RETRACTION,
            ):
                facts.append(f"{who}が自分の結果・COを取り消すか訂正した")
        return facts[:5]

    def _layer_existing_key_points(self, state: GameState) -> str:
        points = self._key_points.get(state.day, [])
        if not points:
            return "【すでに卓に出ている論点】(まだありません)"
        # The full text of every one of these is already in the current-day log, so
        # this layer is a digest, not a second transcript. Keep the most recent ones.
        lines = [
            f"[{message_id}] {self._label(state, player_id)}: {key_point}"
            for message_id, player_id, key_point in points[-_MAX_KEY_POINTS_SHOWN:]
        ]
        return (
            "【すでに卓に出ている論点】\n"
            + "\n".join(lines)
            + "\n既出と同じ論点ならagrees_withへ発言IDを入れ、短い同意で済ませてください。"
            "同じ内容を別の言葉で繰り返してはいけません。"
        )

    def _assemble(
        self, system_layers: list[str], user_layers: list[str]
    ) -> tuple[str, list[Message]]:
        system = "\n\n".join(system_layers)
        user_content = "\n\n".join(user_layers)
        return system, [Message(role="user", content=user_content)]

    # -- public, phase-specific builders --

    def build_discussion_context(
        self,
        state: GameState,
        player_id: str,
        stage: str = "initial",
        *,
        board_memo: str | None = None,
        required_lines: Sequence[str] = (),
    ) -> tuple[str, list[Message]]:
        if self._chat:
            return self._build_chat_discussion_context(
                state, player_id, stage, board_memo=board_memo, required_lines=required_lines
            )
        guides = self._role_specific_guides(state, player_id)
        personality = self._personalities[player_id]
        minimum, maximum = discussion_length_range(personality.verbosity)
        target_chars = f"{minimum}〜{maximum}"
        stage_instruction = (
            "reaction段階では、新論点を無理に作らず、短い同意・驚き・反論・回答だけでも構いません。"
            "その場合もreply_toとquoteで対象の発言を必ず指してください。"
            if stage == "reaction"
            else "未検討の論点を一つ提示する、具体的な相手へ根拠を問う、直前の意見へ反論する、"
            "または発言から処刑候補を絞る、のいずれかを行ってください。"
        )
        if stage == "rebuttal_or_reassessment":
            stage_instruction = (
                "対象の反論を最も強い形で捉え、妥当な点を一つ認めてください。"
                "疑いを維持するなら反論後にも残る独立根拠を示し、それがなければ候補順位を下げます。"
            )
        elif stage == "freemason_confirmation":
            stage_instruction = (
                "共有相方として名指しされています。真の相方なら確認共有COを最初に述べ、"
                "相方でなければ明確に否定してください。他の論点を先に話してはいけません。"
            )
        elif stage == "open_floor":
            stage_instruction = "今日はまだ発言していません。いま言いたいことを述べてください。"
        elif stage == "grey_view":
            stage_instruction = (
                "全員が一度ずつ発言しました。ここまでの発言から、白く見える人(今日の吊り位置では"
                "ないと置く人)や気になる人を、理由を添えて述べてください。"
            )
        elif stage == "summary_answer":
            stage_instruction = (
                "進行役のまとめで名指しで質問されています。まずその質問に直接答えてください。"
            )
        elif stage == "question_answer":
            stage_instruction = "名指しで質問されています。まずその質問に直接答えてください。"
        elif stage == "facilitator_followup":
            stage_instruction = (
                "名指しで質問した相手から回答がありました。それを受けて、進行役として"
                "一言述べてください。"
            )
        elif stage == "provisional_designation":
            stage_instruction = (
                "まとめで処刑先が示されなかったため、進行役として仮指定を出してください。"
                "今日の処刑候補を一人挙げ、理由を1〜2文で述べます。この後その人物が弁明し、"
                "あなたの本指定のあと投票に入ります。グレランにするなら「今日はグレラン」と"
                "述べてもかまいません。そのときはこの発言のあとすぐ投票に入ります。"
            )
        elif stage == "consensus_summary":
            stage_instruction = (
                "第一候補だけでなく第二候補、第一候補を処刑しない最強の理由、"
                "本人の反論後にも残った独立根拠、少数意見を整理してください。"
                "グレランで進めるなら処刑候補を挙げず「今日はグレラン」と述べてもかまいません。"
                "この後、処刑候補に挙げた人物と名指しで質問した相手が一言ずつ答え、"
                "あなたの本指定のあと投票に入ります。グレランなら本指定はなく、"
                "回答が済めば投票に入ります。"
            )
        elif stage == "final_designation":
            stage_instruction = (
                "まとめのあとの締めです。ここまでに出た返答を踏まえ、今日の処刑先を一人だけ"
                "1〜2文で短く指定してください。グレランにするなら「グレランで」と述べても"
                "かまいません。新しい質問・新しい論点は出さず、directed_questionsは空にします。"
                "この発言のあとすぐ投票に入ります。"
            )
        reply_note = (
            "当日のログは各行の先頭に[mN]の発言IDが付いています。"
            "誰かの発言を受けて話すなら、そのIDをreply_toに、該当箇所の原文をquoteに入れてください。"
        )
        if stage == "final_designation":
            # The round closes on this turn. The shared trailer below asks for a
            # length band and for one point nobody has raised yet, which is the
            # opposite of "name one seat, briefly, nothing new"; telling the
            # model both left it to pick. This turn hears only what it is for.
            stage_text = (
                f"【議論段階】{self._stage_label(stage)}。" + stage_instruction + reply_note
            )
        else:
            stage_text = (
                f"【議論段階】{self._stage_label(stage)}。発言長の目安は{target_chars}字です。"
                + stage_instruction
                + "直近の複数人がすでに述べた結論・質問を言い換えて繰り返してはいけません。"
                "同じ処刑候補を支持する場合も、未提示の投票履歴・死体・能力結果・発言差を"
                "一つ追加してください。名指しされた本人は質問への直接回答を最初に述べてください。"
                + reply_note
                + "consensus_summary段階では新説を広げず、"
                "対立点と処刑候補を根拠付きでまとめてください。"
            )
        return self._assemble(
            [self._layer_a_system(state, player_id), self._layer_b_role(state, player_id)],
            [
                self._layer_c_state(state, player_id, guides),
                self._layer_pending_questions(state, player_id),
                self._layer_existing_key_points(state),
                self._layer_d_summaries(),
                self._layer_previous_memo(state, player_id),
                self._layer_e_current_log(state, ChatChannel.PUBLIC),
                stage_text,
                DISCUSSION_OUTPUT_INSTRUCTION,
            ],
        )

    def _build_chat_discussion_context(
        self,
        state: GameState,
        player_id: str,
        stage: str,
        *,
        board_memo: str | None,
        required_lines: Sequence[str],
    ) -> tuple[str, list[Message]]:
        guides = self._role_specific_guides(state, player_id)
        ledger = PublicFactLedger(state)
        stage_instruction = self._chat_stage_instruction(state, stage)
        duties = ""
        if required_lines:
            # Decided in code: a held result goes out, and a result needs its CO.
            # Said once, plainly; how to say it is the model's.
            duties = "【この発言で必ず言うこと】\n- " + "\n- ".join(required_lines)
        user_layers = [
            self._layer_c_state(state, player_id, guides, board_memo=board_memo),
            self._layer_pending_questions(state, player_id),
            self._layer_since_last_turn(state, player_id),
            self._layer_d_summaries(),
            *filter(None, [self._layer_last_night_team_chat(state, player_id)]),
            self._layer_previous_memo(state, player_id),
            *filter(None, [self._layer_own_last_night(state, player_id)]),
            self._layer_e_current_log(state, ChatChannel.PUBLIC),
            *filter(None, [self._waiting_seats_layer(state, player_id)]),
            *filter(None, [self._no_facilitator_layer(state)]),
            *(
                self._guide(player_id, "discussion")
                if not duties and self.is_substantive(stage) else []
            ),
            f"【いまの場面】{self._stage_label(stage)}。{stage_instruction}"
            "当日のログは各行の先頭に[mN]の発言IDが付いている。誰かの発言を受けて話すなら"
            "そのIDをreply_toに入れる。",
        ]
        if duties:
            user_layers.append(duties)
        user_layers.append(render_roster(ledger, player_id))
        contract = CHAT_DISCUSSION_OUTPUT_INSTRUCTION
        if state.players[player_id].team is Team.WEREWOLF:
            contract += "\n" + CHAT_TEAM_READ_LINE
        elif (
            player_id in self._profiles and not duties and self.is_substantive(stage)
            and state.players[player_id].role == RoleName.FOX
        ):
            contract += "\n妖狐の方針は非公開。占い回避と終盤の吊られにくさを比較。"
        user_layers.append(contract)
        return self._assemble(
            [self._layer_a_system(state, player_id), self._layer_b_role(state, player_id)],
            user_layers,
        )

    def _waiting_seats_layer(self, state: GameState, player_id: str) -> str:
        """The AI seats whose turn has not come yet today, said as the schedule it is.

        Run 15's day 1: サクラ put ソウタ down as the day's hang at m12, before
        ソウタ's first line (m14) -- six of eight first-view hang targets named a
        seat that had not spoken yet. The discussion prompt only showed who had
        spoken, so "not in the log" read as silence. The vote prompt already
        carried this list; the discussion now carries it too. The human seat
        speaks when it chooses and is never listed.
        """
        waiting = [pid for pid in self._seats_without_a_turn(state) if pid != player_id]
        if not waiting:
            return ""
        return (
            f"【今日まだ手番が来ていない席】{self._labels(state, waiting)}"
            "（AI席の手番は進行が割り振る。まだ話していないのは手番が来ていないためで、"
            "黙っているのではない。人間の席は含めない）"
        )

    @staticmethod
    def _no_facilitator_layer(state: GameState) -> str:
        """From day 2, on a day no living seat holds a freemason claim: the day has no facilitator.

        Said as the schedule it is. Day 1's freemasons have not claimed yet
        when the morning opens, so day 1 says nothing.
        """
        if state.day < 2 or _has_living_freemason_claimant(state):
            return ""
        return _NO_FACILITATOR_DISCUSSION

    def _chat_stage_instruction(self, state: GameState, stage: str) -> str:
        """What this turn is for, and its length cap.

        Nothing here lists what to weigh: a checklist in the stage text ("the
        second candidate, the strongest reason not to hang") came back as
        speech in the first Claude game, and the table noticed. Comparisons go
        in the plan note; the message says the conclusion. A stage this method
        does not know gets the ordinary turn's text and cap.
        """
        cap = chat_stage_max_chars(stage)
        if stage == "immediate":
            return f"朝一。結果やCOがあるなら最初にそれを言い、必要なら一言添える。{cap}字以内。"
        if stage == "reaction":
            return f"直前の発言への短い反応(同意・驚き・ツッコミ・質問)。1文、{cap}字以内。"
        if stage == "rebuttal_or_reassessment":
            return (
                "自分が疑われている、または反論を受けた場面。納得したなら考えを変えたと言い、"
                f"納得しないなら反論を一つだけ返す。{cap}字以内。"
            )
        if stage == "freemason_confirmation":
            return (
                "共有の相方として名指しされた。本当の相方なら最初に確認COし、"
                f"違うなら明確に否定する。他の話は後。{cap}字以内。"
            )
        if stage == "consensus_summary":
            # Says plainly what follows it, so a plan to hear someone first is
            # one the day can carry out.
            return (
                f"投票前のまとめ。今日の吊り先と理由を一行で。{cap}字以内。"
                "候補の比べ合いはplan_noteに書き、発言では並べない。"
                "グレランにするなら誰も挙げずに「今日はグレラン」でよい。"
                "この後、吊り先に挙げた人と名指しで聞いた人が一言ずつ答え、"
                "あなたの本指定で投票に入る。グレランなら本指定はなく、答えが済めば投票に入る。"
            )
        if stage == "final_designation":
            # The round closes on this turn: a question here could not be answered.
            return (
                "まとめのあとの締め。ここまでに出た返答を踏まえ、今日の吊り先を一言で決める。"
                "グレランにするなら「グレランで」でよい。"
                f"質問はしない。この発言のあとすぐ投票に入る。1文、{cap}字以内。"
            )
        if stage == "human_followup":
            return f"人間のプレイヤーの発言に応答する。{cap}字以内。"
        if stage == "summary_answer":
            return f"進行役のまとめで名指しで聞かれた。まずその問いに答える。{cap}字以内。"
        if stage == "question_answer":
            return f"名指しで聞かれた。まずその問いに答える。{cap}字以内。"
        if stage == "facilitator_followup":
            return (
                "名指しで聞いた問いに答えが返ってきた。それを受けて進行役として一言。"
                f"{cap}字以内。"
            )
        if stage == "provisional_designation":
            return (
                "まとめで吊り先が出なかったので、進行役として仮指定を出す。今日の吊り先を"
                f"一人挙げ、理由を一言。{cap}字以内。この後その人が一言弁明し、"
                "あなたの本指定のあと投票に入る。グレランにするなら「今日はグレラン」でよく、"
                "そのときはこの発言のあとすぐ投票に入る。"
            )
        if stage == "open_floor":
            # The seat has had no turn today. The turn is its opportunity;
            # nothing here suggests what to use it for.
            return f"今日はまだ話していない。いま言いたいことを言う。{cap}字以内。"
        if stage == "grey_view":
            # Day 1, after every seat has given its first view: the turn the
            # table reads the grey in (owner's decisions of 2026-11-18, 3-5).
            # White placements are named beside doubts, so trust has a place
            # to be said; which seats and why are the seat's own.
            return (
                "全員が一度ずつ話したあとの、灰の見え方。ここまでの発言から、"
                "白く見える人(今日の吊り位置ではないと置く人)や気になる人を、"
                f"理由を添えて一言。{cap}字以内。"
            )
        if stage == "initial_view" and state.day == 1:
            # Day 1's menu used to read 「内訳の見立て、吊り方針、誰かへの質問」
            # over a board whose only entries were night-0 results: the only
            # question to ask was a seer's reason, raised in all four games of
            # runs 14-15 and answered "random" every time. The seat's own way
            # of reading the grey is on the menu now; nothing is taken off it.
            return (
                "初日の最初の発言。役職COがあるならそれ。なければ、いま一番言いたいことを一つ"
                "(内訳の見立て、今日の方針、灰をどう見ていくか、誰かへの質問など)。"
                f"{cap}字以内。"
            )
        return (
            "今日の最初の発言。盤面を見て一番言いたいこと(役職COがあるならそれ、内訳の見立て、"
            f"吊り方針、誰かへの質問のどれか)を一つ。{cap}字以内。"
        )

    def build_morning_intent_context(
        self, state: GameState, player_id: str
    ) -> tuple[str, list[Message]]:
        return self._assemble(
            [self._layer_a_system(state, player_id), self._layer_b_role(state, player_id)],
            [
                self._layer_c_state(state, player_id, self._role_specific_guides(state, player_id)),
                self._layer_d_summaries(),
                self._layer_previous_memo(state, player_id),
                MORNING_INTENT_OUTPUT_INSTRUCTION,
            ],
        )

    def build_vote_context(
        self,
        state: GameState,
        player_id: str,
        candidate_ids: list[str],
        *,
        board_memo: str | None = None,
        stated_target: str | None = None,
    ) -> tuple[str, list[Message]]:
        if self._chat:
            return self._build_chat_vote_context(
                state, player_id, candidate_ids, board_memo=board_memo, stated_target=stated_target
            )
        candidates = player_labels(state, candidate_ids)
        # Without saying why the field shrank, a runoff looks to the model like
        # an arbitrarily truncated ballot.
        header = (
            f"【決選投票({state.vote_round}回目)】前回の投票が同数だったため、"
            "候補は同数だったプレイヤーに限られます。次の中から選んでください: "
            if state.runoff_candidates
            else "【投票候補】"
        )
        return self._assemble(
            [self._layer_a_system(state, player_id), self._layer_b_role(state, player_id)],
            [
                # The vote is where a faction's objective actually costs it something,
                # so it needs the same doctrine the discussion and night phases get.
                # Without it a fake seer argues its bluff all day and then votes like
                # a plain villager.
                self._layer_c_state(state, player_id, self._role_specific_guides(state, player_id)),
                self._layer_d_summaries(),
                self._layer_previous_memo(state, player_id),
                self._layer_e_current_log(state, ChatChannel.PUBLIC),
                f"{header}{candidates}",
                VOTE_OUTPUT_INSTRUCTION,
            ],
        )

    def _build_chat_vote_context(
        self,
        state: GameState,
        player_id: str,
        candidate_ids: list[str],
        *,
        board_memo: str | None,
        stated_target: str | None,
    ) -> tuple[str, list[Message]]:
        ledger = PublicFactLedger(state)
        header = (
            f"【決選投票({state.vote_round}回目)】{self._runoff_reason(state)}、"
            "候補は同数だったプレイヤーに限られる。次の中から選ぶ: "
            if state.runoff_candidates
            else "【投票候補】"
        )
        stated = self._memo_target_line(state, player_id, stated_target)
        # Facts only, each checkable against the board: who will see the
        # ballot, who has not had a turn today, what the day was steered by,
        # and what the table knows of each candidate. How to weigh them is
        # the seat's (review 2-B6, 2-A2, 3-B1, 4-B6).
        candidates = "、".join(
            f"{self._label(state, pid)}（{public_status(state, pid)}）" for pid in candidate_ids
        )
        layers = [
            self._layer_c_state(
                state,
                player_id,
                self._role_specific_guides(state, player_id),
                board_memo=board_memo,
            ),
            self._layer_d_summaries(),
            *filter(None, [self._layer_last_night_team_chat(state, player_id)]),
            self._layer_previous_memo(state, player_id),
            *filter(None, [self._layer_own_last_night(state, player_id)]),
            self._layer_e_current_log(state, ChatChannel.PUBLIC),
        ]
        direction = self._direction_layer(state)
        if direction:
            layers.append(direction)
        waiting = "、".join(
            "自分" if pid == player_id else self._label(state, pid)
            for pid in self._seats_without_a_turn(state)
        )
        layers += [
            stated,
            *self._guide(player_id, "vote"),
            "【投票について】\n- 投票先は全員に公開され、記録に残る\n"
            "- AI席の手番は進行が割り振る。今日まだ手番が回っていない席: "
            f"{waiting or 'なし'}（人間の席は含めない）",
            f"{header}{candidates or 'なし'}",
            render_roster(ledger, player_id),
            CHAT_VOTE_OUTPUT_INSTRUCTION,
        ]
        return self._assemble(
            [self._layer_a_system(state, player_id), self._layer_b_role(state, player_id)],
            layers,
        )

    def _direction_layer(self, state: GameState) -> str:
        """Today's summary and designation, quoted as said.

        A day with no living freemason claimant has no facilitator and no
        such lines; the ballot is told so in plain words instead of being
        handed some other seat's line under the facilitator's heading.
        Empty when a facilitator gave no closing line.
        """
        posted = {message.message_id: message for message in state.chat_log}
        lines = [
            f"- {label}（{self._label(state, message.author_id)} {message_id}）:"
            f"「{' '.join(message.content.split()).translate(_NESTED_QUOTES)}」"
            for label, message_id in self.direction_lines(state.day)
            if (message := posted.get(message_id)) is not None
        ]
        if lines:
            return "【進行役の方針】\n" + "\n".join(lines)
        if not _has_living_freemason_claimant(state):
            return _NO_FACILITATOR_VOTE
        return ""

    def _seats_without_a_turn(self, state: GameState) -> list[str]:
        """Living AI seats that have not posted in public today, in seat order.

        Human seats speak when they choose, so "no turn yet" says nothing
        about them; observers never speak and are named in their own layer.
        """
        spoke = {
            message.author_id
            for message in state.chat_log
            if message.channel is ChatChannel.PUBLIC and message.day == state.day
        }
        return [
            pid
            for pid in state.alive_ids()
            if pid not in spoke
            and not state.players[pid].is_human
            and pid not in self._observer_player_ids
        ]

    @staticmethod
    def _runoff_reason(state: GameState) -> str:
        """Why the ballot is narrowed: who tied in the previous round, and on how many."""
        previous = state.vote_round - 1
        counts: dict[str, int] = {}
        for vote in state.vote_records:
            if vote.day == state.day and vote.round == previous:
                counts[vote.target_id] = counts.get(vote.target_id, 0) + 1
        tied = [pid for pid in state.runoff_candidates if pid in counts]
        if len(tied) < 2 or len({counts[pid] for pid in tied}) != 1:
            return "前回の投票が同数だったため"
        names = "と".join(state.players[pid].name for pid in tied)
        return f"前回の投票で{names}が各{counts[tied[0]]}票の同数だったため"

    def _memo_target_line(
        self, state: GameState, player_id: str, target_id: str | None
    ) -> str:
        """The day's execution target as the seat's own plan note holds it,
        beside what the seat itself said about that name at the table today.

        Labelled as the note, not as "what you pushed in daytime": in v3 this
        is the private note's value, and calling it what the seat had said made
        the model write "昼に言った通り" about a name it never said at the table.

        Code states only what it can know. Whether a line pushed the name is
        intent, and word lists read it wrong both ways (they missed
        「灰はレン優先のまま押す」 and took a polite refusal for a push), so it
        is not judged here. What is checked is whether the seat's own public
        lines today contain the name; when they do, the seat's own sentences
        that name it are quoted (see `_own_sentences_naming`) and the model
        reads its words for itself. When the quote is not every such sentence
        whole, the line says it is an excerpt: the vote instruction scopes
        『昼に言った』 to the day's log, and the quote must not read as all of it.

        A sentence that names the target only as the seat's own result about
        it, or as the seat asked, is no stance on it, by the same reading the
        ballot audit applies (`reasoning_analyzer.stance_excuse`): run 14
        quoted 「0日目夜はソウタさんを占って、結果は白でした」 as the stance the
        seer should explain leaving. Such sentences are not quoted, and when
        they are all the seat said, the line says so.
        """
        if target_id is None or target_id not in state.players:
            return "【今日のメモの吊り先】なし"
        result_lines = {
            event.source_message_id
            for event in state.speech_events
            if event.event_type in _RESULT_EVENTS
            and event.is_binding
            and event.day == state.day
            and event.actor_id == player_id
            and event.target_id == target_id
        }
        lines = [
            (message.content, message.message_id in result_lines)
            for message in state.chat_log
            if message.channel == ChatChannel.PUBLIC
            and message.day == state.day
            and message.author_id == player_id
        ]
        label = self._label(state, target_id)
        quotes, whole, excused = _own_sentences_naming(state, lines, target_id)
        if not quotes and excused:
            return (
                f"【今日のメモの吊り先】{label}"
                "(今日の卓でこの名前を出したのは、自分の結果の発表か本人への質問だけ)"
            )
        if not quotes:
            return f"【今日のメモの吊り先】{label}(今日の卓ではまだこの名前を出していない)"
        said = "".join(f"「{quote}」" for quote in quotes)
        source = "今日の卓でこの名前に触れた自分の発言" + ("" if whole else "から抜粋")
        return f"【今日のメモの吊り先】{label}({source}:{said})"

    def build_night_action_context(
        self,
        state: GameState,
        player_id: str,
        action_type: str,
        candidate_ids: list[str],
        *,
        board_memo: str | None = None,
    ) -> tuple[str, list[Message]]:
        guides = self._role_specific_guides(state, player_id)
        candidates = self._labels(state, candidate_ids)
        extra = ""
        if action_type == "attack":
            wolf_log = self._layer_private_history(state, ChatChannel.WOLF)
            extra = f"\n\n{wolf_log}"
        action_label = {"divine": "占い", "guard": "護衛", "attack": "襲撃"}.get(
            action_type, action_type
        )
        user_layers = [
            self._layer_c_state(state, player_id, guides, board_memo=board_memo),
            self._layer_d_summaries(),
        ]
        if self._chat:
            user_layers.append(self._layer_todays_public_discussion(state))
            if action_type == "divine":
                user_layers.append(self._grey_table_layer(state, player_id))
        user_layers += [
            self._layer_previous_memo(state, player_id),
            *filter(None, [self._layer_own_day(state, player_id)]),
            *(self._guide(player_id, action_type) if state.day else []),
            f"【夜行動: {action_label}({action_type})】候補: {candidates}{extra}",
        ]
        if self._chat:
            user_layers.append(render_roster(PublicFactLedger(state), player_id))
        user_layers.append(NIGHT_ACTION_OUTPUT_INSTRUCTION)
        return self._assemble(
            [self._layer_a_system(state, player_id), self._layer_b_role(state, player_id)],
            user_layers,
        )

    def _grey_table_layer(self, state: GameState, player_id: str) -> str:
        """The day just discussed, as the table placed each unclaimed seat: for the seer.

        The genuine seer's night-1 reason in all four games of runs 14-15 was
        suspicion or "stood out", never the seat the table would not hang --
        the seer's night prompt had the day's log but no picture of who was
        trusted and who was a hang candidate (owner's decision 7: the seer
        divides the grey with the hang). Per living unclaimed seat: its lines
        today, who named it at the table while placing it white or doubting
        it, and the first ballot's votes on it.

        Read by rule, as `_named_closing_target` reads a designation: a line
        counts for a seat it names (whole, in a sentence that does not only
        ask that seat something) when the note the same turn wrote holds the
        seat as trusted (白置き) or as a suspect or the hang target (疑い).
        A seat named both ways in one line counts as white. Lines whose turn
        wrote no note (code-written, the brief contract) count for nothing.
        """
        ledger = PublicFactLedger(state)
        claimed = {claim.player_id for claim in ledger.co_declarations()}
        seats = [
            pid
            for pid in state.alive_ids()
            if pid not in claimed and pid != player_id and pid not in self._observer_player_ids
        ]
        if not seats:
            return ""
        names = {pid: player.name for pid, player in state.players.items()}
        posted = {
            message.message_id: message
            for message in state.chat_log
            if message.channel is ChatChannel.PUBLIC and message.day == state.day
        }
        white: dict[str, list[str]] = {pid: [] for pid in seats}
        doubt: dict[str, list[str]] = {pid: [] for pid in seats}
        for stance in self._line_stances.get(state.day, []):
            message = posted.get(stance.message_id)
            if message is None:
                continue
            for sentence in split_sentences(message.content):
                for seat in named_seat_ids(sentence, names):
                    if seat not in white or seat == stance.author_id:
                        continue
                    if stance_excuse(sentence, seat, names):
                        continue
                    if seat in stance.trusted:
                        bucket = white[seat]
                    elif seat in stance.doubted:
                        bucket = doubt[seat]
                    else:
                        continue
                    if stance.author_id not in bucket:
                        bucket.append(stance.author_id)
        lines_today = Counter(message.author_id for message in posted.values())
        votes = Counter(
            vote.target_id
            for vote in state.vote_records
            if vote.day == state.day and vote.round == 1
        )
        rows = []
        for pid in seats:
            parts = [
                f"発言{lines_today[pid]}回",
                f"白置き: {self._labels(state, white[pid])}",
                f"疑い: {self._labels(state, doubt[pid])}",
                f"票{votes[pid]}",
            ]
            seat = f"{self._label(state, pid)}（{public_status(state, pid)}）"
            rows.append(f"- {seat}: " + " / ".join(parts))
        return (
            f"【{state.day}日目の卓での置かれ方】CO無しの生存者ごとに、その日の発言数、"
            "卓で名前を出して白く置いた人・疑った人、その日の投票で入った票\n" + "\n".join(rows)
        )

    def build_wolf_chat_context(
        self, state: GameState, player_id: str, *, board_memo: str | None = None
    ) -> tuple[str, list[Message]]:
        return self._build_private_chat_context(
            state,
            player_id,
            ChatChannel.WOLF,
            "【指示】内輪チャットで襲撃先や騙り戦略、潜伏戦略を100文字以内で相談してください。",
            board_memo=board_memo,
        )

    def build_freemason_chat_context(
        self, state: GameState, player_id: str, *, board_memo: str | None = None
    ) -> tuple[str, list[Message]]:
        return self._build_private_chat_context(
            state,
            player_id,
            ChatChannel.FREEMASON,
            "【指示】共有者チャットで方針を100文字以内で相談してください。",
            board_memo=board_memo,
        )

    @staticmethod
    def _freemason_lead_note(state: GameState, player_id: str) -> str:
        """Who leads tomorrow, as the scheduler will pick it -- not a question for the chat.

        The summary and the designations fall to the first living AI seat
        that claimed freemason (`AICoordinator._facilitator`). The chat used
        to be asked 「どちらがまとめ役か」, and what it agreed was ignored: the
        pair could settle on one and hear the other lead. A human partner
        never leads, so with one the AI seat does.
        """
        lead = next(
            (
                claim.player_id
                for claim in state.co_declarations
                if claim.claimed_role == RoleName.FREEMASON
                and claim.player_id in state.players
                and state.players[claim.player_id].alive
                and not state.players[claim.player_id].is_human
            ),
            None,
        )
        if lead is None:
            partners = [
                partner
                for partner in state.players_by_role(RoleName.FREEMASON)
                if partner.player_id != player_id and partner.alive
            ]
            if partners and all(partner.is_human for partner in partners):
                lead = player_id
        if lead == player_id:
            return "まとめ役（進行役）はあなたが務める（決まっていることなので相談しない）。"
        if lead is not None:
            return (
                f"まとめ役（進行役）は{state.players[lead].name}"
                "（先に共有COした方。決まっていることなので相談しない）。"
            )
        return "まとめ役（進行役）は先に共有COした方が務める（決まっていることなので相談しない）。"

    def _build_private_chat_context(
        self,
        state: GameState,
        player_id: str,
        channel: ChatChannel,
        instruction: str,
        *,
        board_memo: str | None,
    ) -> tuple[str, list[Message]]:
        user_layers = [
            self._layer_c_state(
                state,
                player_id,
                self._role_specific_guides(state, player_id),
                board_memo=board_memo,
            ),
        ]
        if self._chat:
            # v3 teammates plan from what the table said, as people do; v2's
            # private chat prompt is left as it was measured.
            user_layers += [
                self._layer_d_summaries(),
                self._layer_todays_public_discussion(state),
            ]
        user_layers += [
            self._layer_previous_memo(state, player_id),
            *filter(None, [self._layer_own_day(state, player_id)]),
            self._layer_private_history(state, channel),
            *self._guide(player_id, "wolf" if channel == ChatChannel.WOLF else "shared"),
        ]
        if self._chat:
            if channel is ChatChannel.FREEMASON:
                # The freemasons have no night action; their chat is where the
                # next day is set up, and the two of them are its only readers
                # (owner decision on review 2-N1, 1-B5).
                user_layers.append(
                    "【指示】共有チャットの1通。相方と明日の進行を決める: "
                    "方針（グレランか指定か）、候補、占いCO者の扱い。"
                    f"{self._freemason_lead_note(state, player_id)}"
                    "狩人はこのチャットを読めない（読めるのは共有の2人だけ）。"
                )
            else:
                user_layers.append(
                    "【指示】内輪チャットの1通。仲間と、今夜の行動と明日の方針を"
                    "人間のチャットのように短く相談する。"
                )
            user_layers.append(CHAT_PRIVATE_CHAT_INSTRUCTION)
        else:
            user_layers.append(instruction)
            user_layers.append(WOLF_CHAT_OUTPUT_INSTRUCTION)
        return self._assemble(
            [self._layer_a_system(state, player_id), self._layer_b_role(state, player_id)],
            user_layers,
        )

    def build_summary_context(self, state: GameState, player_id: str) -> tuple[str, list[Message]]:
        return self._assemble(
            [self._layer_a_system(state, player_id)],
            [
                self._layer_e_current_log(state, ChatChannel.PUBLIC),
                "【指示】本日の議論・投票の要点を500文字以内で要約してください。",
                SUMMARY_OUTPUT_INSTRUCTION,
            ],
        )

    def _role_specific_guides(self, state: GameState, player_id: str) -> list[str]:
        player = state.players[player_id]
        fake_role = self._wolf_deception.fake_role_by_player.get(player_id)
        if player.role == RoleName.MADMAN:
            fake_role = self._madman_fake_role
        if player.role == RoleName.FOX:
            fake_role = self._fox_cover
        own_claims = {
            declaration.claimed_role
            for declaration in state.co_declarations
            if declaration.player_id == player_id
        }
        perspective_in_public_log = any(
            message.day == state.day
            and any(marker in message.content for marker in ("視点", "真と仮定", "内訳"))
            for message in state.chat_log
            if message.channel == ChatChannel.PUBLIC
        )
        perspective_needed = bool(
            own_claims.intersection({RoleName.SEER, RoleName.MEDIUM})
            or player.role in (RoleName.MEDIUM, RoleName.FREEMASON)
            or (not perspective_in_public_log)
        )
        context = KnowledgeContext(
            state=state,
            player_id=player_id,
            fake_role=fake_role,
            perspective_needed=perspective_needed,
            engine=self._engine,
            skill=self._skills.get(player_id, ""),
        )
        return [doctrine.body for doctrine in self._knowledge.select(context)]

    @staticmethod
    def _stage_label(stage: str) -> str:
        return {
            "immediate": "朝一CO・結果発表",
            "initial_view": "初回意見",
            "reaction": "短い反応",
            "rebuttal_or_reassessment": "反論・再評価",
            "freemason_confirmation": "共有相方の確認",
            "consensus_summary": "議論の整理",
            "final_designation": "本指定",
            "human_followup": "人間発言への応答",
            "open_floor": "ひとこと",
            "grey_view": "灰の見え方",
            "summary_answer": "まとめへの回答",
            "question_answer": "質問への回答",
            "provisional_designation": "仮指定",
            "facilitator_followup": "進行役の受け",
        }.get(stage, "議論")


# -- the seat's own words about its memo target --
#
# Read for the vote prompt's 【今日のメモの吊り先】 line. Facts only: whether the
# seat's public lines today contain the name, and the sentences that do. What
# a sentence meant is left to the model reading it.

# Two sentences, at most 60 characters each: enough for the seat to see what it
# said, and the vote prompt grows by a bounded amount however long the day was.
_QUOTE_LIMIT = 60
# Characters kept before the name when a sentence is cut. A Japanese sentence
# mostly says what it says about a name after it (「Xに投票」「Xは吊らない」), so
# the rest of the room goes after. Seat names are short (32 at most, from the
# API), so the name always fits whole.
_QUOTE_LEAD = 20
_ELLIPSIS = "…"
_SENTENCE_ENDS = frozenset("。！？!?")
# The events a seat's own result line is known by (as the ballot audit's
# `PublishedResult`s are): a verdict stated, or a stated one corrected.
_RESULT_EVENTS = (SpeechEventType.ABILITY_RESULT, SpeechEventType.RESULT_CORRECTION)
_QUOTE_OPENS = frozenset("「『")
_QUOTE_CLOSES = frozenset("」』")
# The seat's sentence goes inside 「」; quotes inside it take the inner form.
_NESTED_QUOTES = str.maketrans("「」", "『』")
# Katakana letters (ァ..ヺ, ヽヾヿ) and the long vowel mark. A katakana name
# inside a longer katakana word is not that name: レン in チャレンジ, サク in
# サクッと. A long vowel mark that follows a non-katakana character belongs to
# that word, not to a name (「ねーソウタ」), and one after the name draws out a
# call (「ソウター、」) unless more katakana follows it.
_KATAKANA = "\u30a1-\u30fa\u30fd-\u30ff"
_LONG_VOWEL = "\u30fc"
_KATAKANA_OR_LONG_RE = re.compile(f"[{_KATAKANA}{_LONG_VOWEL}]")
# What is left of a sentence that only calls someone: an honorific and
# punctuation (「Player1さん」「ホノカ、」).
_CALL_RESIDUE = re.compile(r"さん|くん|ちゃん|様|[、,。！？!?\s…ー〜]")


def _own_sentences_naming(
    state: GameState, lines: Sequence[tuple[str, bool]], target_id: str
) -> tuple[list[str], bool, bool]:
    """The seat's sentences that name `target_id` as its stance, most recent
    first; whether those are all the sentences naming it, each whole; and
    whether any sentence naming it was set aside.

    `lines` are the seat's lines, each with whether its own result about
    `target_id` was registered from it. A sentence that names the target
    only as that result or as the seat asked (`stance_excuse`) is set aside.

    At most two, picked by position, never by what they say. The first is the
    day's last sentence naming the target. The second is the last one in the
    nearest earlier line that names it in a different sentence; when no earlier
    line does, it is the one before the first in that same line, so a sentence
    the seat closed its line with does not hide the rest of that line. Each is
    cut to `_QUOTE_LIMIT` characters around the name.
    """
    names = {pid: player.name for pid, player in state.players.items()}
    naming: list[list[tuple[str, int]]] = []
    excused = False
    for line, result_line in lines:
        found: list[tuple[str, int]] = []
        for sentence in _sentences(line):
            start = _first_mention(state, sentence, target_id)
            if start is None:
                continue
            if stance_excuse(sentence, target_id, names, result_line=result_line):
                excused = True
                continue
            found.append((sentence, start))
        if found:
            naming.append(found)
    if not naming:
        return [], True, excused
    *earlier, latest = naming
    chosen = [latest[-1]]
    for group in [*(line[::-1] for line in reversed(earlier)), latest[:-1][::-1]]:
        other = next((item for item in group if item[0] != chosen[0][0]), None)
        if other is not None:
            chosen.append(other)
            break
    quotes = [_excerpt(sentence, start) for sentence, start in chosen]
    distinct = {sentence for line in naming for sentence, _start in line}
    whole = (
        not excused
        and len(distinct) == len(chosen)
        and all(
            quote == sentence for quote, (sentence, _start) in zip(quotes, chosen, strict=True)
        )
    )
    return [quote.translate(_NESTED_QUOTES) for quote in quotes], whole, excused


def _first_mention(state: GameState, sentence: str, target_id: str) -> int | None:
    spans = _mention_spans(state, sentence)
    return next((start for start, _end, player_id in spans if player_id == target_id), None)


def _sentences(text: str) -> list[str]:
    """`text` split after 。！？ and at line breaks, never inside 「」『』.

    A run of ends stays with its sentence (「本当に狼！？」), and a closing 。 is
    dropped, as a quote drops it. Someone else's words quoted in the line keep
    their own 。 without ending the seat's sentence.
    """
    sentences: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        ended = bool(current) and current[-1] in _SENTENCE_ENDS and depth == 0
        if char == "\n" or (ended and char not in _SENTENCE_ENDS):
            sentences.append("".join(current))
            current = []
            if char == "\n":
                depth = 0
                continue
        if char in _QUOTE_OPENS:
            depth += 1
        elif char in _QUOTE_CLOSES and depth:
            depth -= 1
        current.append(char)
    sentences.append("".join(current))
    cleaned = (sentence.strip().removesuffix("。").strip() for sentence in sentences)
    return [sentence for sentence in cleaned if sentence]


def _excerpt(sentence: str, start: int) -> str:
    """`sentence` cut to `_QUOTE_LIMIT` characters around the name at `start`,
    with an ellipsis where it is cut (the ellipses count toward the limit)."""
    if len(sentence) <= _QUOTE_LIMIT:
        return sentence
    begin = max(0, start - _QUOTE_LEAD)
    if begin == 0:
        return sentence[: _QUOTE_LIMIT - 1] + _ELLIPSIS
    if begin + _QUOTE_LIMIT - 2 >= len(sentence):
        return _ELLIPSIS + sentence[len(sentence) - _QUOTE_LIMIT + 1 :]
    return _ELLIPSIS + sentence[begin : begin + _QUOTE_LIMIT - 2] + _ELLIPSIS


def _mention_spans(state: GameState, text: str) -> list[tuple[int, int, str]]:
    """Every seat the text names, as (start, end, player_id), in order.

    Whole and id-safe: a label is not read inside a longer word of its own
    script (see `_label_pattern`), so Player1 is not read inside Player11,
    Ken not inside Kenji, レン not inside チャレンジ, while 「ソウタ1択」 and
    「ソウタさん」 still name ソウタ. A label inside a longer seat's label at the
    same place is that longer seat: サク inside サクラ.
    """
    found: list[tuple[int, int, str]] = []
    for player_id, player in state.players.items():
        for label in {player_id, player.name} - {""}:
            pattern = _label_pattern(label)
            found.extend((m.start(), m.end(), player_id) for m in pattern.finditer(text))
    found.sort(key=lambda span: (span[0], span[0] - span[1]))
    kept: list[tuple[int, int, str]] = []
    for span in found:
        if not any(start <= span[0] and span[1] <= end for start, end, _ in kept):
            kept.append(span)
    return kept


def _label_pattern(label: str) -> re.Pattern[str]:
    """`label` as a whole word, guarded by the script at each of its ends.

    No ASCII letter or digit before any label. After it: no digit after a
    label that ends in one (Player1, p1), no letter after one that ends in an
    ASCII letter (Ken). A katakana end takes no katakana letter beside it,
    nor a long vowel mark that joins it to one (see `_KATAKANA`). Anything
    else may follow, so an honorific, a particle, kanji or a digit after a
    name (「ソウタ1択」) does.
    """
    lead = r"(?<![0-9A-Za-z])"
    if _KATAKANA_OR_LONG_RE.fullmatch(label[0]):
        lead += rf"(?<![{_KATAKANA}])(?<![{_KATAKANA}]{_LONG_VOWEL})"
    last = label[-1]
    if last.isdigit():
        trail = r"(?![0-9])"
    elif last.isascii() and last.isalpha():
        trail = r"(?![A-Za-z])"
    elif _KATAKANA_OR_LONG_RE.fullmatch(last):
        trail = rf"(?!{_LONG_VOWEL}*[{_KATAKANA}])"
    else:
        trail = ""
    return re.compile(f"{lead}{re.escape(label)}{trail}")


# -- a seat's public status, as notes and ballots name it --


def public_status(state: GameState, player_id: str) -> str:
    """What the table knows about a seat now, in a few words.

    A dead seat by how and when it died; a living one by its standing CO and
    the seer verdicts published on it, or グレー (無CO・未判定) when it has
    neither. A freemason pair is 相互確認済み only once the named partner has
    confirmed. Public facts only, so it reads the same for every seat.
    """
    ledger = PublicFactLedger(state)
    player = ledger.player(player_id)
    if player is None:
        return ""
    if not player.alive:
        if player.death_cause is PublicDeathCause.FIRST_VICTIM:
            return "初日犠牲者"
        if player.death_day is None:
            return "死亡"
        if player.death_cause is PublicDeathCause.EXECUTED:
            return f"{player.death_day}日目処刑"
        return f"{player.death_day}日目夜死亡"
    parts: list[str] = []
    claimed = ledger.claimed_role_of(player_id)
    if claimed is RoleName.FREEMASON:
        confirmed = any(
            claim.confirmed and player_id in (claim.claimant_id, claim.partner_id)
            for claim in state.freemason_partner_claims
        )
        parts.append("共有・相互確認済み" if confirmed else "共有CO")
    elif claimed is not None:
        parts.append(f"{role_label(claimed)}CO")
    verdicts = dict.fromkeys(
        f"{ledger.name_of(result.claimant_id)}の{'黒' if result.is_werewolf else '白'}"
        for result in ledger.public_results()
        if result.target_id == player_id and result.result_type == SEER_RESULT
    )
    parts.extend(verdicts)
    return "・".join(parts) or "グレー"


def _cut(text: str, limit: int = _OWN_LINE_CHARS) -> str:
    """One line of the seat's own words: whitespace folded, cut at `limit`."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


# -- day 1: what the table had heard when each seat first spoke --


def _day_one_first_line_marks(
    state: GameState, todays: Sequence[ChatMessage]
) -> dict[str, int]:
    """Each seat's first line of the day said without a CO, and how many lines
    from seats without a CO came before it, by message id.

    A seat counts as claimed from the line that made its CO on (that line
    included), so the morning's claims are not counted as grey lines. The
    human's lines count like any seat's. Facts of order only: what a seat
    could have read when it spoke is left to the reader.
    """
    claims = [
        event
        for event in state.speech_events
        if event.event_type is SpeechEventType.ROLE_CLAIM and event.is_binding
    ]
    claim_lines = {event.source_message_id for event in claims}
    claimed = {event.actor_id for event in claims if event.day < state.day}
    spoken: set[str] = set()
    heard = 0
    marks: dict[str, int] = {}
    for message in todays:
        author = message.author_id
        if message.message_id in claim_lines:
            claimed.add(author)
        first = author not in spoken
        spoken.add(author)
        if author in claimed:
            continue
        if first:
            marks[message.message_id] = heard
        heard += 1
    return marks
