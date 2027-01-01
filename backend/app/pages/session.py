"""A single browser tab drives the regular engine with no network or event loop.

Only a view poll advances the clock. A background tab returning after a long
pause therefore receives at most one new speech, never a whole skipped day.
"""

from __future__ import annotations

import json
import math
import re
from secrets import randbelow, token_hex
from time import monotonic
from typing import Any

from app.ai.board_signals import speakers
from app.ai.social import Aside, SocialTable, public_today
from app.ai.social_text import offline_line
from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.roles import ROLE_DEFINITIONS, RoleAssigner, RoleName
from app.engine.speech_events import current_role_claim
from app.engine.state import ChatMessage
from app.pages.bots import Bots
from app.pages.exchange import Exchange
from app.pages.history_bots import HistoryBots
from app.pages.pack import consult_pack, suggest_attacks

HUMAN = "p0"
AI_NAMES = (
    "アカリ",
    "ハルト",
    "ユイ",
    "ソウタ",
    "ミオ",
    "レン",
    "サクラ",
    "カイト",
    "ノゾミ",
    "リク",
    "ツムギ",
    "ダイキ",
    "ホノカ",
    "シオン",
    "アオイ",
    "ケント",
)
TURN_SECONDS = 3
REPLY_SECONDS = 30
SPECTATOR_SECONDS = 3

_CLAIMS = {
    "占い": RoleName.SEER,
    "占い師": RoleName.SEER,
    "霊媒": RoleName.MEDIUM,
    "霊媒師": RoleName.MEDIUM,
    "狩人": RoleName.HUNTER,
    "共有": RoleName.FREEMASON,
    "共有者": RoleName.FREEMASON,
}


def _clear_results(game: GameController, source: str, target: str | None = None) -> None:
    """Keep the speech history but remove withdrawn evidence from the live board."""
    for result in game.state.public_result_claims:
        if result.claimant_id == HUMAN and (target is None or result.target_id == target):
            game.retract_public_result(HUMAN, result.result_type, result.target_id, source)


def _reported_night(label: str | None, role: RoleName, today: int) -> int | None:
    """Only date an explicit report. A player can be bluffing about their role."""
    if label == "初夜":
        night = 0
    elif label == "昨夜":
        night = today - 1
    elif label and label.endswith("夜"):
        night = int(label.partition("日")[0])
    else:
        return None
    first = 0 if role == RoleName.SEER else 1
    return night if first <= night < today else None


def _record_claims(game: GameController, text: str, source: str) -> str | None:
    """Accept explicit declarations, not discussion about another player's CO."""
    text = text.replace("ＣＯ", "CO").replace("ｃｏ", "CO")
    active = current_role_claim(game.state.speech_events, HUMAN)
    if re.fullmatch(
        r"(?:占い師?|霊媒師?|共有者?|狩人)?CO(?:を|は)?"
        r"(?:撤回(?:します|する)?|取り消(?:し|す|します))[。！!]*",
        text,
        re.I,
    ):
        _clear_results(game, source)
        game.retract_co(HUMAN, source)
        return "COと判定を撤回"
    claim = re.match(
        r"^(?:私|僕|俺)?(?:は)?(占い師?|霊媒師?|共有者?|狩人)\s*"
        r"(?:CO(?:します|です)?|です)(?:$|[\s、。！!,：:]+)",
        text,
        re.I,
    )
    notes = []
    if claim:
        role = _CLAIMS[claim[1]]
        if active and active.role != role:
            _clear_results(game, source)
        game.co(HUMAN, role, source)
        notes.append(ROLE_DEFINITIONS[role].label_ja + "CO")
        text = text[claim.end() :]
        active = current_role_claim(game.state.speech_events, HUMAN)
    if active is None:
        return None
    for pid, player in game.state.players.items():
        if pid == HUMAN:
            continue
        name = re.escape(player.name) + r"(?:さん)?"
        if active.role == RoleName.FREEMASON:
            if re.match(rf"^相方(?:は|[:：])?\s*{name}(?:です)?(?:$|[\s、。！!])", text):
                game.claim_freemason_partner(HUMAN, pid, source)
                notes.append("相方 " + player.name)
        elif active.role in (RoleName.SEER, RoleName.MEDIUM):
            if re.fullmatch(
                rf"(?:先ほどの|さっきの)?{name}(?:への|の|は)(?:占い|霊媒)?(?:判定|結果|白|黒)"
                r"(?:を|は)?(?:撤回(?:します|する)?|取り消(?:し|す|します))[。！!]*",
                text,
            ):
                _clear_results(game, source, pid)
                notes.append(player.name + "の判定を撤回")
                continue
            verb = "占い" if active.role == RoleName.SEER else "霊媒"
            action = "占って" if active.role == RoleName.SEER else "霊媒して"
            verdict = re.search(
                rf"(?:^|[、。\s])(?:{verb}結果|結果|訂正)?[:：、\s]*"
                r"(?:(?P<night>初夜|昨夜|[0-9０-９]{1,2}日目の?夜|昨日|今朝)(?:は|の)?[、：:\s]*"
                rf"(?:(?:{verb}結果|結果)は?[、：:\s]*)?)?{name}"
                rf"(?:(?:を)?{action}|は|が|[=：:、])?\s*(?P<color>白|黒|○|●)"
                r"(?:です|でした|だった|だ)?(?:$|[、。\s！!])",
                text,
            )
            if verdict:
                black = verdict["color"] in ("黒", "●")
                night = _reported_night(verdict["night"], active.role, game.state.day)
                game.public_result(HUMAN, active.role, pid, black, source, referenced_day=night)
                notes.append(player.name + ("は黒" if black else "は白"))
    return "・".join(notes) or None


def _proposal(game: GameController) -> str | None:
    current = speakers(game.state, "", revised=True).get(HUMAN)
    return current[0] if current else None


class _Session:
    def __init__(self, name: str, seed: int | None, mode: str = "standard") -> None:
        if mode not in ("standard", "history"):
            raise ValueError("対戦モードが無効です")
        if mode == "history":
            if seed is None:
                seed = randbelow(2**31)
            elif type(seed) is not int or not 0 <= seed < 2**31:
                raise ValueError("シード値は0〜2147483647の整数で入力してください")
        self.id = token_hex(6)
        self.seed = seed
        if name in AI_NAMES:
            raise ValueError("その名前は村の参加者が使用中です。別の名前を入力してください。")
        self.names = {f"p{i}": n for i, n in enumerate((name, *AI_NAMES))}
        specs = [PlayerSpec(pid, n, pid == HUMAN) for pid, n in self.names.items()]
        self.game = GameController(self.id, specs, seed)
        self.bots = HistoryBots(self.game, seed) if mode == "history" else Bots(self.game, seed)
        self.social = SocialTable(self.bots.choice_seed)
        self.aside: Aside | None = None
        self.questions: list[tuple[str, ChatMessage]] = []
        self.notice: dict[str, str] | None = None
        self.human = self.game.state.players[HUMAN]
        self.speakers: list[str] = []
        self.spoken = 0
        self.paused = False
        self.waiting = False
        self.due = 0.0
        self.frozen_seconds = 0.0

    def _night(self, now: float) -> None:
        # A living player always gets the night screen. Ability-free nights
        # still allow consulting allies and reviewing the table before dawn.
        human_wolf = self.human.alive and self.human.role == RoleName.WEREWOLF
        self.bots.night(defer_attack=human_wolf)
        if human_wolf and self.game.state.day:
            suggest_attacks(self.bots, HUMAN)
        if not self.human.alive:
            self._finish_night(now)

    def _finish_night(self, now: float) -> None:
        state = self.game.state
        if state.phase != Phase.NIGHT:
            raise ValueError("夜の時間ではありません")
        if state.day and self.human.alive:
            if self.human.role == RoleName.SEER and state.pending_divine is None:
                raise ValueError("占い先を選んでください")
            if self.human.role == RoleName.HUNTER and state.pending_guard is None:
                raise ValueError("護衛先を選んでください")
            if self.human.role == RoleName.WEREWOLF and state.pending_attack is None:
                if self.game.alpha_wolf_id == HUMAN:
                    raise ValueError("襲撃先を選んでください")
                # An AI alpha must wait until its human teammate finishes
                # consulting. The last proposal can still change the outcome.
                self.bots.attack()
        if state.pending_attack and state.pending_attack[0] == HUMAN:
            target = state.pending_attack[1]
            self.bots.team.note(state.day, f"あなたがαとして{self.names[target]}への襲撃を確定。")
        self.game.resolve_night()
        if self.human.role in (RoleName.WEREWOLF, RoleName.FREEMASON):
            self.bots.team.morning()
        self.bots.team.avoid.clear()
        self.bots.pack_target = None
        self.due = now + SPECTATOR_SECONDS

    def _discuss(self, now: float) -> None:
        self.game.start_discussion()
        # This day's discussion and first ballot must use the same tie-breaks,
        # even after a runoff the previous day.
        self.game.state.vote_round = 1
        self.game.state.runoff_candidates = []
        self.notice = None
        self.speakers = self.bots.discussion()
        self.exchange = Exchange(self.bots)
        self.offered_reply = False
        self.spoken = 0
        self.paused = self.waiting = False
        self._speak(now)

    def _queue_aside(self) -> None:
        # Only extra slots. No lost reports, prepared arguments or human answers.
        state = self.game.state
        if self.questions or self.spoken >= len(self.speakers) - 2 or self.spoken % 3:
            return
        if self.spoken > (18 if state.day == 1 else 9):
            return
        profiles = self.bots.reasoning.profiles
        lines = public_today(state)
        heard = {m.author_id for m in lines}
        eligible = [
            pid for pid in self.bots._bots() if pid in heard and pid != self.speakers[self.spoken]
        ]
        pick = self.social.choose(
            state, lines, {pid: p.persona for pid, p in profiles.items()}, eligible
        )
        if pick:
            pid, self.aside = pick
            self.speakers.insert(self.spoken, pid)

    def _speak(self, now: float) -> None:
        if self.spoken >= len(self.speakers):
            if not self.human.alive:
                self._end_discussion(now)
            return
        speaker = self.speakers[self.spoken]
        question = self.questions.pop(0)[1] if self.questions else None
        if self.exchange.speaker:
            before = len(self.game.state.chat_log)
            following = self.exchange.speak()
            if len(self.game.state.chat_log) == before:
                self.speakers.pop(self.spoken)
                self._speak(now)
                return
            self.spoken += 1
            if following:
                self.speakers.insert(self.spoken, following)
        elif self.aside:
            cue, self.aside = self.aside, None
            state = self.game.state
            line = offline_line(
                cue.kind,
                self.bots.reasoning.profiles[speaker].persona.name,
                cue.source.content if cue.source else "",
                f"{self.social.seed}:{state.day}:{self.spoken}",
            )
            if cue.valid(line, state, speaker) and line not in self.bots.used_lines:
                self.bots.used_lines.add(line)
                self.game.chat(
                    speaker, line, "public", cue.source.message_id if cue.source else None
                )
                self.social.posted(state, state.chat_log[-1], cue)
                self.spoken += 1
            else:
                self.speakers.pop(self.spoken)
                self._speak(now)
                return
        else:
            self.bots.speak(speaker, question)
            self.spoken += 1
            if question is None:
                self._queue_aside()
                if not self.aside and self.spoken < len(self.speakers):
                    extra = self.exchange.start(self.spoken, speaker)
                    if extra:
                        self.speakers.insert(self.spoken, extra)
        self.waiting = (
            self.human.alive
            and not self.paused
            and not self.offered_reply
            and self.spoken == len(self.speakers) // 2
        )
        self.offered_reply |= self.waiting
        self.due = now + (REPLY_SECONDS if self.waiting else TURN_SECONDS)

    def _end_discussion(self, now: float) -> None:
        if self.game.state.phase != Phase.DISCUSSION:
            raise ValueError("議論中ではありません")
        # Spectator fast-forward skips delays only. Drain exactly the speeches
        # that the timed path would have executed, including public claims.
        if not self.human.alive:
            while self.spoken < len(self.speakers):
                self._speak(now)
        self.game.end_discussion()
        self.questions.clear()
        self.aside = None
        self.speakers = []
        self.spoken = 0
        self.paused = self.waiting = False
        if not self.human.alive:
            self._resolve_votes(now)

    def _resolve_votes(self, now: float) -> None:
        state = self.game.state
        if state.phase not in (Phase.VOTING, Phase.RUNOFF):
            raise ValueError("投票中ではありません")
        if self.human.alive and HUMAN not in state.pending_votes:
            raise ValueError("投票先を選んでください")
        # A runoff requires a fresh human vote, unless we're spectating.
        while True:
            self.bots.vote()
            planned = self.bots.team.votes.get(state.day)
            if planned and self.bots.team.mates():
                label = "決選" if state.phase == Phase.RUNOFF else "投票"
                reason = (
                    "（決選対象外のため再選択）"
                    if (state.phase == Phase.RUNOFF and planned not in state.runoff_candidates)
                    else ""
                )
                self.bots.team.note(
                    state.day, f"{label}の申し合わせ：{self.names[planned]}{reason}"
                )
            self.game.resolve_votes()
            if state.phase != Phase.RUNOFF or self.human.alive:
                break
        self.due = now + SPECTATOR_SECONDS

    def _poll(self, now: float) -> dict[str, Any]:
        state = self.game.state
        if now >= self.due and not self.paused:
            if state.phase == Phase.DISCUSSION:
                self._speak(now)
            elif not self.human.alive and state.phase == Phase.DAWN:
                self._discuss(now)
            elif not self.human.alive and state.phase == Phase.VOTE_RESULT:
                self.game.start_night()
                self._night(now)

        view = self.game.get_player_view(HUMAN)
        view["outgoing_questions"] = [
            {"target": pid, "source": m.message_id} for pid, m in self.questions
        ]
        if self.human.role in (RoleName.WEREWOLF, RoleName.FREEMASON):
            team = self.bots.team
            day = state.day + int(state.phase in (Phase.NIGHT, Phase.DAWN, Phase.VOTE_RESULT))
            view["counsel"] = {
                "day": day,
                "reveal": team.reveal,
                "vote": team.votes.get(day),
                "question": team.questions.get(day),
                "avoid": sorted(team.avoid),
                "bluff": self.bots.wolf_seer if self.human.role == RoleName.WEREWOLF else None,
                "notes": team.notes,
            }
        if self.spoken < len(self.speakers) and not self.waiting and not self.paused:
            view["typing_player_ids"] = [self.speakers[self.spoken]]
        view.update(
            awaiting_your_speech=self.waiting,
            discussion_paused=self.paused,
            discussion_progress={"spoken": self.spoken, "total": len(self.speakers)},
            speech_wait_remaining_seconds=math.ceil(
                self.frozen_seconds if self.paused else self.due - now
            )
            if self.waiting
            else 0,
            speech_wait_token=f"{state.day}:{self.spoken}" if self.waiting else None,
            ai_budget_exhausted=False,
            ai_cost_usd=None,
        )
        if isinstance(self.bots, HistoryBots):
            view.update(mock_mode="history", mock_seed=self.seed)
            if state.phase == Phase.DISCUSSION and self.human.alive:
                view.update(mock_proposal=_proposal(self.game), mock_notice=self.notice)
        return view

    def _queue_question(self, message: ChatMessage) -> None:
        """Give the addressee a reply even after the last scheduled speech."""
        if not re.search(
            r"[?？]|(?:教えて|聞かせて|説明して|答えて|聞きたい|知りたい|どう思う)"
            r"(?:ください|ほしい|です|くれ|下さい|ほしいです)?[。！!]*$",
            message.content,
        ):
            return
        state = self.game.state
        living = [p for p in state.alive_ids() if p != HUMAN]
        # Explicit @mention, then the quoted speaker, then a greeting. The
        # first name in the question may be the subject of a quoted verdict.
        text = message.content
        target = next(
            (p for p in living if text.startswith(("@" + self.names[p], "＠" + self.names[p]))),
            None,
        )
        if target is None and message.reply_to:
            target = next(
                (m.author_id for m in reversed(state.chat_log) if m.message_id == message.reply_to),
                None,
            )
        if target is None:
            target = next((p for p in living if text.startswith(self.names[p])), None)
        if target is None or target not in living:
            return
        # Queue every direct question before the next scheduled
        # announcement. Other players must not answer on the addressee's behalf.
        self.bots.answered.add(message.message_id)
        self.speakers.insert(self.spoken + len(self.questions), target)
        self.questions.append((target, message))

    def _chat(self, body: dict[str, Any], now: float) -> str:
        channel = body.get("channel", "public")
        content = body["content"].strip()
        if not 1 <= len(content) <= 1500:
            raise ValueError("発言は1〜1500文字で入力してください")
        if channel == "public" and self.game.state.phase != Phase.DISCUSSION:
            raise ValueError("全体チャットは議論中のみ使えます")
        mock = isinstance(self.bots, HistoryBots)
        if channel == "wolf" and content in ("賛成", "反対", "保留"):
            state = self.game.state
            today = state.day + int(state.phase == Phase.DAWN)
            if today > 0:
                choices = [
                    (pid, t)
                    for (d, pid), t in state.pack_candidates.items()
                    if d == today
                    and pid != HUMAN
                    and state.players[pid].alive
                    and state.players[t].alive
                ]
                choices.sort(key=lambda pair: pair[0] != self.game.alpha_wolf_id)
                if content == "保留":
                    content = "襲撃先を撤回します。"
                elif choices:
                    name = self.names[choices[0][1]]
                    content = (
                        f"賛成。襲撃先：{name}"
                        if content == "賛成"
                        else f"反対。{name}を噛まないで。"
                    )
            elif content == "反対":
                content = "反対。全員潜伏"
        if channel in ("wolf", "freemason") and content.startswith("別候補："):
            content = (
                "襲撃先："
                if channel == "wolf"
                and (self.game.state.day or self.game.state.phase == Phase.DAWN)
                else "指定："
            ) + content[4:]
        before = _proposal(self.game) if mock and channel == "public" else None
        source = self.game.chat(
            HUMAN, content, channel, body.get("reply_to"), body.get("quote"), body.get("references")
        )
        if channel == "public":
            note = _record_claims(self.game, content, source)
            if mock:
                after = _proposal(self.game)
                if before != after:
                    note = f"吊り提案 → {self.names[after]}" if after else "吊り提案を撤回"
                if note and "撤回" in note:
                    # Suppress stale generic replies. Direct questions have their own queue.
                    self.bots.answered.update(
                        m.message_id
                        for m in self.game.state.chat_log
                        if m.author_id == HUMAN and m.day == self.game.state.day
                    )
                self.notice = {"message_id": source, "text": note} if note else None
            if self.aside:
                self.speakers.pop(self.spoken)
                self.aside = None
            if self.exchange.speaker:
                self.speakers.pop(self.spoken)
                self.exchange.cancel()
            self._queue_question(self.game.state.chat_log[-1])
            self.waiting = False
            self.due = now + TURN_SECONDS
            self.frozen_seconds = TURN_SECONDS
        else:
            message = self.game.state.chat_log[-1]
            self.bots.wolf_seer = self.bots.team.consult(message, self.bots.wolf_seer)
            if channel == "wolf":
                consult_pack(self.bots, message)
        return source

    def dispatch(self, action: str, body: dict[str, Any]) -> dict[str, Any]:
        now = monotonic()
        game = self.game
        state = game.state
        if action == "view":
            return self._poll(now)
        if action == "debug":
            debug = game.get_debug_view()
            if state.phase == Phase.GAME_OVER and isinstance(self.bots, HistoryBots):
                debug["mock_decisions"] = self.bots.decisions
            return debug
        if action == "transcript":
            if state.phase != Phase.GAME_OVER:
                raise ValueError("解析用ログはゲーム終了後に取得できます")
            log: dict[str, Any] = {
                "game_id": self.id,
                "seed": self.seed,
                "provider": "browser",
                "social_chat": True,
                "debate": self.bots.debate.export(),
                "social_events": list(self.social.events),
                "names": self.names,
                "roles": {k: p.role for k, p in state.players.items()},
                "teams": {k: p.team for k, p in state.players.items()},
                "final_state": game.get_debug_view(),
            }
            if isinstance(self.bots, HistoryBots) and self.bots.book:
                log.update(
                    provider="browser-history",
                    mock_decisions=self.bots.decisions,
                    mock_sources=self.bots.book.sources,
                    mock_patterns=self.bots.book.patterns,
                )
            return log
        if state.phase == Phase.GAME_OVER:
            raise ValueError("ゲームは終了しました")
        if action == "start":
            game.start_game()
            # Keep the only playable seat available for the opening discussion.
            if state.first_victim_id == HUMAN:
                state.first_victim_id = RoleAssigner(self.seed).pick_first_victim(
                    {k: p.role for k, p in state.players.items() if k != HUMAN}
                )
            self._night(now)
        elif action == "start-night":
            game.start_night()
            self._night(now)
        elif action == "night-action":
            game.submit_night_action(HUMAN, body["action_type"], body["target_id"])
            self._finish_night(now)
        elif action == "resolve-night":
            self._finish_night(now)
        elif action == "start-discussion":
            self._discuss(now)
        elif action == "end-discussion":
            self._end_discussion(now)
        elif action == "chat":
            return {"ok": True, "message_id": self._chat(body, now)}
        elif action == "co":
            active = current_role_claim(state.speech_events, HUMAN)
            role = RoleName(body["claimed_role"])
            if active and active.role != role:
                _clear_results(game, "")
            game.co(HUMAN, role)
        elif action == "vote":
            game.vote(HUMAN, body["target_id"])
            self._resolve_votes(now)
        elif action == "resolve-votes":
            self._resolve_votes(now)
        elif action == "pass-turn":
            if self.waiting and not self.paused:
                self.waiting = False
                self._speak(now)
        elif action == "discussion-control":
            mode = body["action"]
            if state.phase != Phase.DISCUSSION or mode not in ("pause", "resume", "step"):
                raise ValueError("議論の操作が無効です")
            if mode == "pause" and not self.paused:
                self.frozen_seconds = max(0.0, self.due - now)
                self.paused = True
            elif mode == "resume" and self.paused:
                self.paused = False
                self.due = now + self.frozen_seconds
            elif mode == "step" and self.spoken < len(self.speakers):
                self.paused = True
                self.waiting = False
                self._speak(now)
                self.frozen_seconds = TURN_SECONDS
        else:
            raise ValueError("不明な操作です")
        return {"ok": True}


_session: _Session | None = None


def request_json(path: str, body_json: str) -> str:
    """API bridge. The local human is always p0 regardless of query parameters."""
    global _session
    body = json.loads(body_json)
    if not isinstance(body, dict):
        raise ValueError("リクエストが無効です")
    route = path.partition("?")[0]
    if route == "/api/games":
        name = body.get("human_name", "あなた")
        if not isinstance(name, str) or len(name) > 32:
            raise ValueError("名前は32文字以内で入力してください")
        _session = _Session(
            name.strip() or "あなた", body.get("seed"), body.get("mode", "standard")
        )
        result = {
            "session_id": _session.id,
            "human_player_id": HUMAN,
            "player_names": _session.names,
        }
    else:
        if not _session or not route.startswith(f"/api/games/{_session.id}/"):
            raise ValueError("ゲームが見つかりません")
        try:
            result = _session.dispatch(route.rsplit("/", 1)[-1], body)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("操作が無効です") from exc
    return json.dumps(result, ensure_ascii=False)
