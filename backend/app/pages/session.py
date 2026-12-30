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

from app.engine.game import GameController, PlayerSpec
from app.engine.phases import Phase
from app.engine.roles import RoleAssigner, RoleName
from app.engine.speech_events import current_role_claim
from app.engine.state import ChatMessage
from app.pages.bots import Bots
from app.pages.history_bots import HistoryBots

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


def _record_claims(game: GameController, text: str, source: str) -> None:
    """Accept explicit declarations, not discussion about another player's CO."""
    text = text.replace("ＣＯ", "CO").replace("ｃｏ", "CO")
    if re.fullmatch(r"CO(?:を)?撤回(?:します)?[。！!]*", text, re.I):
        game.retract_co(HUMAN, source)
        return
    claim = re.match(
        r"^(?:私|僕|俺)?(?:は)?(占い師?|霊媒師?|共有者?|狩人)\s*"
        r"(?:CO(?:します|です)?|です)(?:$|[\s、。！!,：:]+)",
        text,
        re.I,
    )
    if claim:
        game.co(HUMAN, _CLAIMS[claim[1]], source)
        text = text[claim.end() :]
    active = current_role_claim(game.state.speech_events, HUMAN)
    if active is None:
        return
    for pid, player in game.state.players.items():
        if pid == HUMAN:
            continue
        name = re.escape(player.name) + r"(?:さん)?"
        if active.role == RoleName.FREEMASON:
            if re.match(rf"^相方(?:は|[:：])?\s*{name}(?:です)?(?:$|[\s、。！!])", text):
                game.claim_freemason_partner(HUMAN, pid, source)
        elif active.role in (RoleName.SEER, RoleName.MEDIUM):
            verdict = re.search(
                rf"(?:^|[、。\s])(?:占い結果|霊媒結果|結果)?[:：\s]*{name}"
                r"(?:は|が|[:：])?\s*(白|黒|○|●)(?:です|でした)?(?:$|[、。\s！!])",
                text,
            )
            if verdict:
                game.public_result(HUMAN, active.role, pid, verdict[1] in ("黒", "●"), source)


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
        self.names = {f"p{i}": n for i, n in enumerate((name, *AI_NAMES))}
        specs = [PlayerSpec(pid, n, pid == HUMAN) for pid, n in self.names.items()]
        self.game = GameController(self.id, specs, seed)
        self.bots = HistoryBots(self.game, seed) if mode == "history" else Bots(self.game, seed)
        self.questions: dict[str, ChatMessage] = {}
        self.human = self.game.state.players[HUMAN]
        self.speakers: list[str] = []
        self.spoken = 0
        self.paused = False
        self.waiting = False
        self.due = 0.0

    def _night(self, now: float) -> None:
        self.bots.night()
        state = self.game.state
        needs_action = self.human.role == RoleName.SEER or (
            state.day > 0
            and (self.human.role == RoleName.HUNTER or self.game.alpha_wolf_id == HUMAN)
        )
        if not self.human.alive or not needs_action:
            self.game.resolve_night()
            self.due = now + SPECTATOR_SECONDS

    def _discuss(self, now: float) -> None:
        self.game.start_discussion()
        self.speakers = self.bots.discussion()
        self.spoken = 0
        self.paused = self.waiting = False
        self._speak(now)

    def _speak(self, now: float) -> None:
        if self.spoken >= len(self.speakers):
            if not self.human.alive:
                self._end_discussion(now)
            return
        speaker = self.speakers[self.spoken]
        self.bots.speak(speaker, self.questions.pop(speaker, None))
        self.spoken += 1
        self.waiting = (
            self.human.alive and not self.paused and self.spoken == len(self.speakers) // 2
        )
        self.due = now + (REPLY_SECONDS if self.waiting else TURN_SECONDS)

    def _end_discussion(self, now: float) -> None:
        if self.game.state.phase != Phase.DISCUSSION:
            raise ValueError("議論中ではありません")
        self.game.end_discussion()
        self.questions.clear()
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
        if self.spoken < len(self.speakers) and not self.waiting and not self.paused:
            view["typing_player_ids"] = [self.speakers[self.spoken]]
        view.update(
            awaiting_your_speech=self.waiting,
            discussion_paused=self.paused,
            discussion_progress={"spoken": self.spoken, "total": len(self.speakers)},
            speech_wait_remaining_seconds=math.ceil(self.due - now) if self.waiting else 0,
            speech_wait_token=f"{state.day}:{self.spoken}" if self.waiting else None,
            ai_budget_exhausted=False,
            ai_cost_usd=None,
        )
        if isinstance(self.bots, HistoryBots):
            view.update(mock_mode="history", mock_seed=self.seed)
        return view

    def _queue_question(self, message: ChatMessage) -> None:
        """Give the addressee a reply even after the last scheduled speech."""
        if not re.search(r"[?？]", message.content):
            return
        state = self.game.state
        living = [p for p in state.alive_ids() if p != HUMAN]
        target = next(
            (p for p in living if message.content.lstrip("@＠").startswith(self.names[p])),
            None,
        )
        if not target and message.reply_to:
            target = next(
                (m.author_id for m in reversed(state.chat_log) if m.message_id == message.reply_to),
                None,
            )
        if target is None or target not in living:
            return
        # Coalesce rapid follow-ups per addressee without consuming a scheduled
        # announcement. Other players must not answer on the addressee's behalf.
        self.bots.answered.add(message.message_id)
        if target not in self.questions:
            self.speakers.insert(self.spoken, target)
        self.questions[target] = message

    def _chat(self, body: dict[str, Any], now: float) -> str:
        channel = body.get("channel", "public")
        content = body["content"].strip()
        if not 1 <= len(content) <= 1500:
            raise ValueError("発言は1〜1500文字で入力してください")
        if channel == "public" and self.game.state.phase != Phase.DISCUSSION:
            raise ValueError("全体チャットは議論中のみ使えます")
        source = self.game.chat(
            HUMAN, content, channel, body.get("reply_to"), body.get("quote"), body.get("references")
        )
        if channel == "public":
            _record_claims(self.game, content, source)
            if isinstance(self.bots, HistoryBots):
                self._queue_question(self.game.state.chat_log[-1])
            self.waiting = False
            self.due = now + TURN_SECONDS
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
            game.resolve_night()
            self.due = now + SPECTATOR_SECONDS
        elif action == "resolve-night":
            if state.day != 0 or self.human.role != RoleName.SEER:
                raise ValueError("初日の占いのみスキップできます")
            game.resolve_night()
            self.due = now + SPECTATOR_SECONDS
        elif action == "start-discussion":
            self._discuss(now)
        elif action == "end-discussion":
            self._end_discussion(now)
        elif action == "chat":
            return {"ok": True, "message_id": self._chat(body, now)}
        elif action == "co":
            game.co(HUMAN, body["claimed_role"])
        elif action == "vote":
            game.vote(HUMAN, body["target_id"])
            self._resolve_votes(now)
        elif action == "resolve-votes":
            self._resolve_votes(now)
        elif action == "pass-turn":
            if self.waiting:
                self.waiting = False
                self._speak(now)
        elif action == "discussion-control":
            mode = body["action"]
            if state.phase != Phase.DISCUSSION or mode not in ("pause", "resume", "step"):
                raise ValueError("議論の操作が無効です")
            self.waiting = False
            self.paused = mode != "resume"
            if mode != "pause":
                self._speak(now)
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
