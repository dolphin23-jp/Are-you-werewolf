"""Public discussion memory and private tie-breaking for the two browser modes."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from math import isfinite

from app.ai.reasoning.belief.engine import BeliefEngine
from app.ai.reasoning.belief.utility import RoleCertainty
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, ChatMessage, GameState


@dataclass(frozen=True)
class Position:
    message_id: str
    day: int
    actor: str
    target: str
    intent: str
    direction: int  # +1 suspicion, -1 defense, 0 question or withdrawal
    basis: str
    reply_to: str | None = None
    evidence: str | None = None


@dataclass(frozen=True)
class Effect:
    position: Position
    weight: float


@dataclass(frozen=True)
class Review:
    baseline: str
    choice: str
    effects: tuple[Effect, ...]

    def summary(self, state: GameState) -> str:
        if not self.effects:
            return ""
        names = state.players
        strongest = next(
            (e for e in self.effects if (e.position.target == self.choice) == (e.weight > 0)),
            self.effects[0],
        )
        p = strongest.position
        sign = "投票を後押し" if strongest.weight > 0 else "投票に慎重になった"
        detail = f"{names[p.actor].name}の発言（{p.message_id}、{p.basis}）で"
        detail += f"{names[p.target].name}への{sign}。"
        if self.choice != self.baseline:
            detail += (
                f"議論の影響で{names[self.baseline].name}から{names[self.choice].name}に変更。"
            )
        return detail


_CANCEL = re.compile(
    r"(?:今日の|先ほどの|さっきの)?(?:指定|吊り先|投票先|吊り|吊り提案|疑い|発言)?"
    r"(?:を|は)?(?:撤回(?:します|する|です|したいです)?|取り消(?:し|す|します))[。!！]*"
)


class Debate:
    def __init__(self, state: GameState):
        self.state = state
        self.positions: list[Position] = []
        self.reviews: list[dict[str, object]] = []
        self.last_review: dict[str, Review] = {}
        self.ballot_sources: dict[tuple[int, int, str], Position] = {}
        self._index = 0
        self._posted: dict[str, Position] = {}
        self._names = {p.name: p.player_id for p in state.players.values() if p.name}
        names = "|".join(map(re.escape, sorted(self._names, key=len, reverse=True)))
        self._statement = re.compile(
            rf"(?:私は|僕は|俺は|今は|今日は|やっぱり|やっぱ|まずは|指定[：:])?"
            rf"(?P<name>{names})(?:さん)?(?P<body>.+)"
        )

    def register(self, post: Position) -> None:
        # Only the intent actually spoken goes here, never an unannounced plan.
        self._posted[post.message_id] = post

    def _parse(self, m: ChatMessage) -> Position | None:
        text = "".join(m.content.split())
        if _CANCEL.fullmatch(text):
            return Position(m.message_id, m.day, m.author_id, "", "withdraw", 0, "撤回")
        if not self.state.players[m.author_id].is_human:
            # Some stock lines combine a clear pledge with a follow-up question.
            text = text.split("。", 1)[0]
        if len(text) > 90 or re.search(r"[「」『』？?]|なら|かも|昨日|明日|撤回|>>", text):
            return None
        if m.reply_to and re.fullmatch(
            r"(?:それは|私も)?(?:同意|賛成|反対|違う)(?:です)?[。！!]*", text
        ):
            src = next((p for p in reversed(self.positions) if p.message_id == m.reply_to), None)
            if src and src.direction and src.actor != m.author_id and src.day == m.day:
                agree = "同意" in text or "賛成" in text
                return Position(
                    m.message_id,
                    m.day,
                    m.author_id,
                    src.target,
                    "echo" if agree else "counter",
                    src.direction if agree else -src.direction,
                    "同調" if agree else "反論",
                    m.reply_to,
                )
        match = self._statement.fullmatch(text)
        if not match:
            return None
        target = self._names[match["name"]]
        body = match["body"].rstrip("。！!")
        if target == m.author_id:
            return None
        if re.fullmatch(
            r"(?:は|を|の)?(?:村目|白い|白置き|吊り反対|吊らない|疑ってない|村寄り)(?:です|だよ)?",
            body,
        ):
            intent, sign, basis = "defend", -1, "擁護"
        elif re.fullmatch(
            r"(?:が|を|は)?(?:怪しい|気になる|黒い|黒目|疑ってる|疑っている)(?:です|よ)?(?:。.*)?",
            body,
        ):
            intent, sign, basis = "suspect", 1, "疑い"
        elif re.fullmatch(
            r"(?:を吊ろう|を吊る|吊り|に投票する|に入れる|に投票します|に投票したい)(?:よ|つもり)?(?:。.*)?",
            body,
        ):
            intent, sign, basis = "declare", 1, "投票表明"
        else:
            return None
        return Position(m.message_id, m.day, m.author_id, target, intent, sign, basis, m.reply_to)

    def sync(self) -> None:
        for m in self.state.chat_log[self._index :]:
            if m.channel != ChatChannel.PUBLIC:
                continue
            pos = self._posted.pop(m.message_id, None) or self._parse(m)
            if pos:
                self.positions.append(pos)
        self._index = len(self.state.chat_log)

    def active(self) -> list[Position]:
        """Latest read per speaker and subject. Corrections retire dependent arguments."""
        self.sync()
        latest: dict[tuple[str, str, int], Position] = {}
        invalid: set[str] = set()
        originals: dict[tuple[str, str, int], set[str]] = {}
        for p in self.positions:
            key = p.actor, p.target, p.day
            if p.intent == "withdraw":
                for k in list(latest):
                    if k[0] == p.actor and k[2] == p.day:
                        invalid.update(originals.pop(k))
                        del latest[k]
            elif p.direction:
                if p.intent == "declare":
                    for k, old in list(latest.items()):
                        if old.actor == p.actor and old.intent == "declare" and old.day == p.day:
                            invalid.update(originals.pop(k))
                            del latest[k]
                if key in latest and latest[key].direction != p.direction:
                    invalid.update(originals.pop(key))
                # A follow-up may cite the very position it clarifies.
                # Only dependencies on retracted statements are discarded.
                latest.pop(key, None)
                latest[key] = p
                originals.setdefault(key, set()).add(p.message_id)
        # References only point backwards. A response to an obsolete argument
        # stays in the transcript but is no longer independent pressure.
        for p in self.positions:
            if p.evidence in invalid or (p.reply_to in invalid and p.intent in ("counter", "echo")):
                invalid.add(p.message_id)
        return [p for p in latest.values() if p.message_id not in invalid]

    def _effects(self, seat: BeliefEngine, pool: set[str]) -> list[Effect]:
        state = self.state
        b, traits = seat.state, seat.traits
        pid = b.player_id
        active = list(
            {(p.actor, p.target): p for p in self.active() if 0 <= state.day - p.day <= 1}.values()
        )
        # Retain yesterday's reads, but don't let yesterday's crowd vote today.
        mine = {p.target: p.direction for p in active if p.actor == pid}
        rapport = {p.actor: -p.direction for p in active if p.target == pid}
        prior = {
            v.target_id for v in state.vote_records if v.voter_id == pid and v.day == state.day - 1
        }
        miss = any(
            r.target_id in prior
            and r.result_type == "medium"
            and not r.is_werewolf
            and r.day == state.day
            and b.source_trust.get(r.claimant_id, 0) >= 0
            for r in state.public_result_claims
        )
        effects: list[Effect] = []
        for p in active:
            if p.target not in pool or p.actor in (pid, p.target) or state.day - p.day > 1:
                continue
            # The board engine already counts ordinary execution proposals.
            if p.intent == "declare" or b.certainty_of(p.actor) == RoleCertainty.CONFIRMED:
                continue
            trust = b.source_trust.get(p.actor, 0)
            if trust < 0:
                continue
            checked = p.basis in (
                "発言と初票のずれ",
                "意見の反転",
                "先に示した意見",
                "決選候補の制約",
                "決選での票替え",
            )
            scale = traits.evidence_weight if checked else traits.scale_for("majority_pressure")
            if not scale:
                continue
            strength = (0.36 if checked else 0.20) * scale
            if p.intent in ("press", "counter", "defend", "revise") and p.reply_to:
                strength *= 1.25
            if p.basis == "自分への黒判定":
                strength *= 0.35
            if p.intent == "echo":
                if p.reply_to and any(
                    x.message_id == p.reply_to and x.actor == pid for x in active
                ):
                    continue
                strength *= 0.25
            if p.day < state.day:
                strength *= 0.25
            if mine.get(p.target) == -p.direction:
                strength /= 1 + traits.switching_cost
            if miss:
                strength *= 1 + 0.15 * traits.emotional_susceptibility
            affinity = rapport.get(p.actor, 0) * traits.emotional_susceptibility
            strength *= 1 + min(0.3, trust * traits.trust_sensitivity * 0.2) + 0.15 * affinity
            # Wolves can follow a public case for cover, but never trade
            # a pack member for a civilian. A madman prefers trusted seats.
            if state.players[pid].role == RoleName.MADMAN:
                strength *= -0.6
            effects.append(Effect(p, p.direction * strength))
        return effects

    def compare(
        self, seat: BeliefEngine, baseline: str, scores: dict[str, float], ranking: dict[str, float]
    ) -> Review:
        """Compare the identical shortlist/tie-break with and without new arguments."""
        pid = seat.state.player_id
        fixed = Review(baseline, baseline, ())
        if any(
            p.actor == pid
            and p.day == self.state.day
            and p.intent == "declare"
            and p.target == baseline
            for p in self.active()
        ):
            return fixed
        role = self.state.players[pid].role
        certainty = RoleCertainty.EXCLUDED if role == RoleName.WEREWOLF else RoleCertainty.UNKNOWN
        pool = {
            p
            for p in ranking
            if isfinite(scores[p])
            and seat.state.certainty_of(p) == certainty
            and abs(scores[p] - scores[baseline]) <= 0.65
        }
        if baseline not in pool or len(pool) < 2:
            return fixed
        effects = self._effects(seat, pool)
        if not effects:
            return fixed
        adjusted = ranking.copy()
        for p in pool:
            delta = sum(e.weight for e in effects if e.position.target == p)
            adjusted[p] += max(-0.48, min(0.48, delta))
        # The underlying score already includes inertia and (in history
        # mode) a bonus for staying with the discussion candidate.
        cost = seat.traits.switching_cost * 0.55
        challengers = [
            p
            for p in ranking
            if p in pool
            and p != baseline
            and adjusted[p] > adjusted[baseline] + cost
            and adjusted[p] - ranking[p] > adjusted[baseline] - ranking[baseline]
        ]
        choice = max(challengers, key=adjusted.__getitem__, default=baseline)
        relevant = [e for e in effects if e.position.target in (baseline, choice)]
        relevant.sort(key=lambda e: abs(e.weight), reverse=True)
        return Review(baseline, choice, tuple(relevant))

    def record(self, pid: str, review: Review, previous: str | None) -> None:
        self.last_review[pid] = review
        if not review.effects:
            return
        if self.state.phase in (Phase.VOTING, Phase.RUNOFF) and review.choice != review.baseline:
            # Keep the argument for the actor's own later answer. Never
            # infer motives for a different seat from the audit trail.
            source = next(
                (
                    e.position
                    for e in review.effects
                    if e.weight > 0
                    and e.position.target == review.choice
                    and e.position.direction > 0
                    and e.position.day == self.state.day
                ),
                None,
            )
            if source:
                self.ballot_sources[self.state.day, self.state.vote_round, pid] = source
        through = next(
            (
                m.message_id
                for m in reversed(self.state.chat_log)
                if m.channel == ChatChannel.PUBLIC
            ),
            None,
        )
        self.reviews.append(
            {
                "actor": pid,
                "day": self.state.day,
                "phase": self.state.phase.value,
                "through": through,
                "round": self.state.vote_round,
                "previous": previous,
                "baseline": review.baseline,
                "target": review.choice,
                "summary": review.summary(self.state),
                "sources": [
                    {"message_id": e.position.message_id, "weight": round(e.weight, 4)}
                    for e in review.effects
                ],
            }
        )

    def export(self) -> dict[str, object]:
        if self.state.phase != Phase.GAME_OVER:
            raise ValueError("議論の検証は終局後のみ可能です")
        self.sync()
        return {"positions": [asdict(p) for p in self.positions], "reviews": self.reviews}
