"""Seat-private evidence of a change in pressure following a peaceful night."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from app.ai.reasoning.belief.state import PlayerBeliefState
from app.ai.reasoning.belief.utility import RoleCertainty
from app.ai.reasoning.solver.backend import BeliefSolver, has_role
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.speech_events import SpeechEventType as E
from app.engine.state import ChatChannel, GameState
from app.engine.state import DeathCause as D


@dataclass(frozen=True)
class Shift:
    day: int
    source: str
    previous: str
    target: str
    kind: str
    strength: float


def pressure(shifts: tuple[Shift, ...], target: str) -> float:
    # Several speakers can be mutually exclusive wolf candidates. Don't
    # count a bandwagon as a collection of independent discoveries.
    return max((x.strength for x in shifts if x.target == target), default=0.0)


@lru_cache(maxsize=32)
def _proposal(names: tuple[str, ...]) -> re.Pattern[str]:
    alternatives = "|".join(map(re.escape, names))
    return re.compile(
        r"(?:えっと、|考えたけど、|これまでの議論を振り返って、)?(?:私は|今日は)?"
        r"(?:(?:本)?指定(?:先)?(?:は|[:：→])?(?P<designation>" + alternatives + r")(?:さん)?|"
        rf"(?P<name>{alternatives})(?:さん)?"
        r"(?:に投票(?:する|します)|に一票|に入れる(?:よ|ね|つもり)?|を投票先に選びます|"
        r"を?吊(?:る|ります|ろう|りたい(?:です|な)?|り(?:を推す|で)?|ってほしい)|の処刑を提案します))"
        r"[。!！…]*"
    )


def _calls(s: GameState, day: int) -> dict[str, str]:
    """Last explicit commitment by each speaker, including later withdrawals."""
    names = {p.name: p.player_id for p in s.players.values() if p.name}
    pattern = _proposal(tuple(sorted(names, key=len, reverse=True)))
    declared = {
        (e.source_message_id, e.actor_id): e.target_id
        for e in s.speech_events
        if e.day == day
        and e.source_message_id
        and e.is_binding
        and e.event_type in (E.VOTE_INTENTION, E.ACCUSATION)
        and e.target_id in s.players
    }
    calls: dict[str, str] = {}
    for m in s.chat_log:
        if m.day != day or m.channel != ChatChannel.PUBLIC:
            continue
        text = "".join(m.content.split())
        if re.fullmatch(
            r"(?:今日の|先ほどの|さっきの)?(?:投票先|指定|吊り提案|吊り先)?(?:を|は)?"
            r"(?:撤回(?:します|する)?|取り消(?:します|す))[。!！]*",
            text,
        ):
            calls.pop(m.author_id, None)
            continue
        # Match whole statements, not quotations, questions or yesterday's votes.
        if m.quote or re.search(r"昨日|明日|仮に|なら|場合|撤回|反対|以外|[「」?？]|>>", text):
            continue
        if target := declared.get((m.message_id, m.author_id)):
            calls[m.author_id] = target
            continue
        for sentence in text.split("。"):
            match = pattern.fullmatch(sentence)
            if match:
                calls[m.author_id] = names[match["name"] or match["designation"]]
    return calls


def shifts_after_peace(
    s: GameState, solver: BeliefSolver, b: PlayerBeliefState
) -> tuple[Shift, ...]:
    """Only free choices can reveal a pivot. Rebuild from the visible prefix."""
    if not s.last_resolved_night:
        return ()
    deaths = {d.player_id: d for d in s.death_records}
    corpses = {d.day for d in deaths.values() if d.cause in (D.ATTACKED, D.CURSED)}
    mornings = sorted(
        {
            d.day + 1
            for d in deaths.values()
            if d.cause == D.EXECUTED
            and 0 < d.day <= s.last_resolved_night
            and d.day < s.day
            and d.day not in corpses
        }
    )
    if not mornings:
        return ()
    # Ignore still sealed ballots. In runoffs only the already published
    # first round is a free choice. A forced move is never corroboration.
    revealed = (s.phase == Phase.RUNOFF and s.vote_round > 1) or any(
        d.cause == D.EXECUTED and d.day == s.day for d in deaths.values()
    )
    first = {
        (v.day, v.voter_id): v.target_id
        for v in s.vote_records
        if v.round == 1 and (v.day < s.day or (v.day == s.day and revealed))
    }
    reports = s.public_result_claims
    claims = s.co_declarations
    shifts = []
    for day in mornings:
        old_calls = _calls(s, day - 1)
        old = old_calls.copy()
        previous = set(old.items())
        old.update({p: t for (d, p), t in first.items() if d == day - 1})
        previous.update((v.voter_id, v.target_id) for v in s.vote_records if v.day == day - 1)
        calls = _calls(s, day)
        votes = {p: t for (d, p), t in first.items() if d == day}
        new = {**calls, **votes}
        count = Counter(new.values())
        for p, q in sorted(new.items()):
            if (
                p not in old
                or old[p] not in s.players
                or p not in s.players
                or q not in s.players
                or (p, q) in previous
                or b.player_id in (p, q)
                or p == q
            ):
                continue
            if any(a in deaths and deaths[a].day < day for a in (p, q)):
                continue
            certainty = b.certainty_of(p)
            if certainty == RoleCertainty.EXCLUDED:
                continue
            # Public suspicion is a ranking signal, never an identity oracle.
            trust = (
                1.0
                if certainty == RoleCertainty.CONFIRMED
                else min(0.8, max(0.0, b.public_suspicion_scores.get(p, 0)) / 2)
            )
            if trust < 0.25:
                continue
            called = calls.get(p) == q
            voted = votes.get(p) == q
            # Most players switch votes every day. For an unconfirmed
            # source, a bare vote matters only if they abandoned a sustained
            # position, or keep pressing the new target on another free day.
            sustained = (
                first.get((day - 2, p)) == old[p]
                or (old_calls.get(p) == old[p] and (day - 1, p) in first)
                or first.get((day + 1, p)) == q
            )
            if not called and certainty != RoleCertainty.CONFIRMED and not sustained:
                continue
            kind = "誘導と投票" if called and voted else "誘導" if called else "投票"
            # Moving off yesterday's execution costs nothing. A new public
            # black, retaliation or joining a wagon also explains the move.
            strength = trust * (2.0 if called and voted else 1.4 if called else 1.0)
            if old[p] in deaths and deaths[old[p]].day < day:
                strength *= 0.35
            if old.get(q) == p or count[q] >= 3:
                strength *= 0.5
            if any(
                v.result_type == "seer" and v.target_id == q and v.is_werewolf and v.day == day
                for v in reports
            ):
                strength *= 0.25
            if any(
                c.player_id == q
                and c.claimed_role in (R.FREEMASON, R.MEDIUM, R.SEER)
                and c.day < day
                for c in claims
            ):
                strength *= 0.25
            # Ordinary vote churn is common. A lone vote needs a stronger
            # wolf read than a public attempt to bring others along.
            if strength < (0.2 if called else 0.5):
                continue
            if not solver.is_possible(has_role(p, R.WEREWOLF) & has_role(q, R.FOX)):
                continue
            age = s.day - day
            shifts.append(Shift(day, p, old[p], q, kind, strength * 0.65**age))
    return tuple(shifts)
