"""Short-lived optional speech cues. No transcript or private fact enters the prompt."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.engine.roles import RoleName as R
from app.engine.state import ChatChannel, ChatMessage, DeathCause, GameState

PRESS = re.compile("怪し|疑|吊|臭い|偽|黒|●|人外|指定|真切|信用でき|切りたい|狼目")
CONFLICT = re.compile(
    "矛盾|ブレ|ぶれ|さっきと|言ってること|言ってた|言ってな|掌返|手のひら|変わって|発言と|昨日と|票替え|票変え"
)
SOCIAL = re.compile(
    "草|笑|w{2,}|ワロ|ネタ|冗談|ふざけ|イライラ|キレそう|もういい|もう無理|諦め|あきらめ|疲れた|つらい|うける|雑談",
    re.I,
)
PUSH = re.compile("吊|指定|決め打|グレラン|ロラ|飼い")
READ = re.compile("怪し|疑|人外|真目|偽|村目|狼目|白い|黒い|信用|真切")
DESIGNATE = re.compile(r"^(?:本|仮|今日(?:は)?)?指定(?:先)?(?:は|:|→)?")
BLACK = re.compile("●|黒判定|人狼でした|は狼です")
SCENES = (
    "black",
    "designated",
    "miss",
    "true_seer",
    "false_seer",
    "partner",
    "contradiction",
    "endgame",
    "social",
)


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", "".join(text.split()))


@dataclass(frozen=True)
class Line:
    speaker: str
    text: str
    pressure: bool
    conflict: bool
    social: bool
    black: bool
    designation: str

    @classmethod
    def make(cls, speaker: str, text: str) -> Line:
        t = norm(text)
        m = DESIGNATE.match(t)
        target = t[m.end() :] if m and not re.search("撤回|やめ|反対|[?]|なら", t) else ""
        return cls(
            speaker,
            t,
            bool(PRESS.search(t)),
            bool(CONFLICT.search(t)),
            bool(SOCIAL.search(t)),
            bool(BLACK.search(t)),
            target,
        )


def scenes(
    lines: Sequence[Line],
    name: str,
    claimed_seer: bool,
    true_seer: bool,
    mates: tuple[str, ...],
    miss: bool,
    seats: int,
) -> tuple[str, ...]:
    """Look back at most twelve public messages; direct triggers expire on reply."""
    active = set()
    if miss:
        active.add("miss")
    if seats <= 6:
        active.add("endgame")
    for age, m in enumerate(reversed(lines[-12:])):
        if m.speaker == name:
            break
        if age < 3 and m.social:
            active.add("social")
        if not name:
            continue
        if name in m.text:
            if m.designation.startswith(name):
                active.add("designated")
            if m.black and (
                name + "●" in m.text
                or "●" + name in m.text
                or name + "は狼です" in m.text
                or name + "黒判定" in m.text
                or name + "人狼でした" in m.text
            ):
                active.add("black")
            if m.conflict:
                active.add("contradiction")
            if claimed_seer and m.pressure:
                active.add("true_seer" if true_seer else "false_seer")
        if m.pressure and any(a and a in m.text for a in mates):
            active.add("partner")
    return tuple(sorted(active))


def current(s: GameState, pid: str, lines: list[ChatMessage]) -> tuple[str, ...]:
    return context(s, pid, lines)[0]


def context(
    s: GameState, pid: str, lines: list[ChatMessage]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    me = s.players[pid]
    mates = (
        tuple(norm(p.name) for p in s.players_by_role(R.WEREWOLF) if p.player_id != pid and p.alive)
        if me.role == R.WEREWOLF
        else ()
    )
    claims = {c.player_id: c.claimed_role for c in s.co_declarations}
    old = next(
        (v.target_id for v in reversed(s.vote_records) if v.day == s.day - 1 and v.voter_id == pid),
        None,
    )
    executed = {
        d.player_id
        for d in s.death_records
        if d.day == s.day - 1 and d.cause == DeathCause.EXECUTED
    }
    miss = old in executed and any(
        v.result_type == "medium" and v.day == s.day and v.target_id == old and not v.is_werewolf
        for v in s.public_result_claims
    )
    recent = [
        Line.make(norm(s.players[m.author_id].name), m.content)
        for m in lines
        if m.channel == ChatChannel.PUBLIC and m.day == s.day and m.author_id in s.players
    ]
    events = scenes(
        recent,
        norm(me.name),
        claims.get(pid) == R.SEER,
        me.role == R.SEER,
        mates,
        miss,
        len(s.alive_ids()),
    )
    return events, pressure_features(recent, norm(me.name), mates, events, len(s.alive_ids()))


def adjusted(
    base: tuple[float, ...], events: tuple[str, ...], rates: Mapping[str, tuple[float, ...]]
) -> tuple[float, ...]:
    """Pool overlapping residuals without summing correlated triggers."""
    if not events:
        return (*base, 0.0)
    weights = [rates[e] for e in events if e in rates]
    if not weights:
        return (*base, 0.0)
    delta = [sum(col) / len(weights) for col in zip(*weights, strict=True)]
    values = [max(0.005, base[i] + delta[i]) for i in range(4)]
    return (*(v / sum(values) for v in values), min(0.98, max(0.02, base[4] + delta[4])), delta[5])


def pressure_features(
    history: Sequence[Line], name: str, mates: tuple[str, ...], events: tuple[str, ...], seats: int
) -> tuple[str, ...]:
    """Only visible conversation and the speaker's own known pack."""
    if not ("partner" in events or "false_seer" in events):
        return ()
    own = [
        m.text
        for m in history
        if m.speaker == name and "CO" not in m.text.upper() and not m.black and "○" not in m.text
    ]
    recent = []
    for m in reversed(history[-12:]):
        if m.speaker == name:
            break
        recent.append(m)
    tags = [
        f"alive:{seats}",
        f"activity:{min(len(own), 4)}",
        f"silence:{len(recent) // 3}",
        f"progress:{min(len(history) // 15, 4)}",
    ]
    if own:
        tags.append(f"style:{round(3 * sum(len(t) <= 15 for t in own) / len(own))}")
        tags.append(f"asks:{any('?' in t for t in own)}")
    for event, targets in [("false_seer", (name,)), ("partner", mates)]:
        if event not in events:
            continue
        hits = [
            (i, m)
            for i, m in enumerate(recent)
            if m.pressure and any(p and p in m.text for p in targets)
        ]
        if not hits:
            continue
        i, last = hits[0]
        mode = (
            "designate"
            if last.designation
            else "question"
            if "?" in last.text
            else "push"
            if PUSH.search(last.text)
            else "black"
            if last.black
            else "read"
        )
        tags.extend(
            [
                event + ":" + mode,
                event + (":crowd" if len({m.speaker for _, m in hits}) > 1 else ":single"),
                event + (":now" if i < 3 else ":later"),
            ]
        )
    for label, pattern in [("push", PUSH), ("read", READ), ("question", re.compile(r"\?"))]:
        tags.append(f"{label}:{min(2, sum(bool(pattern.search(m.text)) for m in history[-5:]))}")
    tags.append(f"short:{min(4, sum(len(m.text) <= 15 for m in history[-5:]))}")
    return tuple(tags)


def refined(
    old: tuple[float, ...], tags: tuple[str, ...], weights: Mapping[str, tuple[float, ...]]
) -> tuple[float, ...]:
    if not tags:
        return old
    delta = [sum(weights[t][j] for t in tags if t in weights) for j in range(6)]
    # Only adjust the odds of a proposal. Keep relative preferences for other topics.
    proposal = min(0.85, max(0.01, old[1] + delta[1]))
    values = [proposal if i == 1 else old[i] * (1 - proposal) / (1 - old[1]) for i in range(4)]
    return (
        *(v / sum(values) for v in values),
        min(0.98, max(0.02, old[4] + delta[4])),
        max(-0.12, min(0.12, old[5] + delta[5])),
    )
