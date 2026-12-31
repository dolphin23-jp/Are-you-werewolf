"""Public features at discussion time. No current ballot or private card access."""

import re
from collections import Counter

from app.engine.roles import RoleName as R
from app.engine.state import ChatChannel, DeathCause, GameState


def signals(s: GameState) -> tuple[float, ...]:
    alive = set(s.alive_ids())
    claims = {c.player_id: c.claimed_role for c in s.co_declarations}
    seers = {p for p, r in claims.items() if r == R.SEER}
    live = seers & alive
    dead = {d.player_id for d in s.death_records if d.cause == DeathCause.EXECUTED}
    medium = {
        v.target_id: v.is_werewolf
        for v in s.public_result_claims
        if v.result_type == "medium" and v.target_id in dead
    }
    black = {
        v.target_id for v in s.public_result_claims if v.result_type == "seer" and v.is_werewolf
    }
    prev = {v.voter_id: v.target_id for v in s.vote_records if v.day == s.day - 1}
    return (
        1,
        (len(alive) - 10) / 3,
        (len(alive) - 10) ** 2 / 16,
        s.day - 4,
        len(live),
        len(seers - dead - alive),
        len(seers & dead),
        sum(medium.values()),
        len(medium) - sum(medium.values()),
        len(black & dead),
        len(black & live),
        len((black & alive) - live),
        sum(t in live for t in prev.values()),
        sum(claims.get(p) == R.MEDIUM for p in alive),
        sum(claims.get(p) == R.FREEMASON for p in alive),
        int(len(live) >= 3),
        sum(p in dead and role == R.MEDIUM for p, role in claims.items()),
    )


def cut_signals(s: GameState) -> tuple[float, ...]:
    """Evidence for postponing a cut or acting before the usual deadline."""
    alive = set(s.alive_ids())
    seers = {c.player_id for c in s.co_declarations if c.claimed_role == R.SEER}
    live = seers & alive
    recent = [
        r
        for r in s.public_result_claims
        if r.result_type == "seer" and r.claimant_id in live and r.day == s.day
    ]
    revealed = {
        r.target_id
        for r in s.public_result_claims
        if r.claimant_id in live and r.result_type == "seer"
    }
    grey = alive - revealed - {c.player_id for c in s.co_declarations}
    overnight = {
        d.player_id
        for d in s.death_records
        if d.day == s.day - 1 and d.cause != DeathCause.EXECUTED
    }
    return (
        *signals(s),
        int(bool(seers & overnight)),
        int(not overnight),
        int(len(overnight) >= 2),
        sum(c.day == s.day and c.player_id in live for c in s.co_declarations),
        int(any(r.is_werewolf and r.target_id in alive - live for r in recent)),
        int(any(r.is_werewolf and r.target_id in live for r in recent)),
        len(grey),
        int(len(grey) <= 1),
        int(len(alive) % 2 == 0),
        int(any(v.target_id in live and v.day == s.day - 1 for v in s.vote_records)),
    )


def speakers(s: GameState, observer: str, *, revised: bool = False) -> dict[str, tuple[str, int]]:
    """Last explicit current proposal per speaker. Do not parse votes or private talk."""
    leaders = {c.player_id for c in s.co_declarations if c.claimed_role == R.FREEMASON}
    names = sorted(((s.players[p].name, p) for p in s.alive_ids()), key=lambda x: -len(x[0]))
    by_speaker: dict[str, tuple[str, int]] = {}
    for m in s.chat_log:
        if m.channel != ChatChannel.PUBLIC or m.author_id == observer or m.day != s.day:
            continue
        text = re.sub(r"\s+", "", m.content)
        if revised and re.fullmatch(
            r"(?:今日の|先ほどの|さっきの)?(?:指定|吊り先|投票先|吊り|吊り提案)?"
            r"(?:を|は)?(?:撤回(?:します|する|です|したいです)?|取り消(?:し|す|します))[。!！]*",
            text,
        ):
            by_speaker.pop(m.author_id, None)
            continue
        if len(text) > 55 or re.search(
            r"明日|昨日|なら|場合|ない|なく|やめ|仮定|[?？「」]|>>|撤回|反対|以外|吊るな|変更前",
            text,
        ):
            continue
        designation = re.match(r"^(?:今日(?:は)?|本)?指定(?:先)?(?:は|[:：→])?", text)
        body = text[designation.end() :] if designation else text
        for name, pid in names:
            if not name:
                continue
            if (designation and body.startswith(name)) or re.match(
                r"^(?:今日(?:は)?|一旦|まず)?"
                + re.escape(name)
                + r"(?:さん)?(?:を|から)?(?:吊り|吊る|吊ろう|吊って|切り|切ろう|切る)",
                body,
            ):
                by_speaker[m.author_id] = (
                    pid,
                    2 if designation and m.author_id in leaders else 1,
                )
                break
    return by_speaker


def proposals(s: GameState, observer: str) -> dict[str, float]:
    by_speaker = speakers(s, observer)
    scores: Counter[str] = Counter()
    for pid, weight in by_speaker.values():
        scores[pid] += weight
    return dict(scores)
