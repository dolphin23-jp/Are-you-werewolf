"""Rebuild personal evidence from the public prefix, including after a reload."""

import re
import unicodedata
from math import exp, log

from app.ai.reasoning.belief.state import PlayerBeliefState
from app.ai.reasoning.belief.traits import CognitiveTraits
from app.engine.roles import RoleName as R
from app.engine.state import ChatChannel, DeathCause, GameState

_COUNT = re.compile(
    r"(?:残り?|最大|今|現在|まだ)?([123])(?:狼|[wWｗ])(?:残り?|生存|いる|だ|で|濃厚|っぽ|想定|見て|と見|$)"
)
_CUT = re.compile(
    r"占い(?:師|候補)?(?:を|から|一人|1人|一枚|一匹|一個|一つ|1枚|一人を|は|の)?(?:切|吊|ロラ|決め打|決めう)|(?:指定|吊り先)[:→]?占い"
)


def discussion(s: GameState, pid: str, day: int | None = None) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    calls: dict[str, int] = {}
    for m in s.chat_log:
        if (
            m.channel != ChatChannel.PUBLIC
            or m.author_id == pid
            or m.day != (s.day if day is None else day)
        ):
            continue
        text = unicodedata.normalize("NFKC", "".join(m.content.split()))
        if len(text) > 75 or re.search(
            r">>|[?「」]|明日|昨日|仮に|場合|なら|だったら|と言|って言", text
        ):
            continue
        if "撤回" in text:
            calls.pop(m.author_id, None)
            counts.pop(m.author_id, None)
            continue
        match = _COUNT.search(text)
        if not re.search("ない|なく|反対|やめ", text):
            if match:
                counts[m.author_id] = int(match[1])
            elif re.search(
                r"(?:もう|残り|多分|ほぼ|おそらく|^)LW(?:だ|っぽ|濃厚|確定|$)", text, re.I
            ):
                counts[m.author_id] = 1
        if _CUT.search(text):
            calls[m.author_id] = -1 if re.search("ない|なく|反対|やめ|るな|早い|待", text) else 1
    return counts, sum(calls.values())


def history(s: GameState, b: PlayerBeliefState, t: CognitiveTraits) -> dict[int, float]:
    # Convolve uncertain executions. Even unopposed reports can be fabricated.
    claims = {c.player_id: c.claimed_role for c in s.co_declarations}
    mass = [1.0, 0.0, 0.0]
    for d in s.death_records:
        if d.cause != DeathCause.EXECUTED or d.day >= s.day:
            continue
        # Previous opinions refer to the board BEFORE that execution.
        earlier, _ = discussion(s, b.player_id, d.day)
        if earlier:
            mass = [
                x * exp(0.35 * t.conformity * min(2, list(earlier.values()).count(3 - i)))
                for i, x in enumerate(mass)
            ]
            total = sum(mass)
            mass = [x / total for x in mass]
        p = d.player_id
        odds = -1.65 + 0.18 * min(4, d.day - 1)
        if claims.get(p) == R.SEER:
            odds = 0.25
        if any(
            v.day == d.day and v.voter_id == b.player_id and v.target_id == p
            for v in s.vote_records
        ):
            odds += 0.42 * t.stubbornness
        reports = {
            (v.claimant_id, v.result_type): v.is_werewolf
            for v in s.public_result_claims
            if v.target_id == p and v.result_type in ("seer", "medium")
        }
        for (speaker, kind), black in reports.items():
            trust = b.source_trust.get(speaker, 0) * t.trust_sensitivity
            strength = t.authority_bias if kind == "medium" else t.evidence_weight
            odds += (
                (1 if black else -1)
                * (3.7 if kind == "medium" else 1.15)
                * max(0, min(1.5, strength + trust))
            )
        q = 1 / (1 + exp(-max(-10, min(10, odds))))
        mass = [x * (1 - q) + (mass[i - 1] * q if i else 0) for i, x in enumerate(mass)]
    opinions, _ = discussion(s, b.player_id)
    return {
        3 - i: 0.65 * t.evidence_weight * log(x + 0.05)
        + min(
            2, sum(max(0, 1 + b.source_trust.get(p, 0)) for p, w in opinions.items() if w == 3 - i)
        )
        * (0.95 * t.conformity - 0.45 * t.contrarianism)
        for i, x in enumerate(mass)
    }
