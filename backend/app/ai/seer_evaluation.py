"""Soft, reversible comparisons for 17A. Also runs offline, without the solver."""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from math import exp, fsum

from app.engine.roles import ROLE_DEFINITIONS
from app.engine.roles import RoleName as R
from app.engine.state import ChatChannel, GameState, PublicResultClaim
from app.engine.state import DeathCause as D


@dataclass(frozen=True)
class Reading:
    verdicts: dict[str, bool]
    credit: float
    reasons: tuple[str, ...]

    @property
    def influence(self) -> float:
        # Discount both colours symmetrically, never invert a distrusted result.
        return 1 + 0.5 * self.credit


def _night(r: PublicResultClaim) -> int:
    return r.referenced_day if r.referenced_day is not None else r.day - 1


def _reasoned(text: str) -> bool:
    # A small bonus for relating a scan to observable behaviour and an
    # interpretation. Length, CO boilerplate and an unlinked result earn none.
    body = re.split(r"[●○〇⚫⚪]|白判定|黒判定", unicodedata.normalize("NFKC", text), maxsplit=1)
    return len(body) == 2 and bool(
        re.search(r"発言|投票|得票|票数|グレラン|吊り|>>?\d+|\d+(?:番|の)", body[1])
        and re.search(r"一貫|矛盾|誘導|ライン|意欲|主張|ぶれ|理由|推理|狐目|狼目|庇", body[1])
    )


def medium_checks(state: GameState) -> dict[str, bool]:
    mediums = {c.player_id for c in state.co_declarations if c.claimed_role == R.MEDIUM}
    if len(mediums) != 1:
        return {}
    executed = {d.player_id for d in state.death_records if d.cause == D.EXECUTED}
    return {
        r.target_id: r.is_werewolf
        for r in state.public_result_claims
        if r.result_type == "medium" and r.claimant_id in mediums and r.target_id in executed
    }


def read_seers(state: GameState) -> dict[str, Reading]:
    alive = set(state.alive_ids())
    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    seers = sorted(p for p in alive if claims.get(p) == R.SEER)
    if len(state.players) != 17 or len(seers) < 2:
        return {}
    reports = {
        (r.claimant_id, r.target_id): r
        for r in state.public_result_claims
        if r.claimant_id in seers and r.result_type == "seer"
    }
    messages = {
        (m.author_id, m.day, m.message_id): m.content
        for m in state.chat_log
        if m.channel == ChatChannel.PUBLIC and m.message_id
    }
    checked = medium_checks(state)
    overnight = {
        d.player_id: d.day for d in state.death_records if d.cause in (D.ATTACKED, D.CURSED)
    }

    def grey_at(night: int) -> set[str]:
        unavailable = {
            d.player_id
            for d in state.death_records
            if d.day < night or (d.day == night and d.cause == D.EXECUTED)
        }
        claimed = {c.player_id for c in state.co_declarations if c.day <= night}
        seen = {v.target_id for v in reports.values() if v.day <= night}
        return set(state.players) - unavailable - claimed - seen

    readings = {}
    for p in seers:
        score = 0.0
        reasons = []
        verdicts = {}
        explained = 0
        for (author, target), r in reports.items():
            if author != p:
                continue
            verdicts[target] = r.is_werewolf
            if target in checked:
                agrees = checked[target] == r.is_werewolf
                score += 0.35 if agrees else -1.0
                if agrees:
                    reasons.append("霊結果と一致")
                else:
                    reasons.insert(0, "霊結果と不一致")
            if r.is_werewolf and target in overnight:
                score -= 1.5
                reasons.insert(0, "黒判定先が夜に死亡")
            if _night(r) <= 0:
                continue
            if _reasoned(messages.get((p, r.day, r.source_message_id), "")):
                explained += 1
            # A dead target alone can be a curse. Only discount a lost
            # cross-check when a rival's earlier white was already public.
            if (
                overnight.get(target) == _night(r)
                and grey_at(_night(r))
                and any(
                    q != p and t == target and not prev.is_werewolf and prev.day <= _night(r)
                    for (q, t), prev in reports.items()
                )
            ):
                score -= 0.5
                reasons.insert(0, "未占いが残る中で対抗の白を追い、占い先が夜に死亡")
        if explained:
            score += 0.3 * min(2, explained)
            reasons.append(f"発言・投票に基づく占い理由が{explained}件")
        readings[p] = Reading(verdicts, max(-1.5, min(1.0, score)), tuple(reasons))
    return readings


@dataclass(frozen=True)
class Comparison:
    # Each column assumes one truthful live claimant. None = absent true seer.
    weights: dict[str | None, float]
    payoffs: dict[str, dict[str | None, float]]
    expected: dict[str, float]

    def preferred(self) -> str | None:
        ranked = sorted(self.expected, key=self.expected.__getitem__, reverse=True)
        if len(ranked) < 2:
            return None
        # A decision must clearly beat both the runner-up and deferring
        # to the seat's normal ranking (neutral baseline).
        if self.expected[ranked[0]] - max(0.0, self.expected[ranked[1]]) < 0.15:
            return None
        return ranked[0]


def compare_executions(
    readings: dict[str, Reading],
    candidates: set[str],
    *,
    possible: Callable[[str | None], bool],
) -> Comparison:
    """Compare the cost of spending a scarce rope under conflicting reports.

    Units are tactical preferences, not win rates. In each story assume
    non-village rivals, value direct wolf removal above a possible madman,
    and charge for losing the true seer's future scans as well as the rope.
    """
    mass: dict[str | None, float] = {p: exp(r.credit) for p, r in readings.items() if possible(p)}
    if possible(None):
        mass[None] = 0.25
    total = fsum(mass.values())
    weights = {p: v / total for p, v in mass.items()}

    def payoff(target: str, genuine: str | None) -> float:
        if target == genuine:
            return -2.0
        result = readings[genuine].verdicts.get(target) if genuine is not None else None
        if result is True:
            return 1.4
        if target in readings:
            return 1.0
        return -1.0 if result is False else -0.35

    rows = {t: {p: payoff(t, p) for p in weights} for t in sorted(candidates)}
    expected = {t: fsum(weights[p] * u for p, u in row.items()) for t, row in rows.items()}
    return Comparison(weights, rows, expected)


def no_spare_rope(state: GameState) -> bool:
    """Offline estimate only when every execution was covered by one medium."""
    checked = medium_checks(state)
    executed = sum(d.cause == D.EXECUTED for d in state.death_records)
    if not checked or len(checked) != executed:
        return False
    wolves = ROLE_DEFINITIONS[R.WEREWOLF].count - sum(checked.values())
    n = len(state.alive_ids())
    threats = wolves + ROLE_DEFINITIONS[R.FOX].count + ROLE_DEFINITIONS[R.MADMAN].count
    return wolves >= 2 and 2 * wolves < n - 2 and (n - 1) // 2 <= threats
