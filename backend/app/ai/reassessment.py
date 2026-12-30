"""Reconsider soft village reads using public evidence and personal history."""

import re
from collections import defaultdict

from app.ai.board_signals import speakers
from app.ai.reasoning.belief.state import PlayerBeliefState
from app.ai.reasoning.belief.traits import CognitiveTraits
from app.ai.reasoning.belief.utility import RoleCertainty
from app.ai.reasoning.facts import PublicFactLedger
from app.engine.roles import RoleName as R
from app.engine.state import ChatChannel, GameState


def persuasion(s: GameState, b: PlayerBeliefState, t: CognitiveTraits) -> dict[str, float]:
    """Check what can be corroborated, counting each speaker only once."""
    calls = speakers(s, b.player_id, revised=True)
    if not calls:
        return {}
    prev = {v.voter_id: v.target_id for v in s.vote_records if v.day == s.day - 1}
    answers: dict[str, set[str]] = {}
    for m in s.chat_log:
        if m.day != s.day or m.author_id == b.player_id or m.channel != ChatChannel.PUBLIC:
            continue
        text = "".join(m.content.split())
        for q in {q for q, _ in calls.values()}:
            if re.fullmatch(
                re.escape(s.players[q].name) + r"(?:さん)?(?:吊り反対|は村目|は吊らない)[。!！]?",
                text,
            ):
                answers.setdefault(q, set()).add(m.author_id)
    scores: dict[str, float] = defaultdict(float)
    for speaker, (p, weight) in calls.items():
        if speaker == p or b.certainty_of(speaker) == RoleCertainty.CONFIRMED:
            continue
        trust = b.source_trust.get(speaker, 0) * t.trust_sensitivity
        # Retaliation is not independent corroboration.
        stake = prev.get(p) == speaker or any(
            v.claimant_id == p and v.target_id == speaker and v.is_werewolf
            for v in s.public_result_claims
        )
        corroboration = sum(
            1 if v.is_werewolf else -0.6
            for v in s.public_result_claims
            if v.target_id == p
            and v.claimant_id != speaker
            and v.result_type == "seer"
            and b.source_trust.get(v.claimant_id, 0) >= 0
        )
        pressure = sum(q == p and voter not in (speaker, b.player_id) for voter, q in prev.items())
        independent = max(-1.0, min(1.0, corroboration + 0.2 * pressure))
        objections = len(answers.get(p, set()) - {speaker, p})
        quality = (
            1
            + 0.4 * trust
            + 0.32 * t.evidence_weight * independent
            - 0.32 * stake
            - 0.25 * min(2, objections)
        )
        if independent <= 0 and trust <= 0 and weight == 1:
            quality *= 0.68
        quality -= 0.16 * t.contrarianism * (independent <= 0)
        authority = 1 + (weight - 1) * t.authority_bias
        scores[p] += max(0.1, min(1.6, quality)) * authority
    return dict(scores)


def review(
    ledger: PublicFactLedger, b: PlayerBeliefState, t: CognitiveTraits, calls: dict[str, float]
) -> tuple[float, str]:
    """Return switching cost and private explanation. Rebuild from facts every time."""
    cost = t.switching_cost
    votes = {
        v.day: v.target_id
        for v in ledger.votes()
        if v.voter_id == b.player_id and v.day < ledger.day
    }
    old = votes.get(ledger.day - 1)
    reports = ledger.public_results()
    claims = {c.player_id: c.claimed_role for c in ledger.co_declarations()}
    fresh = [
        v
        for v in reports
        if v.target_id == old and v.day == ledger.day and b.source_trust.get(v.claimant_id, 0) >= 0
    ]
    white = any(not v.is_werewolf for v in fresh)
    black = any(v.is_werewolf for v in fresh)
    # A medium white on a prior choice undermines related cases built on the same seer.
    misses = {
        v.target_id
        for v in reports
        if v.result_type == "medium"
        and not v.is_werewolf
        and votes.get(ledger.execution_day(v.target_id) or -1) == v.target_id
        and b.source_trust.get(v.claimant_id, 0) >= 0
        and ledger.day - v.day <= 2
    }
    disputed = {
        v.claimant_id
        for v in reports
        if v.result_type == "seer" and v.is_werewolf and v.target_id in misses
    }
    # If yesterday's target was actually executed, reconsider the source
    # immediately rather than waiting until another vote has been cast.
    if not old or not ledger.is_alive(old) or b.certainty_of(old) != RoleCertainty.UNKNOWN:
        if old in misses:
            for source in disputed:
                if (
                    source != b.player_id
                    and ledger.is_alive(source)
                    and b.certainty_of(source) == RoleCertainty.UNKNOWN
                ):
                    b.execution_utility_scores[source] += 0.35 * t.evidence_weight
            return cost, "昨日の投票先に霊白の報告。投票の根拠と判定者の信用を見直す。"
        return cost, ""
    shared = any(
        v.target_id == old and v.claimant_id in disputed and v.is_werewolf for v in reports
    )
    broken = any(
        v.target_id == old
        and not v.is_werewolf
        and v.result_type == "seer"
        and v.claimant_id in ledger.night_death_ids(ledger.day - 1)
        for v in reports
    )
    alternative = max((v for p, v in calls.items() if p != old and p != b.player_id), default=0)
    support = black or calls.get(old, 0) >= 1
    risk = 0.2 * max(0, t.risk_aversion - 1) if len(ledger.alive_ids()) <= 9 else 0
    novelty = t.novelty_preference + max(0, 1 - t.risk_aversion)
    correction = white * t.evidence_weight + broken + shared + 0.25 * min(2, len(misses))
    change = (
        correction * (1 + 0.35 * t.contrarianism)
        + min(1.0, alternative) * 0.45 * t.conformity
        + risk
    )
    if not support:
        # Do not take one's own earlier vote as a second witness.
        stale = 0.25 * novelty + 0.12 * min(2, sum(p == old for p in votes.values()) - 1)
        if claims.get(old) in (R.SEER, R.MEDIUM) and len(ledger.alive_ids()) > 9:
            stale += 0.25
        change += stale
    b.execution_utility_scores[old] -= min(1.8, change * 0.65 / max(0.7, t.stubbornness))
    cost *= max(0.0, 1 - change / max(0.5, t.stubbornness))
    if broken:
        return cost, "白を出した占い候補が夜に死亡。狼の囲いという前提を再検討。"
    if shared:
        return cost, "以前の投票先への霊白と同じ占い候補の黒が食い違う。情報源を再検討。"
    if white:
        return cost, "前の候補に新しい白判定。判定者の信用を含め再検討。"
    if misses:
        return cost, "以前の投票先に霊白の報告。自分の見立てが外れた可能性を検討。"
    return cost, ""
