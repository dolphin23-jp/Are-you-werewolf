"""Public night evidence and seat-private endgame comparisons for 17A."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import exp, log1p, prod
from typing import TYPE_CHECKING

from app.ai.execution_plan import Plan
from app.ai.reasoning.solver.backend import BeliefSolver, Hypothesis, RoleCountAmong, has_role
from app.engine.roles import RoleName as R
from app.engine.state import DeathCause as D
from app.engine.state import GameState

if TYPE_CHECKING:
    from app.ai.progression import Outlook
    from app.ai.reasoning.belief.state import PlayerBeliefState


def recent_peace(state: GameState) -> bool:
    night = state.last_resolved_night
    if not night:
        return False
    # Require an observed execution and completed night. A later execution
    # may already have removed either explanation for the peace.
    return any(d.day == night and d.cause == D.EXECUTED for d in state.death_records) and not any(
        d.day > night or (d.day == night and d.cause in (D.ATTACKED, D.CURSED))
        for d in state.death_records
    )


def peace_signal(state: GameState, solver: BeliefSolver) -> float:
    """Log likelihood bonus for a living fox. Never infer a skipped or private attack."""
    if not recent_peace(state):
        return 0.0
    night = state.last_resolved_night
    assert night is not None
    alive = tuple(state.alive_ids())
    # Compare a fox bite with a successful guard. With diffuse targets their
    # hit rates are similar, but a guard also requires a surviving hunter.
    # Public focal points increase the chance the two choices coincide.
    certain = not solver.is_possible(Hypothesis(claims=(RoleCountAmong(alive, R.HUNTER, 0, 0),)))
    survival = 1.0 if certain else (len(alive) - 1) / (len(state.players) - 1)
    focus = {
        c.player_id
        for c in state.co_declarations
        if c.player_id in alive
        and c.day <= night
        and c.claimed_role in (R.FREEMASON, R.SEER, R.MEDIUM)
    }
    # Multiple exposed roles leave fewer unclaimed seats worth biting.
    # The bonus saturates so that fake claims cannot eliminate a fox bite.
    return log1p(1 / (survival * max(1, 3 * min(3, len(focus)))))


def covered_survivors(state: GameState, solver: BeliefSolver) -> dict[str, float]:
    """Marginalise the seats a genuine seer would have cursed already.

    Give one share to each feasible claimant and one to an absent true seer.
    Publishing twice cannot cover the same survivor twice in a single story.
    """
    alive = set(state.alive_ids())
    checked: dict[str, set[str]] = {}
    for r in state.public_result_claims:
        if r.result_type == "seer":
            checked.setdefault(r.claimant_id, set()).add(r.target_id)
    counts: Counter[str] = Counter()
    stories = 1
    for claimant, targets in checked.items():
        if solver.is_possible(has_role(claimant, R.SEER)):
            stories += 1
            counts.update(targets & alive)
    return {p: count / stories for p, count in counts.items()}


def linked_blacks(state: GameState) -> set[str]:
    """A night-dead seer's line backed by an independent medium. Still fallible."""
    executed = {d.player_id for d in state.death_records if d.cause == D.EXECUTED}
    overnight = {d.player_id for d in state.death_records if d.cause in (D.ATTACKED, D.CURSED)}
    reports = state.public_result_claims
    backed = {
        r.claimant_id
        for r in reports
        if r.result_type == "seer"
        and r.is_werewolf
        and r.claimant_id in overnight
        and r.target_id in executed
        and any(
            m.result_type == "medium"
            and m.claimant_id != r.claimant_id
            and m.target_id == r.target_id
            and m.is_werewolf
            for m in reports
        )
    }
    return {
        r.target_id
        for r in reports
        if r.claimant_id in backed
        and r.result_type == "seer"
        and r.is_werewolf
        and r.target_id in executed
        and not any(
            m.result_type == "medium" and m.target_id == r.target_id and not m.is_werewolf
            for m in reports
        )
    }


@dataclass
class BallotRisk:
    # Marginal mass across deals, not conditional on the target being a wolf.
    last_wolf_with_fox: float = 0.0
    parity: float = 0.0
    village_win: float = 0.0
    fox_removed: float = 0.0
    rope_shortage: float = 0.0

    @property
    def value(self) -> float:
        # Immediate wins/losses count fully. A removed fox or a missed
        # rope still leaves another night, so discount both equally.
        return (
            self.village_win
            + 0.7 * self.fox_removed
            - self.last_wolf_with_fox
            - self.parity
            - 0.7 * self.rope_shortage
        )


def _weights(
    state: GameState, belief: PlayerBeliefState, alive: list[str]
) -> tuple[dict[str, float], dict[str, float]]:
    # Only final, completed daytime ballots. Never read pending votes.
    ballots = {(v.day, v.voter_id): v.target_id for v in state.vote_records if v.day < state.day}
    black = linked_blacks(state)
    days = {d.day: d.player_id for d in state.death_records if d.player_id in black}
    latest = {p: t for (day, p), t in ballots.items() if day == state.day - 1}
    counts = Counter(latest.values())
    peace = recent_peace(state)
    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    wolf, fox = {}, {}
    for p in alive:
        # Missing a ballot is not evidence. Repeated avoidance of a likely
        # teammate's execution is more informative than one dissenting vote.
        avoided = sum(
            (day, p) in ballots and ballots[day, p] != target for day, target in days.items()
        )
        suspicion = max(-2.0, min(2.0, belief.public_suspicion_scores.get(p, 0)))
        wolf[p] = exp(suspicion + avoided)
        # A lone side vote and little incoming pressure are weak indicators
        # of independent play and of being a plausible overnight target.
        side = p in latest and counts[latest[p]] == 1 and max(counts.values()) >= 2
        fox[p] = exp(
            max(-1.0, min(1.0, belief.fox_scores.get(p, 0)))
            + (0.8 * side - 0.45 * counts[p] if peace else 0)
        )
        if claims.get(p) == R.FREEMASON:
            wolf[p] *= 0.1
            fox[p] *= 0.1
    return wolf, fox


def compare_risks(
    state: GameState, solver: BeliefSolver, belief: PlayerBeliefState, outlook: Outlook
) -> dict[str, BallotRisk]:
    """Enumerate the role placements that change victory or exhaust the last two ropes."""
    if outlook.ropes != 2 and len(state.alive_ids()) != 3:
        return {}
    if outlook.ropes == 2 and not outlook.fox_weight:
        return {}
    alive = [p for p in state.alive_ids() if p != belief.player_id]
    wolf, fox = _weights(state, belief, alive)
    for p, fraction in outlook.coverage:
        if p in fox:
            fox[p] *= 1 - fraction
    risks = {p: BallotRisk() for p in alive}
    for branch in outlook.scenarios:
        parity = 2 * branch.wolves >= len(alive)
        placements: list[tuple[tuple[str, ...], str | None, float]] = []
        for pack in combinations(alive, branch.wolves):
            h = branch.world
            for p in pack:
                h &= has_role(p, R.WEREWOLF)
            weight = prod(wolf[p] for p in pack)
            # At parity *any* non-wolf execution loses, including the fox.
            if branch.fox and branch.wolves == 1 and not parity:
                for q in alive:
                    if q not in pack and solver.is_possible(h & has_role(q, R.FOX)):
                        # A pivot supports this pair only in worlds
                        # where the speaker can also be a wolf.
                        boost = 0.0
                        for move in outlook.shifts:
                            if move.target != q or move.strength <= boost:
                                continue
                            if move.source in pack or (
                                move.source not in alive
                                and solver.is_possible(
                                    h & has_role(q, R.FOX) & has_role(move.source, R.WEREWOLF)
                                )
                            ):
                                boost = move.strength
                        placements.append((pack, q, weight * fox[q] * exp(boost)))
            elif solver.is_possible(h):
                placements.append((pack, None, weight))
        total = sum(w for _, _, w in placements)
        for pack, target, weight in placements:
            mass = branch.weight * weight / total
            for p, risk in risks.items():
                if p in pack:
                    if branch.wolves > 1:
                        continue
                    if branch.fox:
                        risk.last_wolf_with_fox += mass
                    else:
                        risk.village_win += mass
                elif parity:
                    risk.parity += mass
                elif branch.wolves >= outlook.ropes:
                    risk.rope_shortage += mass
                elif p == target:
                    risk.fox_removed += mass
    return risks


def risk_plan(state: GameState, pid: str, risks: dict[str, BallotRisk]) -> Plan:
    legal = state.votable_ids(pid)
    if not risks or len(legal) < 2:
        return Plan()
    if len(state.alive_ids()) == 3:
        # No further rope to spend. If the fox survives there is no winning
        # execution. Prefer a decisive wolf read in the remaining deals.
        winning = frozenset(p for p in legal if risks[p].village_win >= 0.7)
        if winning:
            return Plan(winning, "最終吊り。狐死亡なら村が勝てるLW候補を狙う。")
        return Plan()
    best = max(risks[p].value for p in legal)
    # Require both a material LW loss and a distinct alternative. Leave
    # close calls to the seat's normal evidence and switching costs.
    choices = frozenset(p for p in legal if risks[p].value >= best - 0.05)
    # A diffuse field of equally plausible foxes gives no reason to force
    # one of them over the seat's ordinary vote.
    if not recent_peace(state) and len(choices) >= len(legal) - 1 and len(legal) > 2:
        return Plan()
    if any(
        risks[p].last_wolf_with_fox >= 0.25 and risks[p].value < best - 0.1 for p in legal
    ) and any(risks[p].fox_removed >= 0.1 for p in choices):
        return Plan(choices, "狐生存時のLW吊り負けと複数狼の飽和を比較し、狐候補を先に狙う。")
    return Plan()
