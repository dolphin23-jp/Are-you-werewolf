"""Rebuild the mutually exclusive fox execution stories for one seat."""

from dataclasses import dataclass
from math import exp, log

from app.ai.fox_discovery import Shift, pressure
from app.ai.reasoning.belief.state import PlayerBeliefState
from app.ai.reasoning.solver.backend import BeliefSolver, Hypothesis, has_role
from app.engine.roles import ROLE_DEFINITIONS, TOTAL_PLAYERS
from app.engine.roles import RoleName as R
from app.engine.state import DeathCause as D
from app.engine.state import GameState


@dataclass(frozen=True)
class Execution:
    day: int
    player_id: str
    weight: float


@dataclass(frozen=True)
class FoxHistory:
    candidates: tuple[Execution, ...] = ()
    overnight: float = 0.0

    @property
    def total(self) -> float:
        return sum(x.weight for x in self.candidates) + self.overnight

    @property
    def survival_adjustment(self) -> float:
        # The archive already includes ordinary executions. Compare against
        # the starting non-wolf fraction among seats eligible for execution.
        # Wolves cannot be the fox and never occupy the scripted victim seat.
        # One neutral observation regularizes early and nearly excluded lines.
        nonwolf = 1 - ROLE_DEFINITIONS[R.WEREWOLF].count / (TOTAL_PLAYERS - 1)
        reference = nonwolf * len(self.candidates) + self.overnight
        return log((1 + reference) / (1 + self.total))

    def posterior(self, surviving: float) -> tuple[Execution, ...]:
        # A fox can only die once. Leave the overnight share unassigned.
        scale = (1 - surviving) / self.total if self.total else 0.0
        return tuple(Execution(x.day, x.player_id, x.weight * scale) for x in self.candidates)


def fox_history(
    state: GameState,
    solver: BeliefSolver,
    belief: PlayerBeliefState,
    dead_world: Hypothesis,
    shifts: tuple[Shift, ...] = (),
) -> FoxHistory:
    """Replay recorded deaths, incorporating later reports and retractions.

    Rebuilding from the public ledger makes joining midgame, refreshing after a
    runoff and observing each day equivalent. No hidden role or night action.
    """
    deaths = {d.player_id: d for d in state.death_records}
    # Counts-only puzzles may not have a full roster in their solver.
    if len(deaths) + len(state.alive_ids()) != len(state.players):
        return FoxHistory()
    executed = sorted((d.day, p) for p, d in deaths.items() if d.cause == D.EXECUTED)
    if not executed:
        return FoxHistory()
    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    reports = state.public_result_claims
    seers = {v.claimant_id for v in reports if v.result_type == "seer"}
    feasible = {p for p in seers if solver.is_possible(has_role(p, R.SEER))}
    candidates = []
    for day, p in executed:
        if not solver.is_possible(dead_world & has_role(p, R.FOX)):
            candidates.append(Execution(day, p, 0.0))
            continue
        # Surviving a genuine divination excludes fox, even if the report
        # was white. Leave room for an absent seer and rival stories.
        checked = {
            v.claimant_id
            for v in reports
            if v.result_type == "seer"
            and v.target_id == p
            and v.claimant_id in feasible
            and (v.referenced_day if v.referenced_day is not None else v.day - 1) < day
        }
        score = 1 - len(checked) / (len(feasible) + 1)
        if claims.get(p) == R.FREEMASON:
            score *= 0.1
        elif p in claims:
            score *= 0.5
        # Medium white rules out only a wolf under that account. Agreement
        # adds limited support. Never multiply repeated claims as new evidence.
        medium = {
            v.claimant_id: v.is_werewolf
            for v in reports
            if v.result_type == "medium" and v.target_id == p and v.day > day and v.claimant_id != p
        }
        if medium and all(medium.values()):
            score *= 0.25
        elif medium and not any(medium.values()):
            score *= 1 + 0.25 * min(len(medium), 2)
        score *= exp(max(-1.0, min(1.0, belief.fox_scores.get(p, 0.0))))
        score *= exp(pressure(shifts, p))
        candidates.append(Execution(day, p, score))
    # A single corpse can conceal a curse. Never redistribute its entire
    # share to executed players. Both overnight causes look identical.
    nights = sum(
        1
        for p, d in deaths.items()
        if d.cause in (D.ATTACKED, D.CURSED) and solver.is_possible(dead_world & has_role(p, R.FOX))
    )
    return FoxHistory(tuple(candidates), 0.25 * nights)
