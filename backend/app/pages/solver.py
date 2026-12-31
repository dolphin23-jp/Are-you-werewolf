"""Exact 17A feasibility queries for BeliefEngine, using only the standard library.

A role's domain is a bit set of placements of all copies of that role. E.g.
a wolf placement is one triple, not three independent guesses. Intersect
the domains with the shared rules, then find a disjoint cover of all seats.
No full deals, identities or per-game state are stored in the module caches.
"""

from functools import lru_cache
from itertools import combinations

from app.ai.reasoning.observations import ObservationSet
from app.ai.reasoning.perspectives import Perspective
from app.ai.reasoning.solver.backend import (
    AnyOf,
    Certainty,
    Constraint,
    Hypothesis,
    RoleCountAmong,
    RoleCountIs,
    RoleIs,
    RoleIsNot,
    not_role,
)
from app.ai.reasoning.solver.builder import ConstraintBuilder
from app.ai.reasoning.solver.rules import default_rule_modules
from app.engine.roles import ROLE_DEFINITIONS, TOTAL_PLAYERS, RoleName

_SEATS = range(TOTAL_PLAYERS)
_SIZE = {r: d.count for r, d in ROLE_DEFINITIONS.items()}


@lru_cache
def _placements(size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(combinations(_SEATS, size))


@lru_cache
def _occupied(size: int) -> tuple[int, ...]:
    """For each seat, index every placement containing it."""
    rows = _placements(size)
    masks = [bytearray((len(rows) + 7) // 8) for _ in _SEATS]
    for index, seats in enumerate(rows):
        for seat in seats:
            masks[seat][index // 8] |= 1 << (index % 8)
    return tuple(int.from_bytes(mask, "little") for mask in masks)


@lru_cache(maxsize=512)
def _among(size: int, group: frozenset[int], low: int, high: int) -> int:
    return sum(
        1 << i
        for i, seats in enumerate(_placements(size))
        if low <= len(group.intersection(seats)) <= high
    )


_Domains = dict[RoleName, int]
_Clause = dict[RoleName, int]


def _cover(domains: _Domains, clauses: list[_Clause]) -> bool:
    # Resolve cross-role alternatives (e.g. claimant isn't the seer OR
    # survivor isn't the fox). Most are already satisfied or unit clauses.
    for i, clause in enumerate(clauses):
        if any(domains[r] & ~mask == 0 for r, mask in clause.items()):
            continue
        for r, mask in clause.items():
            remaining = domains[r] & mask
            if remaining and _cover({**domains, r: remaining}, clauses[i + 1 :]):
                return True
            # The failed branch already covered every placement satisfying
            # this alternative. Don't revisit them under another alternative.
            domains[r] &= ~mask
        return False
    return not domains or _disjoint(domains)


def _disjoint(domains: _Domains) -> bool:
    role = min(domains, key=lambda r: domains[r].bit_count())
    options = domains[role]
    if not options or len(domains) == 1:
        return bool(options)
    while options:
        bit = options & -options
        options ^= bit
        seats = _placements(_SIZE[role])[bit.bit_length() - 1]
        rest = {}
        for other, mask in domains.items():
            if role == other:
                continue
            occupied = _occupied(_SIZE[other])
            for seat in seats:
                mask &= ~occupied[seat]
            if not mask:
                break
            rest[other] = mask
        else:
            if _disjoint(rest):
                return True
    return False


class BrowserSolver:
    """Only the queries used by the shared belief, progression and ballot code."""

    def __init__(self, observations: ObservationSet, perspective: Perspective):
        self._index = {p: i for i, p in enumerate(observations.player_ids)}
        if len(self._index) != TOTAL_PLAYERS:
            raise ValueError("BrowserSolver requires a complete 17A table")
        builder = ConstraintBuilder()
        for rule in default_rule_modules():
            rule.add_hard_constraints(builder, perspective, observations)
        self._domains = {r: (1 << len(_placements(n))) - 1 for r, n in _SIZE.items()}
        self._clauses: list[_Clause] = []
        self._restricted: set[RoleName] = set()
        self._cache: dict[Hypothesis, bool] = {}
        for item in builder.constraints:
            self._apply(self._domains, item.constraint, self._clauses, self._restricted)

    def _apply(
        self, domains: _Domains, c: Constraint, clauses: list[_Clause], restricted: set[RoleName]
    ) -> None:
        if isinstance(c, (RoleIs, RoleIsNot)):
            seat = self._index[c.player_id]
            if isinstance(c, RoleIs):
                for r, n in _SIZE.items():
                    mask = _occupied(n)[seat]
                    domains[r] &= mask if r == c.role else ~mask
            else:
                restricted.add(c.role)
                domains[c.role] &= ~_occupied(_SIZE[c.role])[seat]
        elif isinstance(c, RoleCountAmong):
            restricted.add(c.role)
            n = _SIZE[c.role]
            group = frozenset(self._index[p] for p in c.player_ids)
            domains[c.role] &= _among(n, group, c.at_least, n if c.at_most is None else c.at_most)
        elif isinstance(c, RoleCountIs):
            if _SIZE[c.role] != c.count:
                domains[c.role] = 0
        elif isinstance(c, AnyOf):
            clause: _Clause = {}
            for term in c.options:
                if not isinstance(term, (RoleIs, RoleIsNot)):
                    raise TypeError(f"Unsupported browser alternative {term!r}")
                r = term.role
                mask = _occupied(_SIZE[r])[self._index[term.player_id]]
                clause[r] = clause.get(r, 0) | (mask if isinstance(term, RoleIs) else ~mask)
            restricted.update(clause)
            if len(clause) == 1:
                role, allowed = clause.popitem()
                domains[role] &= allowed
            else:
                clauses.append(clause)
        else:
            raise TypeError(f"Unsupported browser constraint {c!r}")

    def is_possible(self, query: Hypothesis) -> bool:
        if query.excluded:
            raise ValueError("Use RoleIsNot for browser exclusions")
        if query not in self._cache:
            domains = self._domains.copy()
            clauses = self._clauses.copy()
            restricted = self._restricted.copy()
            for c in query.claims:
                self._apply(domains, c, clauses, restricted)
            # Positive facts already reserve those seats in every other domain.
            # The unfilled copies of unrestricted roles can take any spare seats.
            active = {r: mask for r, mask in domains.items() if r in restricted}
            self._cache[query] = all(domains.values()) and _cover(active, clauses)
        return self._cache[query]

    def assess(self, query: Hypothesis) -> Certainty:
        if len(query.claims) != 1 or not isinstance(query.claims[0], RoleIs):
            raise ValueError("Expected a single role query")
        claim = query.claims[0]
        if not self.is_possible(query):
            return Certainty.IMPOSSIBLE
        if self.is_possible(not_role(claim.player_id, claim.role)):
            return Certainty.POSSIBLE
        return Certainty.CERTAIN
