"""Seat-private, retractable votes and cover hypotheses. Never public certainties."""

from collections import Counter
from dataclasses import dataclass

from app.ai.progression import Outlook
from app.ai.reasoning.belief.state import PlayerBeliefState
from app.ai.reasoning.belief.traits import CognitiveTraits
from app.ai.reasoning.belief.utility import RoleCertainty
from app.ai.reasoning.facts import PublicFactLedger
from app.ai.reasoning.solver.backend import has_role
from app.ai.reasoning.solver.queries import RoleSolver
from app.engine.roles import RoleName as R


@dataclass(frozen=True)
class Link:
    kind: str
    source: str
    day: int
    delta: float


def evaluate(
    ledger: PublicFactLedger,
    b: PlayerBeliefState,
    t: CognitiveTraits,
    o: Outlook,
    solver: RoleSolver,
    calls: dict[str, float],
) -> dict[str, list[Link]]:
    alive = set(ledger.alive_ids())
    links: dict[str, list[Link]] = {}

    def add(p: str, link: Link) -> None:
        if (
            p in alive
            and p != b.player_id
            and b.certainty_of(p) == RoleCertainty.UNKNOWN
            and link.delta
        ):
            age = max(0, ledger.day - link.day)
            decay = min(0.92, 0.5 + 0.2 * t.stubbornness) ** age
            links.setdefault(p, []).append(
                Link(link.kind, link.source, link.day, link.delta * decay)
            )

    claims = {c.player_id: c.claimed_role for c in ledger.co_declarations()}
    results = ledger.public_results()

    # Pair must actually fit at least one branch. A dead partner does not
    # require two wolves still alive; an executed wolf rules out three left.
    def pair_mass(a: str, p: str) -> float:
        if a == p or a == b.player_id or b.certainty_of(a) == RoleCertainty.EXCLUDED:
            return 0
        joint = has_role(a, R.WEREWOLF) & has_role(p, R.WEREWOLF)
        return sum(
            x.weight
            for x in o.scenarios
            if (x.wolves >= 2 if a in alive else x.wolves < 3)
            and solver.is_possible(x.world & joint)
        )

    for r in results:
        a, p = r.claimant_id, r.target_id
        if r.result_type != "seer" or r.is_werewolf or p not in alive or p == b.player_id:
            continue
        if claims.get(a) != R.SEER or (a not in alive and not ledger.was_executed(a)):
            continue
        # Rival claims alone say little about which claimant is lying.
        # Require more than the contest to undo most of a white result.
        contested = sum(role == R.SEER for role in claims.values()) > 1
        challenged = any(v.target_id == a and v.is_werewolf for v in results)
        opposed = any(v.target_id == a and v.day < ledger.day for v in ledger.votes())
        doubt = max(
            0.0,
            min(
                1.0,
                0.25 * contested
                + 0.35 * challenged
                + 0.2 * opposed
                - b.source_trust.get(a, 0) * t.trust_sensitivity,
            ),
        )
        if b.certainty_of(a) == RoleCertainty.CONFIRMED:
            doubt = 1.0
        if doubt:
            strength = (1.35 if r.source_night <= 1 else 0.85) * (
                t.evidence_weight + 0.4 * t.contrarianism
            )
            add(p, Link("cover", a, r.day, doubt * strength * pair_mass(a, p)))

    # Use first-round pressure and final margin separately. A throwaway or
    # late majority vote is weaker clearance than a decisive early vote.
    for day in sorted({v.day for v in ledger.votes() if v.day < ledger.day}):
        votes = ledger.votes_on(day)
        opening = min(x.round for x in votes)
        first = {v.voter_id: v.target_id for v in votes if v.round == opening}
        final = {v.voter_id: v.target_id for v in votes}
        tally = Counter(final.values())
        for voter, p in final.items():
            if voter not in alive or voter == b.player_id:
                continue
            reports = [r for r in results if r.target_id == p and r.result_type == "medium"]
            if reports:
                trust = sum(
                    (1 if r.is_werewolf else -1)
                    * max(0, t.authority_bias + b.source_trust.get(r.claimant_id, 0))
                    for r in reports
                )
            else:
                trust = 0.35 * b.public_suspicion_scores.get(p, 0)
            if b.certainty_of(p) == RoleCertainty.CONFIRMED:
                trust = 1
            if trust <= 0 or b.certainty_of(p) == RoleCertainty.EXCLUDED:
                continue
            if p not in alive and not ledger.was_executed(p):
                continue
            margin = tally[p] - max((n for k, n in tally.items() if k != p), default=0)
            decisive = first.get(voter) == p and 0 < margin <= 2
            risk = 0.0 if decisive else pair_mass(p, voter)
            discount = 0.6 * t.evidence_weight if decisive else 0.18 * t.evidence_weight
            bluff = 0 if decisive else risk * (0.18 + 0.4 * t.contrarianism)
            add(
                voter,
                Link(
                    "bus" if risk and not decisive else "pressure",
                    p,
                    day,
                    min(1.0, trust) * (bluff - discount),
                ),
            )
    for p, strength in calls.items():
        add(p, Link("proposal", p, ledger.day, min(2.2, strength) * (0.28 + 0.55 * t.conformity)))
    return links
