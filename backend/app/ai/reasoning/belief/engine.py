"""Per-seat belief updates, derived from public facts and the solver.

One engine per AI, never shared: seventeen players who all reach the same
conclusion from the same evidence are one player wearing seventeen hats. Each
engine holds its own evidence set, its own trust graph and its own conclusion.

Two layers, kept apart:

* The solver's verdicts are *hard*. A seat the rules have excluded stays
  excluded, and nothing downstream -- weighting, personality (PR8), a persuasive
  argument -- may reorder it.
* Everything else is soft evidence with a weight, and every point of a
  suspicion score traces back to a named `EvidenceRecord`. Retract the record
  and the score moves; that is what makes "I accept I misremembered your vote,
  but I still think you're the wolf for the same reason" impossible to express.

No LLM is called here, and nothing reads a free-text memo. The inputs are the
ledger, the solver and explicit corrections.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from app.ai.execution_plan import Plan, verification_plan, village_plan
from app.ai.fox_risk import BallotRisk, compare_risks, risk_plan
from app.ai.reasoning.belief.corrections import (
    CorrectionStatus,
    CorrectionVerdict,
    FactCorrection,
    claim_fact_id,
    verify,
    vote_fact_id,
)
from app.ai.reasoning.belief.ranking import RankedView, rank_hypotheses
from app.ai.reasoning.belief.state import (
    CONFIDENCE_SPREAD,
    HARD_EXCLUDED_SCORE,
    EvidenceOrigin,
    EvidenceRecord,
    EvidenceVisibility,
    OriginKind,
    PlayerBeliefState,
    RankedHypothesis,
    is_hard,
)
from app.ai.reasoning.belief.traits import CognitiveTraits
from app.ai.reasoning.belief.utility import (
    RoleCertainty,
    UtilityInputs,
    attack_utility,
    divine_utility,
    execution_utility,
    guard_utility,
)
from app.ai.reasoning.facts import MEDIUM_RESULT, PublicFactLedger, PublicResultFact
from app.ai.reasoning.observations import ObservationSet, PublicVerdict
from app.ai.reasoning.perspectives import Perspective
from app.ai.reasoning.solver.backend import BeliefSolver, Certainty, Hypothesis, has_role, not_role
from app.ai.reasoning.timeline import find_timeline_conflicts
from app.ai.seer_evaluation import Reading, read_seers
from app.engine.roles import ROLE_DEFINITIONS, RoleName, Team
from app.engine.state import GameState

if TYPE_CHECKING:
    from app.ai.ballot_links import Link
    from app.ai.progression import Outlook

# Default soft weights. Collected here rather than scattered through the
# derivation so the whole scale can be read -- and later tuned -- in one place.
PUBLISHED_BLACK_WEIGHT = 1.2
PUBLISHED_WHITE_WEIGHT = -1.0
CONTESTED_CLAIM_WEIGHT = 0.6
VOTED_FOR_CLEARED_WEIGHT = 0.4
VOTED_FOR_WOLF_WEIGHT = -0.3
MAJORITY_PRESSURE_WEIGHT = 0.8
TIMELINE_CONFLICT_WEIGHT = 0.9
TRUST_STEP = 0.5

# How far the claimant's standing may move the force of their verdict. A result
# from someone the seat has caught out before should not land like one from a
# claimant nobody has faulted -- but the sign never flips, because "I distrust
# you" is not evidence that the opposite of what you said is true.
RESULT_TRUST_SCALE = 0.35
MIN_RESULT_TRUST_FACTOR = 0.25
MAX_RESULT_TRUST_FACTOR = 1.75

_WOLF_CATEGORIES = frozenset(
    {
        "published_black",
        "published_white",
        "contested_claim",
        "voted_for_cleared",
        "voted_for_wolf",
        "misremembered_vote",
        "majority_pressure",
        "accusation",
        "timeline_conflict",
    }
)


def result_fact_id(
    claimant_id: str, result_type: str, target_id: str, is_werewolf: bool
) -> str:
    """Identity of one published verdict, colour included.

    The colour is part of the identity so a correction from black to white is a
    *different* fact rather than the same fact with a new value -- which is what
    lets the old reason be retired instead of quietly re-pointed.
    """
    colour = "black" if is_werewolf else "white"
    return f"result:{claimant_id}:{result_type}:{target_id}:{colour}"


def contest_fact_id(role: RoleName, claimants: Sequence[str]) -> str:
    """Identity of one contested role, naming everyone currently in it.

    "Two people claim seer" stops being true the moment one withdraws, so the
    fact is the whole set. Keyed on the individual claim instead, the surviving
    claimant would keep a contested-CO mark with nobody left to contest.
    """
    return f"contest:{role.value}:{'|'.join(sorted(claimants))}"


def _contests(ledger: PublicFactLedger) -> dict[RoleName, list[str]]:
    """Roles claimed by more seats than the composition holds.

    Measured against the role's seat count, not against "more than one": the
    village has two freemasons, so a confirmed pair is the expected shape, not
    a contest. Treating it as one is what had every villager at a live table
    repeating "one of the two freemasons is fake" until a real one was hanged.
    """
    by_role: dict[RoleName, list[str]] = {}
    for claim in ledger.co_declarations():
        by_role.setdefault(claim.claimed_role, []).append(claim.player_id)
    return {
        role: names
        for role, names in by_role.items()
        if len(names) > ROLE_DEFINITIONS[role].count
    }


@dataclass(frozen=True)
class CorrectionOutcome:
    """What a correction actually did to one seat's beliefs."""

    verdict: CorrectionVerdict
    invalidated_evidence_ids: tuple[str, ...] = ()
    changed_subjects: tuple[str, ...] = ()
    seat_id: str = ""
    correction_id: str = ""
    belief_delta: float = 0.0

    @property
    def changed_anything(self) -> bool:
        return bool(self.invalidated_evidence_ids)


class BeliefEngine:
    """One AI seat's beliefs. Construct one per player; never share them."""

    def __init__(
        self,
        player_id: str,
        perspective: Perspective,
        traits: CognitiveTraits | None = None,
    ) -> None:
        self.state = PlayerBeliefState(
            player_id=player_id, perspective_id=perspective.perspective_id
        )
        self.verification = Plan()
        self.fox_risk: dict[str, BallotRisk] = {}
        self.plan = Plan()
        self._readings: dict[str, Reading] = {}
        self.review_note = ""
        self._seen:dict[str,int]={}
        self.links: dict[str, list[Link]] = {}
        self.link_context: tuple[Outlook, BeliefSolver, dict[str, float]] | None = None
        self._perspective = perspective
        # Traits scale soft evidence only. Nothing here can move a hard verdict.
        self.traits = traits or CognitiveTraits()
        self._switch_cost = self.traits.switching_cost
        self._evidence: dict[str, EvidenceRecord] = {}
        self._hard: dict[str, Certainty] = {}
        # What the table can settle without any seat's private knowledge.
        self._public_hard: dict[str, Certainty] = {}
        self._ranked: tuple[RankedView, ...] = ()
        # Filled from the perspective, never from the observations directly.
        self._self_role: RoleName | None = None
        self._ally_ids: frozenset[str] = frozenset()
        self._already_divined: frozenset[str] = frozenset()
        self._claimed_roles: dict[str, RoleName] = {}
        self._alive_ids: frozenset[str] = frozenset()

    @property
    def ranked_views(self) -> tuple[RankedView, ...]:
        """Hypotheses in bands (本線 / 有力対抗 / …), never as percentages."""
        return self._ranked

    # -- evidence --

    @property
    def evidence(self) -> tuple[EvidenceRecord, ...]:
        return tuple(self._evidence.values())

    def active_evidence(self) -> tuple[EvidenceRecord, ...]:
        return tuple(record for record in self._evidence.values() if record.active)

    def public_argument_evidence_for(
        self, subject_id: str | None = None
    ) -> tuple[EvidenceRecord, ...]:
        """Only reasons safe to put into speech; private certainty stays usable internally.

        Public-facing code reads evidence through here and never through
        `active_evidence()`, which includes what only this seat can know.
        """
        return tuple(
            record
            for record in self.active_evidence()
            if record.visibility is EvidenceVisibility.PUBLIC_ARGUMENT
            and (subject_id is None or record.subject_id == subject_id)
        )

    def add_evidence(self, record: EvidenceRecord) -> EvidenceRecord:
        """Register a reason. Re-adding an id keeps the first, so re-observing
        the same public fact does not double its weight."""
        existing = self._evidence.get(record.evidence_id)
        if existing is None or not existing.active:
            self._evidence[record.evidence_id] = record
        elif existing.weight != record.weight or existing.visibility != record.visibility:
            # Same reason, but its force or its audience moved: a conclusion
            # that was private can become one the table reaches as well.
            self._evidence[record.evidence_id] = replace(
                existing, weight=record.weight, visibility=record.visibility
            )
        return self._evidence[record.evidence_id]

    def invalidate_source_facts(
        self, source_ids: Sequence[str], reason: str = ""
    ) -> tuple[str, ...]:
        """Retract every reason that rests on any of these facts."""
        retracted: list[str] = []
        for evidence_id, record in self._evidence.items():
            if not record.active:
                continue
            if any(source in record.source_event_ids for source in source_ids):
                self._evidence[evidence_id] = record.deactivated(reason)
                retracted.append(evidence_id)
        return tuple(retracted)

    # -- observation --

    def observe(
        self,
        ledger: PublicFactLedger,
        solver: BeliefSolver | None = None,
        observations: ObservationSet | None = None,
        public_certainties: Mapping[str, Certainty] | None = None,
        *,
        board: GameState | None = None,
    ) -> None:
        """Derive evidence from the public record and recompute.

        Only public facts, this seat's own private knowledge and solver verdicts
        are read. Free-text memos are not re-parsed on every update -- they are
        opinion, and opinion is not a source of evidence.

        `public_certainties` is what the *table* can settle on its own. It is how
        a reason built on this seat's private certainty is told apart from one
        anybody could argue, and with none supplied every such reason is treated
        as private: the safe direction for something that may reach a speech.
        """
        self._public_hard = dict(public_certainties or {})
        if observations is not None:
            self._absorb_private_knowledge(observations)
        # Before deriving anything new: drop what the record no longer contains.
        # Retractions and corrections happen mid-game, and a reason that outlives
        # its fact is the same failure as a misremembered vote, only quieter.
        self.synchronise_public_facts(ledger, observations)
        self._readings = read_seers(board) if board is not None else {}
        self._derive_verdict_evidence(ledger, observations)
        self._derive_claim_evidence(ledger)
        self._derive_majority_pressure(ledger)
        if observations is not None:
            self._derive_timeline_evidence(observations)
        if solver is not None:
            self._derive_solver_facts(ledger, solver)
            self._derive_vote_evidence(ledger)
        self.fox_risk = {}
        self.link_context = None
        self.verification = Plan()
        self.plan = Plan()
        self.recompute(ledger, board=board, solver=solver)

    def synchronise_public_facts(
        self, ledger: PublicFactLedger, observations: ObservationSet | None = None
    ) -> tuple[str, ...]:
        """Retract every reason whose public fact has left the record.

        A verdict that was corrected, or a CO that was withdrawn, is gone from
        the ledger's derivations but the evidence built on it is still sitting in
        this engine. Without this step an AI keeps citing a black that the
        claimant has publicly replaced -- which is precisely the "continues to
        depend on a corrected false fact" failure.

        Only kinds this call can actually re-check are considered. A timeline
        conflict is verified against `observations`, so with none supplied that
        kind is left alone rather than retracted on no evidence.
        """
        checkable = {OriginKind.PUBLIC_RESULT, OriginKind.PUBLIC_CLAIM}
        live = self._live_public_fact_ids(ledger)
        if observations is not None:
            checkable.add(OriginKind.TIMELINE)
            live |= {
                conflict.conflict_id
                for conflict in find_timeline_conflicts(observations)
            }
        retracted: list[str] = []
        for evidence_id, record in self._evidence.items():
            origin = record.origin
            if not record.active or origin is None or origin.kind not in checkable:
                continue
            if origin.fact_id in live:
                continue
            self._evidence[evidence_id] = record.deactivated("公開記録から消えたため")
            retracted.append(evidence_id)
        return tuple(retracted)

    def _live_public_fact_ids(self, ledger: PublicFactLedger) -> set[str]:
        ids = {
            result_fact_id(
                result.claimant_id,
                result.result_type,
                result.target_id,
                result.is_werewolf,
            )
            for result in ledger.public_results()
        }
        ids |= {
            contest_fact_id(role, claimants)
            for role, claimants in _contests(ledger).items()
        }
        return ids

    def _absorb_private_knowledge(self, observations: ObservationSet) -> None:
        """Read this seat's own cards and ability results, through the perspective.

        The perspective is the gate: asking it rather than the observations is
        what stops a villager's engine from quietly picking up the seer's
        unpublished black.
        """
        known = self._perspective.known_roles(observations)
        self._self_role = known.get(self.state.player_id)
        self._ally_ids = frozenset(
            pid for pid in known if pid != self.state.player_id
        )
        self._already_divined = frozenset(
            result.target_id
            for result in self._perspective.known_divine_results(observations)
        )
        self._alive_ids = frozenset(
            pid for pid, alive in observations.alive.items() if alive
        )

    def _derive_verdict_evidence(
        self, ledger: PublicFactLedger, observations: ObservationSet | None = None
    ) -> None:
        """One reason per published verdict, dated as the projection dates it.

        The ledger's standing version of a verdict said again on a later day,
        without a night, carries that later day; read as is, the explanation
        says it was published today about last night. `observations` dates it
        by the statement it repeats (`ObservationSet.verdicts`), so it is read
        from there whenever it is supplied. The evidence id is keyed on the
        verdict alone, so an engine that already read the original keeps its
        record either way; only a fresh engine depended on this.
        """
        verdicts: Sequence[PublicVerdict | PublicResultFact] = (
            observations.verdicts if observations is not None else ledger.public_results()
        )
        for result in verdicts:
            ability = "霊媒" if result.result_type == MEDIUM_RESULT else "占い"
            colour = "黒" if result.is_werewolf else "白"
            base = (
                PUBLISHED_BLACK_WEIGHT if result.is_werewolf else PUBLISHED_WHITE_WEIGHT
            )
            weight = base * self._claimant_weight_factor(result.claimant_id)
            if result.result_type == "seer" and result.claimant_id in self._readings:
                weight *= self._readings[result.claimant_id].influence
            record = EvidenceRecord(
                evidence_id=(
                    f"verdict:{result.claimant_id}:{result.result_type}:"
                    f"{result.target_id}:{colour}"
                ),
                subject_id=result.target_id,
                category="published_black" if result.is_werewolf else "published_white",
                source_event_ids=(result.source_message_id or result.target_id,),
                weight=weight,
                explanation=(
                    f"{result.day}日目、{result.claimant_id}の{ability}判定で"
                    f"{result.target_id}は{colour}と公開された"
                    f"（対象の夜: {result.source_night}日目）。"
                ),
                origin=EvidenceOrigin(
                    kind=OriginKind.PUBLIC_RESULT,
                    fact_id=result_fact_id(
                        result.claimant_id,
                        result.result_type,
                        result.target_id,
                        result.is_werewolf,
                    ),
                ),
            )
            existing = self.add_evidence(record)
            # Trust moves during the game, so the same verdict is re-weighed
            # rather than frozen at whatever the claimant's standing was the
            # first time it was read.
            if existing.active and existing.weight != weight:
                self._evidence[existing.evidence_id] = existing.reweighed(weight)

    def _claimant_weight_factor(self, claimant_id: str) -> float:
        """How much this seat lets the claimant's standing move their verdict.

        Bounded on both sides and never through zero: distrust reduces the force
        of a claim, it does not turn a published black into an argument for
        innocence.
        """
        trust = self.state.source_trust.get(claimant_id, 0.0)
        factor = 1.0 + RESULT_TRUST_SCALE * trust
        return max(MIN_RESULT_TRUST_FACTOR, min(MAX_RESULT_TRUST_FACTOR, factor))

    def _derive_timeline_evidence(self, observations: ObservationSet) -> None:
        """A published account that does not fit the public calendar.

        Soft, deliberately: a real seer can misremember which night, and a wolf
        can invent a schedule that adds up. This raises suspicion of the
        *claimant*, never of the player they named.
        """
        for conflict in find_timeline_conflicts(observations):
            self.add_evidence(
                EvidenceRecord(
                    evidence_id=conflict.conflict_id,
                    subject_id=conflict.claimant_id,
                    category="timeline_conflict",
                    source_event_ids=conflict.source_message_ids
                    or (conflict.conflict_id,),
                    weight=TIMELINE_CONFLICT_WEIGHT,
                    explanation=conflict.explanation,
                    origin=EvidenceOrigin(
                        kind=OriginKind.TIMELINE, fact_id=conflict.conflict_id
                    ),
                )
            )

    def _derive_claim_evidence(self, ledger: PublicFactLedger) -> None:
        for role, claimants in _contests(ledger).items():
            contest = contest_fact_id(role, claimants)
            for player_id in claimants:
                self.add_evidence(
                    EvidenceRecord(
                        # The contest is part of the identity, not just the
                        # claimant: when one of two seer claims is withdrawn the
                        # other is no longer contested, and the old reason has to
                        # be a *different* fact so it can be retired.
                        evidence_id=f"{contest}:{player_id}",
                        subject_id=player_id,
                        category="contested_claim",
                        source_event_ids=(claim_fact_id(player_id, role),),
                        weight=CONTESTED_CLAIM_WEIGHT,
                        explanation=(
                            f"{role.value}COが{len(claimants)}人おり、"
                            f"{player_id}はそのうちの1人。少なくとも"
                            f"{len(claimants) - ROLE_DEFINITIONS[role].count}人は偽。"
                        ),
                        origin=EvidenceOrigin(
                            kind=OriginKind.PUBLIC_CLAIM, fact_id=contest
                        ),
                    )
                )

    def _derive_majority_pressure(self, ledger: PublicFactLedger) -> None:
        """Where the table's votes actually landed.

        Only a conformist is moved much by this, and a sceptic barely at all --
        which is the difference between a table that converges because it agrees
        and one that converges because everyone is watching everyone else.
        """
        days = sorted({vote.day for vote in ledger.votes()})
        if not days:
            return
        latest = days[-1]
        counts: dict[str, int] = {}
        for vote in ledger.votes_on(latest):
            counts[vote.target_id] = counts.get(vote.target_id, 0) + 1
        if not counts:
            return
        leader = max(sorted(counts), key=lambda pid: counts[pid])
        self.add_evidence(
            EvidenceRecord(
                evidence_id=f"majority:{latest}:{leader}",
                subject_id=leader,
                category="majority_pressure",
                source_event_ids=tuple(
                    vote_fact_id(vote.voter_id, vote.day, vote.round, vote.target_id)
                    for vote in ledger.votes_on(latest)
                    if vote.target_id == leader
                ),
                weight=MAJORITY_PRESSURE_WEIGHT,
                explanation=(
                    f"{latest}日目の投票は{leader}へ{counts[leader]}票集まった。"
                ),
                origin=EvidenceOrigin(
                    kind=OriginKind.VOTE, fact_id=f"majority:{latest}:{leader}"
                ),
            )
        )

    def _visibility_of(self, target_id: str, certainty: Certainty) -> EvidenceVisibility:
        """Whether a conclusion about `target_id` is one the table could reach too.

        The seat's certainty comes from its own solver, which may know things
        nobody else does: a seer's unpublished black, or a wolf's knowledge of
        exactly which three seats are wolves -- and therefore that every other
        seat is not. Reasoning from that is fine. Saying "p2 voted for a
        confirmed wolf" out loud is not, when only this seat can confirm it.
        """
        if self._public_hard.get(target_id) is certainty:
            return EvidenceVisibility.PUBLIC_ARGUMENT
        if self._self_role is RoleName.WEREWOLF:
            return EvidenceVisibility.TEAM_PRIVATE
        return EvidenceVisibility.PRIVATE_REASONING

    def _derive_vote_evidence(self, ledger: PublicFactLedger) -> None:
        """Who someone voted for, read against what the solver has since settled."""
        for vote in ledger.votes():
            certainty = self._hard.get(vote.target_id)
            if certainty is Certainty.IMPOSSIBLE:
                self.add_evidence(
                    EvidenceRecord(
                        evidence_id=f"vote_cleared:{vote.voter_id}:{vote.day}:{vote.round}",
                        subject_id=vote.voter_id,
                        category="voted_for_cleared",
                        visibility=self._visibility_of(vote.target_id, certainty),
                        source_event_ids=(
                            vote_fact_id(
                                vote.voter_id, vote.day, vote.round, vote.target_id
                            ),
                        ),
                        weight=VOTED_FOR_CLEARED_WEIGHT,
                        explanation=(
                            f"{vote.day}日目、{vote.voter_id}は人狼ではないと確定した"
                            f"{vote.target_id}へ投票した。"
                        ),
                        origin=EvidenceOrigin(
                            kind=OriginKind.VOTE,
                            fact_id=vote_fact_id(
                                vote.voter_id, vote.day, vote.round, vote.target_id
                            ),
                        ),
                    )
                )
            elif certainty is Certainty.CERTAIN:
                self.add_evidence(
                    EvidenceRecord(
                        evidence_id=f"vote_wolf:{vote.voter_id}:{vote.day}:{vote.round}",
                        subject_id=vote.voter_id,
                        category="voted_for_wolf",
                        visibility=self._visibility_of(vote.target_id, certainty),
                        source_event_ids=(
                            vote_fact_id(
                                vote.voter_id, vote.day, vote.round, vote.target_id
                            ),
                        ),
                        weight=VOTED_FOR_WOLF_WEIGHT,
                        explanation=(
                            f"{vote.day}日目、{vote.voter_id}は人狼確定の"
                            f"{vote.target_id}へ投票した。"
                        ),
                        origin=EvidenceOrigin(
                            kind=OriginKind.VOTE,
                            fact_id=vote_fact_id(
                                vote.voter_id, vote.day, vote.round, vote.target_id
                            ),
                        ),
                    )
                )

    def _derive_solver_facts(self, ledger: PublicFactLedger, solver: BeliefSolver) -> None:
        """Hard verdicts, recorded outside the soft scale."""
        self._hard = {}
        for player_id in ledger.known_player_ids():
            self._hard[player_id] = solver.assess(has_role(player_id, RoleName.WEREWOLF))

    # -- corrections --

    def apply_correction(
        self, correction: FactCorrection, ledger: PublicFactLedger
    ) -> CorrectionOutcome:
        """Check a claimed correction against the record, then act on it.

        A confirmed correction retracts the evidence that rested on the wrong
        fact and credits whoever caught it. A refuted one costs them credit. An
        unverifiable one does neither -- silence is better than guessing.
        """
        verdict = verify(correction, ledger)
        if verdict.status is CorrectionStatus.REFUTED:
            self._adjust_trust(
                correction.source_player_id, -TRUST_STEP * self.traits.trust_sensitivity
            )
            self.recompute(ledger)
            return CorrectionOutcome(verdict=verdict)
        if verdict.status is CorrectionStatus.UNVERIFIABLE:
            return CorrectionOutcome(verdict=verdict)

        retracted = self.invalidate_source_facts(
            verdict.invalidated_source_ids, reason=verdict.detail
        )
        self._adjust_trust(
            correction.source_player_id, TRUST_STEP * self.traits.trust_sensitivity
        )
        subjects = tuple(
            sorted(
                {
                    subject
                    for evidence_id in retracted
                    if (subject := self._evidence[evidence_id].subject_id) is not None
                }
            )
        )
        self.recompute(ledger)
        return CorrectionOutcome(
            verdict=verdict, invalidated_evidence_ids=retracted, changed_subjects=subjects
        )

    def _adjust_trust(self, player_id: str, delta: float) -> None:
        self.state.source_trust[player_id] = self.state.source_trust.get(player_id, 0.0) + delta

    # -- recomputation --

    def recompute_public(self, state: object) -> None:
        """Convenience for callers holding a `GameState` rather than a ledger."""
        self.recompute(PublicFactLedger(state))  # type: ignore[arg-type]

    def recompute(
        self,
        ledger: PublicFactLedger,
        *,
        board: GameState | None = None,
        solver: BeliefSolver | None = None,
    ) -> None:
        """Rebuild every score from the evidence that is still active.

        Rebuilt, not adjusted: an incremental update can leave a score carrying
        the ghost of a retracted argument, and the whole point here is that it
        cannot.
        """
        personal = self.link_context is not None or (
            board is not None
            and len(board.players) == 17
            and self._utility_inputs(ledger).actor_team == Team.VILLAGE
        )
        wolf_scores: dict[str, float] = {}
        fox_scores: dict[str, float] = {}
        links: dict[str, list[str]] = {}
        for record in sorted(self.active_evidence(), key=lambda item: item.evidence_id):
            if record.subject_id is None:
                continue
            weight = record.weight * self.traits.scale_for(record.category)
            if personal and record.category in {
                "accusation",
                "majority_pressure",
                "contested_claim",
                "published_black",
                "published_white",
            }:
                since = self._seen.setdefault(record.evidence_id, ledger.day)
                age = max(0, ledger.day - since)
                # Preserve continuing contradictions and hard solver knowledge.
                floor = 0.45 if record.category.startswith("published") else 0.1
                weight *= max(floor, min(0.90, 0.45 + 0.19 * self.traits.stubbornness) ** age)
            if record.category in _WOLF_CATEGORIES:
                wolf_scores[record.subject_id] = wolf_scores.get(record.subject_id, 0.0) + weight
            elif record.category.startswith("fox"):
                fox_scores[record.subject_id] = fox_scores.get(record.subject_id, 0.0) + weight
            links.setdefault(record.subject_id, []).append(record.evidence_id)

        # Hard verdicts stay out of the public suspicion scale entirely. They
        # are knowledge, not an argument, and each faction wants a different
        # thing done about them.
        certainties: dict[str, RoleCertainty] = {}
        for player_id in ledger.known_player_ids():
            wolf_scores.setdefault(player_id, 0.0)
            certainty = self._hard.get(player_id)
            if certainty is Certainty.CERTAIN:
                certainties[player_id] = RoleCertainty.CONFIRMED
            elif certainty is Certainty.IMPOSSIBLE:
                certainties[player_id] = RoleCertainty.EXCLUDED
            else:
                certainties[player_id] = RoleCertainty.UNKNOWN

        self.state.public_suspicion_scores = wolf_scores
        self.state.private_role_certainties = certainties
        self.state.fox_scores = fox_scores
        self.state.evidence_links = links
        self.state.claim_trust = self._claim_trust(ledger)
        self._claimed_roles = {
            claim.player_id: claim.claimed_role for claim in ledger.co_declarations()
        }
        if not self._alive_ids:
            self._alive_ids = frozenset(ledger.alive_ids())
        self._recompute_utilities(ledger, personal)
        if (
            board is not None
            and solver is not None
            and len(board.players) == 17
            and self._utility_inputs(ledger).actor_team == Team.VILLAGE
            and ledger.is_alive(self.state.player_id)
        ):
            from app.ai.progression import estimate, seer_cut
            from app.ai.reassessment import persuasion

            outlook = estimate(board, solver, self.state, self.traits)
            if outlook and self._self_role is not None:
                self.verification = verification_plan(board, self.state.player_id, self._self_role)
                can_compare = (
                    outlook.wolves >= 2
                    and 2 * outlook.wolves < len(self._alive_ids) - 2
                    and not board.runoff_candidates
                    and not any(
                        certainties.get(p) == RoleCertainty.CONFIRMED for p in self._alive_ids
                    )
                )
                # A spare rope in the leading deal can disappear in another
                # feasible deal. Honour the same cut timing used by guidance.
                cut = Plan()
                if can_compare and outlook.worst <= 0 and self._readings:
                    cut = seer_cut(
                        board, self.state.player_id, solver, self.state, self.traits, outlook
                    )

                def feasible(p: str | None) -> bool:
                    world = Hypothesis()
                    if p is None:
                        for claimant in self._readings:
                            world &= not_role(claimant, RoleName.SEER)
                    else:
                        world &= has_role(p, RoleName.SEER)
                        for target, black in self._readings[p].verdicts.items():
                            world &= (has_role if black else not_role)(target, RoleName.WEREWOLF)
                    return solver.is_possible(world)

                self.plan = village_plan(
                    board,
                    self.state.player_id,
                    self._self_role,
                    known_wolves=frozenset(
                        p for p, c in certainties.items() if c == RoleCertainty.CONFIRMED
                    ),
                    nonwolves=frozenset(
                        p for p, c in certainties.items() if c == RoleCertainty.EXCLUDED
                    ),
                    fox_possible=outlook.fox_weight > 0,
                    one_wolf=outlook.hold_for_fox,
                    readings=self._readings,
                    pressure=can_compare and (outlook.margin <= 0 or bool(cut.targets)),
                    feasible=feasible,
                )
                if not self.plan.targets and outlook.margin <= 0:
                    self.plan = cut
                self.fox_risk = compare_risks(board, solver, self.state, outlook)
                if not self.plan.targets:
                    self.plan = risk_plan(board, self.state.player_id, self.fox_risk)
            if outlook:
                self.link_context = (outlook, solver, persuasion(board, self.state, self.traits))
        self._switch_cost = self.traits.switching_cost
        self.review_note = ""
        prior = self.links
        self.links = {}
        if self.link_context:
            from app.ai.ballot_links import evaluate
            from app.ai.fox_discovery import pressure
            from app.ai.reassessment import review

            # Keep this hypothesis separate from base fox_scores. Feeding
            # it back into estimate() would amplify it on every refresh.
            outlook = self.link_context[0]
            for target in {x.target for x in outlook.shifts} & set(self._alive_ids):
                delta = outlook.fox_weight * pressure(outlook.shifts, target)
                self.state.divine_utility_scores[target] += delta
                if outlook.ropes > 1 and outlook.wolves < outlook.ropes:
                    self.state.execution_utility_scores[target] += 0.8 * delta

            self.links = evaluate(ledger, self.state, self.traits, *self.link_context)
            for pid, reasons in self.links.items():
                self.state.execution_utility_scores[pid] += max(
                    -1.5, min(2.5, sum(r.delta for r in reasons))
                )
            self._switch_cost, self.review_note = review(
                ledger, self.state, self.traits, self.link_context[2]
            )
        incumbent = self.state.current_execution_target
        if incumbent and prior.get(incumbent):
            active = {
                (r.kind, r.source, r.day) for r in self.links.get(incumbent, []) if r.delta > 0
            }
            if any(
                r.delta > 0 and (r.kind, r.source, r.day) not in active for r in prior[incumbent]
            ):
                self.state.current_execution_target = None
        self._rank_hypotheses(ledger)
        self._choose_targets(ledger)

    def _utility_inputs(self, ledger: PublicFactLedger) -> UtilityInputs:
        return UtilityInputs(
            actor_id=self.state.player_id,
            actor_role=self._self_role,
            ally_ids=self._ally_ids,
            wolf_certainty=self.state.private_role_certainties,
            public_suspicion=self.state.public_suspicion_scores,
            fox_suspicion=self.state.fox_scores,
            claim_trust=self.state.claim_trust,
            claimed_roles=self._claimed_roles,
            alive_ids=self._alive_ids,
            already_divined=self._already_divined,
        )

    def _recompute_utilities(self, ledger: PublicFactLedger, personal: bool) -> None:
        inputs = self._utility_inputs(ledger)
        players = ledger.known_player_ids()
        self.state.execution_utility_scores = {
            pid: execution_utility(inputs, pid) for pid in players
        }
        if inputs.actor_team == Team.VILLAGE and len(players) == 17:
            self._weigh_public_ballots(ledger, personal)
        self.state.divine_utility_scores = {pid: divine_utility(inputs, pid) for pid in players}
        self.state.guard_utility_scores = {pid: guard_utility(inputs, pid) for pid in players}
        self.state.attack_utility_scores = {pid: attack_utility(inputs, pid) for pid in players}

    def _weigh_public_ballots(self, ledger: PublicFactLedger, personal: bool) -> None:
        """Personal tie preferences on soft execution utility, never on hard facts."""
        prior = ledger.votes_on(ledger.day - 1)
        final = {v.voter_id: v.target_id for v in prior}
        changed = {v.voter_id for v in prior if final[v.voter_id] != v.target_id}
        counts = Counter(final.values())
        me = self.state.player_id
        t = self.traits
        for pid in self._alive_ids:
            if pid == me or self.state.private_role_certainties.get(pid) != RoleCertainty.UNKNOWN:
                continue
            # Own vote, other voters' support, and a late switch are distinct facts.
            own = final.get(me) == pid
            support = min(3, counts[pid] - int(own))
            adjustment = 0.15 * support * t.scale_for("majority_pressure")
            # Ledger-only callers lack a persistent incumbent and reassessment.
            if own and not personal:
                adjustment += 0.34 * t.stubbornness
            adjustment += 0.23 * (pid in changed) * (t.evidence_weight + t.contrarianism)
            if final.get(pid) == me:
                adjustment += 0.19 * t.emotional_susceptibility
            # Early contested claims merit scrutiny without forcing a day-one cut.
            kind = self._claimed_roles.get(pid)
            if kind == RoleName.SEER and len(self._alive_ids) >= 12:
                adjustment -= 0.65 * t.authority_bias
            if kind == RoleName.FREEMASON:
                adjustment -= 0.8 * t.authority_bias
            self.state.execution_utility_scores[pid] += adjustment

    def _claim_trust(self, ledger: PublicFactLedger) -> dict[str, float]:
        """How much each standing role claim is worth believing, from hard facts
        plus how much the table trusts the claimant as a source."""
        trust: dict[str, float] = {}
        for claim in ledger.co_declarations():
            base = self.state.source_trust.get(claim.player_id, 0.0)
            if claim.claimed_role == RoleName.SEER and claim.player_id in self._readings:
                base += self._readings[claim.player_id].credit
            contested = sum(
                1
                for other in ledger.co_declarations()
                if other.claimed_role is claim.claimed_role
            )
            trust[claim.player_id] = base - CONTESTED_CLAIM_WEIGHT * (contested - 1)
        return trust

    def _rank_hypotheses(self, ledger: PublicFactLedger) -> None:
        """Ranked by what could be argued, not by what this seat wants done."""
        ranked: list[RankedHypothesis] = []
        for player_id, score in self.state.ranked_suspects():
            certainty = self._hard.get(player_id, Certainty.POSSIBLE)
            if certainty is Certainty.IMPOSSIBLE:
                continue
            ranked.append(
                RankedHypothesis(
                    hypothesis_id=f"wolf:{player_id}",
                    label=f"{player_id}が人狼",
                    score=score,
                    certainty=certainty,
                    supporting_evidence_ids=self.state.reasons_for(player_id),
                )
            )
        self.state.active_hypotheses = ranked
        self._ranked = rank_hypotheses(ranked, self.traits)

    def _choose_targets(self, ledger: PublicFactLedger) -> None:
        """Pick today's execution candidate. Dead seats fall out on their own --
        they are simply not in the eligible set any more."""
        eligible = [
            (player_id, score)
            for player_id, score in self.state.ranked_targets()
            if ledger.is_alive(player_id)
            and player_id != self.state.player_id
            and score > HARD_EXCLUDED_SCORE
        ]
        if not eligible:
            self.state.current_execution_target = None
            self.state.alternative_target = None
            self.state.confidence = 0.0
            return
        # Apply the plan before switching costs, without changing evidence or utility.
        preferred = [item for item in eligible if item[0] in self.plan.targets]
        if preferred:
            eligible = preferred
        # Changing your mind should cost something, or a player flips on every
        # new scrap. How much it costs is what stubbornness means in practice.
        incumbent = self.state.current_execution_target
        if incumbent is not None and incumbent != eligible[0][0]:
            incumbent_score = next(
                (score for pid, score in eligible if pid == incumbent), None
            )
            if (
                incumbent_score is not None
                and eligible[0][1] - incumbent_score < self._switch_cost
            ):
                eligible = [(incumbent, incumbent_score)] + [
                    item for item in eligible if item[0] != incumbent
                ]
        self.state.current_execution_target = eligible[0][0]
        self.state.alternative_target = eligible[1][0] if len(eligible) > 1 else None
        top = eligible[0][1]
        runner_up = eligible[1][1] if len(eligible) > 1 else 0.0
        if is_hard(top):
            self.state.confidence = 1.0
        else:
            raw = max(0.0, min(1.0, (top - runner_up) / CONFIDENCE_SPREAD))
            # A cautious player wants a wider gap before calling it settled.
            self.state.confidence = (
                0.0 if raw < self.traits.commitment_threshold else raw
            )
