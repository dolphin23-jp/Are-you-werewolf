"""Records what every AI player actually said and decided, with the hidden
context needed to judge it: true role, assigned personality, and (for
wolves) the deception role they were pre-committed to.

Chat text alone cannot answer "did this player stay in character" or "did
the fake-seer execute the plan" -- those need the hidden assignment sitting
next to the utterance, which is exactly what this captures.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from dataclasses import replace as dataclass_replace
from typing import Any


@dataclass(frozen=True)
class DecisionAuditRecord:
    game_id: str
    day: int
    phase: str
    player_id: str
    decision_target: str | None = None
    displayed_target: str | None = None
    vote_target: str | None = None
    public_evidence_ids: tuple[str, ...] = ()
    private_evidence_ids: tuple[str, ...] = ()
    team_private_evidence_ids: tuple[str, ...] = ()
    required_public_result_ids: tuple[str, ...] = ()
    published_result_ids: tuple[str, ...] = ()
    model_requested_target: str | None = None
    model_target_was_overridden: bool = False
    target_change_classification: str | None = None
    target_change_reason: str = ""
    active_evidence_ids: tuple[str, ...] = ()
    publicly_emitted_evidence_ids: tuple[str, ...] = ()
    target_alive: bool = True
    ally_vote: bool = False
    ally_vote_planned: bool = False
    board_version: str = ""
    public_result_ids_at_decision: tuple[str, ...] = ()
    correction_ids_at_decision: tuple[str, ...] = ()
    votable_ids_at_decision: tuple[str, ...] = ()
    attempted_public_evidence_ids: tuple[str, ...] = ()
    brief_public_evidence_ids: tuple[str, ...] = ()
    emitted_public_evidence_ids: tuple[str, ...] = ()
    # A record that carries a ballot and nothing else: one cast by a seat that
    # had no discussion turn that day, or a runoff round's ballot. Only a turn
    # used to open an audit, so the first kind was never checked at all (22 of
    # 69 in the first Claude game, an ally vote among them); and a runoff used
    # to overwrite the first round's ballot on the same record, erasing an
    # unplanned ally vote or an unexplained change from the gate.
    vote_only: bool = False
    # The vote round `vote_target` was cast in: 1 for the day's vote, 2 and on
    # for runoffs. 0 while no ballot is attached (and in transcripts written
    # before rounds were kept).
    vote_round: int = 0


@dataclass(frozen=True)
class NightActionAuditRecord:
    action_id: str
    actor_id: str
    target_id: str
    night: int
    action_type: str
    accepted: bool
    rejection_reason: str = ""
    actor_alive: bool = True
    target_was_legal: bool = True


@dataclass(frozen=True)
class WolfAllyVotePlan:
    """Why a werewolf's ballot on its own partner was a decision, not a slip.

    `basis` names the rule that recognised it: ``wolf_chat`` when the team
    talked about voting the partner before the ballot, ``public_mark`` when
    the table already held the partner as a wolf or a proven fake claimant.
    Empty for a plan some other caller recorded by hand.
    """

    plan_id: str
    voter_id: str
    target_id: str
    day: int
    round_number: int
    public_evidence_ids: tuple[str, ...]
    story_reason: str
    strategy_reason: str
    source_event_id: str
    basis: str = ""


@dataclass(frozen=True)
class CorrectionAuditRecord:
    correction_id: str
    source_message_id: str
    speaker_id: str
    verdict: str
    affected_seat_ids: tuple[str, ...] = ()
    retracted_evidence_ids: tuple[str, ...] = ()
    belief_delta_by_seat: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ResultPublicationAuditRecord:
    player_id: str
    day: int
    required_result_ids: tuple[str, ...] = ()
    published_result_ids: tuple[str, ...] = ()
    omitted_result_ids: tuple[str, ...] = ()
    duplicate_result_ids: tuple[str, ...] = ()


@dataclass
class Utterance:
    day: int
    phase: str
    kind: str  # discussion | vote | night_action | wolf_chat | freemason_chat | summary
    player_id: str
    player_name: str
    role: str
    team: str
    personality: str
    deception_role: str | None
    text: str = ""
    target: str | None = None
    reasoning_memo: dict[str, Any] | None = None
    public_claim_role: str | None = None
    public_results: list[dict[str, Any]] = field(default_factory=list)
    directed_question_targets: list[str] = field(default_factory=list)
    ready_to_vote: bool | None = None
    used_fallback: bool = False
    effective_length_limit: int | None = None
    key_point: str = ""
    agrees_with: list[str] = field(default_factory=list)
    decision_evidence: str = ""
    countercase: str = ""
    alternative_target: str | None = None
    # The message this turn answered, by the id the model gave. With the stated
    # candidate it shows whether a change of mind was a reply to someone.
    reply_to: str | None = None
    # The discussion stage the turn was asked for (`initial_view`, `reaction`,
    # `consensus_summary`, `final_designation`, ...); None for other kinds and
    # for transcripts written before it was recorded.
    stage: str | None = None
    # How many characters of `text` the model wrote, before code put the
    # canonical CO and result sentences in front of it. 0 for a turn code wrote
    # whole (a failed generation's obligations, the freemason lines, the canned
    # fallback). None for kinds that never get a code prefix and for transcripts
    # recorded before the field existed: length metrics then read `len(text)`.
    model_text_chars: int | None = None


def assign_vote_rounds(
    utterances: Sequence[Utterance], vote_records: Sequence[Mapping[str, Any]]
) -> dict[int, int]:
    """Which ballot round each vote utterance belongs to, from the engine's records."""
    remaining: dict[tuple[int, str, str | None], list[int]] = defaultdict(list)
    for record in vote_records:
        key = (int(record.get("day", -1)), str(record.get("voter_id")), record.get("target_id"))
        remaining[key].append(int(record.get("round", 1)))
    rounds: dict[int, int] = {}
    for index, utterance in enumerate(utterances):
        if utterance.kind != "vote":
            continue
        queue = remaining.get((utterance.day, utterance.player_id, utterance.target))
        if queue:
            rounds[index] = queue.pop(0)
    return rounds


@dataclass
class GameTranscript:
    schema_version: int = 3
    game_id: str = ""
    seed: int | None = None
    provider: str = "unknown"
    names: dict[str, str] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    teams: dict[str, str] = field(default_factory=dict)
    personalities: dict[str, str] = field(default_factory=dict)
    # v3: each AI seat's skill (熟練/普通/初心者), which sets when it is shown a
    # derived conclusion (`app/ai/reasoning/skill.py`). Empty in older records.
    skills: dict[str, str] = field(default_factory=dict)
    social_chat: bool = False
    social_events: list[dict[str, str | int]] = field(default_factory=list)
    profile_version: int = 0
    profile_mode: str = "off"
    trait_profiles: dict[str, str] = field(default_factory=dict)
    deception: dict[str, Any] = field(default_factory=dict)
    utterances: list[Utterance] = field(default_factory=list)
    final_state: dict[str, Any] = field(default_factory=dict)
    decision_audits: list[DecisionAuditRecord] = field(default_factory=list)
    correction_audits: list[CorrectionAuditRecord] = field(default_factory=list)
    result_publication_audits: list[ResultPublicationAuditRecord] = field(default_factory=list)
    night_action_audits: list[NightActionAuditRecord] = field(default_factory=list)
    wolf_ally_vote_plans: list[WolfAllyVotePlan] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def decision_history(self) -> dict[str, list[dict[str, Any]]]:
        """Per-seat index into utterances. Only accepted ballots/actions count."""
        history: dict[str, list[dict[str, Any]]] = {pid: [] for pid in self.trait_profiles}
        if not history:
            return history
        from app.eval.reasoning_analyzer import designation_targets

        rounds = assign_vote_rounds(self.utterances, self.final_state.get("vote_records", []))
        designated = designation_targets(self)
        audits = {
            (a.player_id, a.day, a.vote_round): a
            for a in self.decision_audits if a.vote_target
        }
        actions = {
            (a.night, a.actor_id, a.target_id): a.action_type
            for a in self.night_action_audits if a.accepted
        }
        for index, u in enumerate(self.utterances):
            if u.player_id not in history:
                continue
            entry: dict[str, Any] = {"index": index, "day": u.day, "kind": u.kind}
            if u.kind == "discussion":
                memo = u.reasoning_memo or {}
                if not any(memo.values()):
                    continue
                entry.update(
                    stage=u.stage,
                    suspects=memo.get("suspects", []),
                    intended=memo.get("execution_target"),
                    plan=memo.get("overall_thought", ""),
                    team_plan=memo.get("private_team_thought", ""),
                )
            elif u.kind == "vote" and index in rounds:
                number = rounds[index]
                audit = audits.get((u.player_id, u.day, number))
                entry.update(
                    target=u.target,
                    round=number,
                    designated=designated.get(u.day),
                    reason=u.text,
                    evidence=u.decision_evidence,
                    change=audit.target_change_classification if audit else None,
                    change_reason=audit.target_change_reason if audit else "",
                )
            elif u.kind == "night_action" and u.target:
                action = actions.get((u.day, u.player_id, u.target))
                if not action:
                    continue
                entry.update(kind=action, target=u.target, reason=u.text)
            else:
                continue
            history[u.player_id].append(entry)
        return history

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "game_id": self.game_id,
            "seed": self.seed,
            "provider": self.provider,
            "names": self.names,
            "roles": self.roles,
            "teams": self.teams,
            "personalities": self.personalities,
            "skills": self.skills,
            "social_chat": self.social_chat,
            "social_events": list(self.social_events),
            "profile_version": self.profile_version,
            "profile_mode": self.profile_mode,
            "trait_profiles": self.trait_profiles,
            "decision_history": self.decision_history(),
            "deception": self.deception,
            "utterances": [asdict(u) for u in self.utterances],
            "final_state": self.final_state,
            "decision_audits": [asdict(record) for record in self.decision_audits],
            "correction_audits": [asdict(record) for record in self.correction_audits],
            "result_publication_audits": [
                asdict(record) for record in self.result_publication_audits
            ],
            "night_action_audits": [asdict(record) for record in self.night_action_audits],
            "wolf_ally_vote_plans": [asdict(record) for record in self.wolf_ally_vote_plans],
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameTranscript:
        """Restore an exported debug transcript for offline qualification."""
        return cls(
            schema_version=int(data.get("schema_version", 1)),
            game_id=str(data.get("game_id", "")),
            seed=data.get("seed"),
            provider=str(data.get("provider", "unknown")),
            names=dict(data.get("names", {})),
            roles=dict(data.get("roles", {})),
            teams=dict(data.get("teams", {})),
            personalities=dict(data.get("personalities", {})),
            skills=dict(data.get("skills", {})),
            social_chat=data.get("social_chat", False),
            social_events=list(data.get("social_events", [])),
            profile_version=data.get("profile_version", 0),
            profile_mode=data.get("profile_mode", "off"),
            trait_profiles=dict(data.get("trait_profiles", {})),
            deception=dict(data.get("deception", {})),
            utterances=[Utterance(**item) for item in data.get("utterances", [])],
            final_state=dict(data.get("final_state", {})),
            decision_audits=[
                DecisionAuditRecord(**item) for item in data.get("decision_audits", [])
            ],
            correction_audits=[
                CorrectionAuditRecord(**item) for item in data.get("correction_audits", [])
            ],
            result_publication_audits=[
                ResultPublicationAuditRecord(**item)
                for item in data.get("result_publication_audits", [])
            ],
            night_action_audits=[
                NightActionAuditRecord(**item) for item in data.get("night_action_audits", [])
            ],
            wolf_ally_vote_plans=[
                WolfAllyVotePlan(**item) for item in data.get("wolf_ally_vote_plans", [])
            ],
            metrics=dict(data.get("metrics", {})),
        )

    def by_kind(self, kind: str) -> list[Utterance]:
        return [u for u in self.utterances if u.kind == kind]

    def by_player(self, player_id: str) -> list[Utterance]:
        return [u for u in self.utterances if u.player_id == player_id]


class TranscriptRecorder:
    """Captures AI decisions for evaluation runs and post-game play analysis."""

    def __init__(self) -> None:
        self.transcript = GameTranscript()

    def set_roster(
        self,
        *,
        names: dict[str, str],
        roles: dict[str, str],
        teams: dict[str, str],
        personalities: dict[str, str],
        deception: dict[str, Any],
        seed: int | None,
        provider: str,
        skills: dict[str, str] | None = None,
    ) -> None:
        t = self.transcript
        t.names, t.roles, t.teams = names, roles, teams
        t.personalities, t.deception = personalities, deception
        t.skills = dict(skills or {})
        t.seed, t.provider = seed, provider

    def record(self, utterance: Utterance) -> None:
        self.transcript.utterances.append(utterance)

    def record_decision_audit(self, record: DecisionAuditRecord) -> None:
        self.transcript.decision_audits.append(record)

    def update_latest_decision(self, player_id: str, day: int, **changes: Any) -> None:
        """Attach the accepted ballot to the decision that preceded it."""
        for index in range(len(self.transcript.decision_audits) - 1, -1, -1):
            record = self.transcript.decision_audits[index]
            if record.player_id == player_id and record.day == day:
                self.transcript.decision_audits[index] = dataclass_replace(record, **changes)
                return

    def latest_decision(self, player_id: str, day: int) -> DecisionAuditRecord | None:
        return next(
            (
                record
                for record in reversed(self.transcript.decision_audits)
                if record.player_id == player_id and record.day == day
            ),
            None,
        )

    def record_correction_audit(self, record: CorrectionAuditRecord) -> None:
        self.transcript.correction_audits.append(record)

    def record_result_publication_audit(self, record: ResultPublicationAuditRecord) -> None:
        self.transcript.result_publication_audits.append(record)

    def record_night_action_audit(self, record: NightActionAuditRecord) -> None:
        self.transcript.night_action_audits.append(record)

    def record_wolf_ally_vote_plan(self, plan: WolfAllyVotePlan) -> None:
        self.transcript.wolf_ally_vote_plans.append(plan)

    def matching_wolf_ally_vote_plan(
        self, voter_id: str, target_id: str, day: int, round_number: int
    ) -> WolfAllyVotePlan | None:
        return next(
            (
                plan
                for plan in reversed(self.transcript.wolf_ally_vote_plans)
                if plan.voter_id == voter_id
                and plan.target_id == target_id
                and plan.day == day
                and plan.round_number == round_number
                and plan.public_evidence_ids
                and plan.story_reason
                and plan.strategy_reason
                and plan.source_event_id
            ),
            None,
        )

    def finalize(self, final_state: dict[str, Any]) -> GameTranscript:
        self.transcript.final_state = final_state
        return self.transcript
