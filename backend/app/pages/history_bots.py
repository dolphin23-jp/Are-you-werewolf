"""Optional browser opponents using the project's table signals and role utilities."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from app.ai.board_signals import speakers
from app.ai.execution_plan import verification_plan, village_plan
from app.ai.reasoning.belief.utility import (
    RoleCertainty,
    UtilityInputs,
    attack_utility,
    divine_utility,
    execution_utility,
    guard_utility,
)
from app.ai.seer_evaluation import Reading, read_seers
from app.ai.village import priorities
from app.engine.game import GameController
from app.engine.phases import Phase
from app.engine.roles import ROLE_DEFINITIONS
from app.engine.roles import RoleName as Role
from app.engine.speech_events import RESULT_EVENT_TYPES, ROLE_EVENT_TYPES, SpeechEventType
from app.engine.state import ChatMessage
from app.pages.bots import Bots
from app.pages.debate import Position, Review
from app.pages.phrases import PhraseBook, render_line
from app.pages.reasoning import action_scores, reasoning_note

_UTILITIES = {
    "vote": execution_utility,
    "attack": attack_utility,
    "guard": guard_utility,
    "divine": divine_utility,
}


@dataclass
class _Evidence:
    """Preserve the transcript's original reasons and the direction of each vote factor."""

    proposal: float = 0.0
    reasons: list[str] = field(default_factory=list)
    support: list[str] = field(default_factory=list)
    opposition: list[str] = field(default_factory=list)

    def add(self, text: str, favors: bool, detail: str = "") -> None:
        self.reasons.append(text)
        (self.support if favors else self.opposition).append(detail or text)


class HistoryBots(Bots):
    def __init__(self, game: GameController, seed: int | None = None):
        super().__init__(game, seed)
        self.book = PhraseBook(seed)
        self.declared_votes: dict[str, str] = {}
        self._events_at_declaration: dict[str, int] = {}
        # Contains private actions. Only export with the completed match.
        self.decisions: list[dict[str, str | int]] = []

    def discussion(self) -> list[str]:
        self.declared_votes.clear()
        self._events_at_declaration.clear()
        return super().discussion()

    def _custom_line(self, pid: str, target: str, reply: ChatMessage | None) -> str | None:
        return render_line(self, pid, target, reply)

    def speak(self, player_id: str, reply: ChatMessage | None = None) -> None:
        # The internal target of a question is not a public promise to vote.
        before = len(self.state.chat_log)
        super().speak(player_id, reply)
        target = self.plans.get(player_id)
        if not target or len(self.state.chat_log) == before:
            return
        spoken = self.state.chat_log[-1]
        if (self.book and self.book.proposals.get(spoken.message_id) == target) or re.search(
            re.escape(self._name(target)) + r"(?:さん)?(?:に投票(?:する|します)|に入れる|を吊る)",
            spoken.content,
        ):
            self.debate.register(
                Position(
                    spoken.message_id,
                    spoken.day,
                    player_id,
                    target,
                    "declare",
                    1,
                    "投票表明",
                    spoken.reply_to,
                )
            )
            self.declared_votes[player_id] = target
            self._events_at_declaration[player_id] = len(self.state.speech_events)

    def _calls(self, pid: str) -> dict[str, tuple[str, int]]:
        calls = speakers(self.state, pid, revised=True)
        # One voice, one proposal. The phrasebook includes polite ballot forms
        # outside the text parser, e.g. Xさんに投票します。
        for actor, target in self.declared_votes.items():
            if actor != pid:
                calls[actor] = (target, 1)
        return calls

    def _assessment(
        self, pid: str, readings: dict[str, Reading] | None = None
    ) -> tuple[UtilityInputs, dict[str, _Evidence]]:
        """Keep public pressure separate from what this particular seat knows."""
        state = self.state
        role = self._role(pid)
        allies = frozenset(self._allies(pid))
        alive = frozenset(state.alive_ids())
        evidence: dict[str, _Evidence] = defaultdict(_Evidence)
        # A madman prefers a trusted villager over a publicly suspected wolf.
        follows_suspicion = role != Role.MADMAN
        suspicion: dict[str, float] = defaultdict(float)
        certainty: dict[str, RoleCertainty] = {}
        fox: dict[str, float] = {}
        divined: set[str] = set()

        if role == Role.WEREWOLF:
            for p in alive:
                certainty[p] = (
                    RoleCertainty.CONFIRMED if p == pid or p in allies else RoleCertainty.EXCLUDED
                )
            for attack in state.attack_records:
                if attack.target_id in alive:
                    fox[attack.target_id] = 0.8
        elif role == Role.FREEMASON:
            for p in allies:
                certainty[p] = RoleCertainty.EXCLUDED
                evidence[p].add("自分の共有相方を保護", False)
        elif role == Role.SEER:
            for result in state.divine_records:
                if result.seer_id == pid:
                    target = result.target_id
                    divined.add(target)
                    certainty[target] = (
                        RoleCertainty.CONFIRMED if result.is_werewolf else RoleCertainty.EXCLUDED
                    )
                    evidence[target].add(
                        "自分の占いで" + ("黒" if result.is_werewolf else "白"), result.is_werewolf
                    )

        if readings is None:
            readings = read_seers(state)
        claims = {c.player_id: c.claimed_role for c in state.co_declarations}
        trust: dict[str, float] = {}
        for claimant, claim in claims.items():
            trust[claimant] = 0.35 if claim in (Role.SEER, Role.MEDIUM, Role.FREEMASON) else 0
            evidence[claimant].reasons.append(ROLE_DEFINITIONS[claim].label_ja + "CO")

        for p, reading in readings.items():
            trust[p] += 0.3 * reading.credit
            evidence[p].reasons.extend(reading.reasons)

        # A unilateral claim cannot undermine a mutually identified pair.
        pairs = [
            (pair.claimant_id, pair.partner_id)
            for pair in state.freemason_partner_claims
            if pair.confirmed
            and claims.get(pair.claimant_id) == claims.get(pair.partner_id) == Role.FREEMASON
        ]
        for pair in pairs:
            for partner in pair:
                if len(pairs) == 1:
                    trust[partner] = 1.0
                    evidence[partner].reasons.append("相方確認済み")
                else:
                    evidence[partner].add("対抗共有あり。相方確認だけでは真偽不明", False)

        # Check the source before weighting any of their reports. A claimant
        # cannot corroborate themselves with a repeated report or a proposal.
        medium = {r.target_id: r.is_werewolf for r in state.medium_records if r.medium_id == pid}
        reports = state.public_result_claims
        for r in reports:
            if r.target_id in medium and medium[r.target_id] != r.is_werewolf:
                trust[r.claimant_id] = -1.0
                suspicion[r.claimant_id] += 3
                evidence[r.claimant_id].add("自分の霊媒結果と矛盾", True)
            elif r.target_id == pid and r.is_werewolf and role != Role.WEREWOLF:
                trust[r.claimant_id] = -1.0
                suspicion[r.claimant_id] += 3
                evidence[r.claimant_id].add("自分に黒判定", follows_suspicion)
        sources: set[tuple[str, str]] = set()
        for r in reversed(reports):
            author, target = r.claimant_id, r.target_id
            if target not in alive or (author, target) in sources or trust.get(author, 0) < 0:
                continue
            sources.add((author, target))
            scale = (
                readings[author].influence if author in readings and r.result_type == "seer" else 1
            )
            suspicion[target] += scale * (1.3 if r.is_werewolf else -0.7)
            verdict = "黒" if r.is_werewolf else "白"
            evidence[target].add(
                f"{self._name(author)}の{verdict}判定", r.is_werewolf == follows_suspicion
            )

        # Several voices count, but a chorus alone should not outweigh
        # independent results. Pending votes never enter this calculation.
        calls: Counter[str] = Counter()
        proposals: dict[str, list[str]] = defaultdict(list)
        for speaker, (target, weight) in self._calls(pid).items():
            if (speaker, target) in sources or trust.get(speaker, 0) < 0:
                continue
            calls[target] += weight
            proposals[target].append(self._name(speaker))
        for target, weight in calls.items():
            evidence[target].proposal = min(3, weight) * 0.25
            suspicion[target] += evidence[target].proposal
            authors = "、".join(proposals[target][:3])
            call = f"{authors}の吊り提案"
            evidence[target].add(call, follows_suspicion, f"{call}（追随材料）")
        if state.vote_records:
            last = state.vote_records[-1]
            votes = Counter(
                v.target_id
                for v in state.vote_records
                if v.day == last.day and v.round == last.round
            )
            for target, count in votes.items():
                suspicion[target] += min(count, 4) * 0.12
                evidence[target].add(
                    f"前回{count}票", follows_suspicion, f"前回{count}票（票の集中）"
                )

        inputs = UtilityInputs(
            actor_id=pid,
            actor_role=role,
            ally_ids=allies,
            wolf_certainty=certainty,
            public_suspicion=suspicion,
            fox_suspicion=fox,
            claim_trust=trust,
            claimed_roles=claims,
            alive_ids=alive,
            already_divined=frozenset(divined),
        )
        return inputs, evidence

    def _exposed_ally(self, inputs: UtilityInputs) -> str | None:
        """Allow one wolf to distance from an exposed partner, away from parity."""
        pack = (inputs.ally_ids | {inputs.actor_id}) & inputs.alive_ids
        if len(pack) < 2 or len(inputs.alive_ids) <= max(6, 2 * len(pack) + 1):
            return None
        calls = self._calls(inputs.actor_id)
        for ally in sorted(pack):
            # Only a public black report AND independent non-pack pressure
            # justify the risk. A wolf cannot manufacture it with a fake CO.
            accusers = {
                r.claimant_id
                for r in self.state.public_result_claims
                if r.target_id == ally and r.is_werewolf and r.claimant_id not in pack
            }
            proponents = {
                p
                for p, (target, _) in calls.items()
                if target == ally and p not in pack and p not in accusers
            }
            if accusers and len(proponents) >= 2:
                eligible = sorted(pack - {ally})
                rng = random.Random(f"{self.choice_seed}:{self.state.day}:{ally}:distance")
                if rng.choice(eligible) == inputs.actor_id:
                    return ally
        return None

    def _vote_scores(
        self, inputs: UtilityInputs, scores: dict[str, float], evidence: dict[str, _Evidence]
    ) -> None:
        role = inputs.actor_role
        plan = self.plans.get(inputs.actor_id)
        exposed = self._exposed_ally(inputs) if role == Role.WEREWOLF else None
        # Publicly targeting the most trusted town role is costly cover for
        # wolves and foxes. Keep its full threat value for night decisions.
        no_claims = replace(inputs, claimed_roles={})
        shared_since = {
            c.player_id: c.day
            for c in self.state.co_declarations
            if c.claimed_role == Role.FREEMASON
        }
        # Count past days, not forced repeats during a runoff. A vote cast
        # before the target claimed shared is not evidence of a pattern.
        repeats = role == Role.WEREWOLF and any(
            v.voter_id == inputs.actor_id
            and v.target_id in shared_since
            and shared_since[v.target_id] <= v.day < self.state.day
            for v in self.state.vote_records
        )
        for p in scores:
            if role in (Role.WEREWOLF, Role.FOX):
                base = execution_utility(no_claims, p)
                if scores[p] > base:
                    evidence[p].support.append("村の進行役を減らせる")
                scores[p] = base + 0.2 * (scores[p] - base)
            elif role == Role.MADMAN and inputs.claim_trust.get(p, 0) > 0:
                evidence[p].support.append("信用された役職候補の誤処刑を狙う")
            elif inputs.claim_trust.get(p, 0) > 0:
                evidence[p].opposition.append("役職候補を失うおそれ")
            if p == exposed:
                scores[p] = 2.0 + inputs.public_suspicion.get(p, 0)
                evidence[p].add("仲間に黒判定と複数の独立した吊り提案があり身内票", True)
            if repeats and p in shared_since:
                scores[p] -= 1.5
                evidence[p].add("共有を繰り返し狙うと自分が疑われる", False)
            if inputs.claim_trust.get(p) == 1 and not (
                role == Role.SEER and inputs.wolf_certainty.get(p) == RoleCertainty.CONFIRMED
            ):
                scores[p] -= 8
                evidence[p].add(
                    "相方確認により通常は投票を避ける", False, "相方確認済みで対抗共有なし"
                )
            if p == plan:
                scores[p] += 0.4
                evidence[p].add("議論時の候補", True)

    def _honor_vote(self, pid: str, proposed: str, scores: dict[str, float]) -> tuple[str, str]:
        old = self.declared_votes.get(pid)
        if self.state.phase == Phase.RUNOFF:
            old = next(
                (
                    v.target_id
                    for v in reversed(self.state.vote_records)
                    if v.day == self.state.day and v.voter_id == pid
                ),
                old,
            )
            if old and old != proposed:
                reason = "決選の対象外" if old not in scores else "同票のため候補を再評価"
                return proposed, f"投票先変更 {self._name(old)}→{self._name(proposed)}（{reason}）"
            return proposed, "決選でも同じ候補を支持" if old else ""
        if not old:
            return proposed, ""
        change = f"投票先変更 {self._name(old)}→{self._name(proposed)}"
        if old not in scores:
            return proposed, f"{change}（投票対象外）"
        if proposed != old and scores[proposed] > scores[old] + 0.75:
            # A change needs new, relevant public information. A different
            # tie-break, an unrelated CO, or a crowd repeating itself is not it.
            start = self._events_at_declaration[pid]
            for event in reversed(self.state.speech_events[start:]):
                if not event.is_binding:
                    continue
                if event.event_type in RESULT_EVENT_TYPES and event.target_id in (old, proposed):
                    return proposed, f"{change}（{self._name(event.actor_id)}の判定更新）"
                if event.event_type in ROLE_EVENT_TYPES and event.actor_id in (old, proposed):
                    return proposed, f"{change}（{self._name(event.actor_id)}のCO更新）"
                if event.event_type == SpeechEventType.PARTNER_CLAIM and old in (
                    event.actor_id,
                    event.target_id,
                ):
                    return proposed, f"{change}（共有の相方申告）"
        return old, "投票宣言を維持"

    def retry_cost(self, target: str) -> float:
        # Only public survival after the pack's own attacks is observable.
        attempts = [r for r in self.state.attack_records if r.target_id == target]
        if not attempts:
            return 0.0
        return 3.0 * (len(attempts) - 1) + (4.0 if attempts[-1].day == self.state.day - 1 else 0.0)

    @staticmethod
    def _blend(inferred: float, local: float) -> float:
        return 0.65 * inferred + 0.35 * local

    def attack_preferences(self, pid: str, options: list[str]) -> dict[str, float]:
        """Preview an attack with exactly the same evidence as the actual choice."""
        inputs, _ = self._assessment(pid)
        inferred = action_scores(self.reasoning.think(pid), "attack")
        return {
            p: self._blend(inferred[p], attack_utility(inputs, p)) - self.retry_cost(p)
            for p in options
        }

    def _choose(self, pid: str, choices: list[str], action: str) -> str:
        state = self.state
        rng = self._decision_rng(pid, action)
        readings = read_seers(state)
        inputs, evidence = self._assessment(pid, readings)
        utility = _UTILITIES[action]
        seat = self.reasoning.think(pid)
        inferred = action_scores(seat, action)
        # Keep the mock's dialogue and team cues. Blend rather than adding
        # the same published verdict at full strength in both assessments.
        if action == "vote" and inputs.actor_role in (Role.WEREWOLF, Role.FOX):
            # The village's private persuasion pass doesn't run for these
            # factions. Keep live calls and apply the cover adjustment once.
            suspicion = {
                p: self._blend(
                    seat.state.public_suspicion_scores.get(p, 0) + evidence[p].proposal,
                    inputs.public_suspicion.get(p, 0),
                )
                for p in inputs.alive_ids
            }
            inputs = replace(inputs, public_suspicion=suspicion)
            scores = {p: utility(inputs, p) for p in choices}
        else:
            scores = {p: self._blend(inferred[p], utility(inputs, p)) for p in choices}
        if action in ("divine", "guard"):
            verify = seat.verification
            if not verify.targets:
                verify = verification_plan(state, pid, self._role(pid))
            if verify.targets.intersection(choices):
                choices = verify.shortlist(choices)
                scores = {q: scores[q] for q in choices}
                for q in choices:
                    evidence[q].reasons.append(verify.reason)
            trusted = [p for p, score in inputs.claim_trust.items() if score >= 1]
            pool = choices.copy()
            rng.shuffle(pool)  # Equal historical priorities must not favour seat 0.
            ranked = priorities(self.state, pid, pool, trusted)
            for rank, p in enumerate(ranked):
                scores[p] += 1.8 * (1 - rank / len(ranked))
                evidence[p].reasons.append(f"夜の優先順位{rank + 1}位")
        if action == "guard" and len(choices) > 1:
            repeated = 0
            for past in reversed(state.guard_records):
                if past.hunter_id != pid or past.day != state.day - 1 - repeated:
                    break
                if repeated and past.target_id != state.guard_records[-1].target_id:
                    break
                repeated += 1
            if repeated >= 2 and state.guard_records[-1].target_id in scores:
                previous = state.guard_records[-1].target_id
                scores[previous] -= (repeated - 1) * 1.5
                evidence[previous].reasons.append("連続護衛のため他の候補も比較")
        plan_note = ""
        if action == "vote":
            self._vote_scores(inputs, scores, evidence)
            if not self.team.vote(pid, choices):
                plan = seat.plan
                if not plan.targets and not seat.link_context:
                    plan = village_plan(state, pid, self._role(pid), readings=readings)
                if plan.targets.intersection(choices):
                    choices = plan.shortlist(choices)
                    scores = {q: scores[q] for q in choices}
                    plan_note = plan.reason
        if action == "attack":
            for p in inputs.fox_suspicion:
                evidence[p].reasons.append("襲撃不成立のため再襲撃を慎重に判断")
            for option in scores:
                scores[option] -= self.retry_cost(option)
            if self.pack_target in scores:
                scores[self.pack_target] += 3.0

        # A late seer can run out of fresh targets. The engine still permits
        # another reading, so avoid choosing the first seat by an all-infinity tie.
        note = ""
        impact: Review | None = None
        if max(scores.values()) == float("-inf"):
            target = rng.choice(choices)
            factors = ["全員占い済み・再確認" if action == "divine" else "残った候補から選択"]
            if action == "vote" and (agreed := self.team.vote(pid, choices)):
                target = agreed
                factors = ["仲間との票合わせを維持"]
        else:
            ranking = {p: scores[p] + rng.uniform(-1.1, 1.1) for p in choices}
            target = max(choices, key=ranking.__getitem__)
            if action == "vote":
                agreed = self.team.vote(pid, choices)
                if agreed:
                    target = agreed
                    note = "仲間との票合わせを維持"
                    evidence[target].support.append(note)
                else:
                    # An explicit ballot promise still needs a public correction
                    # to be broken. Compare only candidates left by the plan.
                    if self.declared_votes.get(pid) not in scores or state.phase == Phase.RUNOFF:
                        impact = self.debate.compare(seat, target, scores, ranking)
                        self.debate.record(pid, impact, self.plans.get(pid))
                        target = impact.choice
                    if plan_note and self.declared_votes.get(pid) not in scores:
                        note = plan_note
                        evidence[target].support.append(note)
                    else:
                        target, note = self._honor_vote(pid, target, scores)
                        if plan_note:
                            note = plan_note + note
            factors = evidence[target].reasons
            if note:
                factors.append(note)
            if action == "attack" and self.pack_target in scores:
                if self.pack_target == target:
                    factors.append("仲間の襲撃提案を採用")
                else:
                    factors.append(f"仲間の提案（{self._name(self.pack_target)}）より優先")
            if action == "vote":
                pressure = inputs.public_suspicion.get(target, 0)
                if inputs.actor_role == Role.MADMAN:
                    if pressure < 0 or inputs.claim_trust.get(target, 0) > 0:
                        factors.append("信用のある相手の誤処刑を狙う")
                elif inputs.actor_role == Role.WEREWOLF:
                    if target not in inputs.ally_ids:
                        factors.append("仲間以外を候補に選択")
                    elif state.phase == Phase.RUNOFF:
                        factors.append("決選で仲間に投票")
                if pressure > 0 and inputs.actor_role != Role.MADMAN:
                    factors.append("疑いが投票を後押し")
                elif pressure < 0 and inputs.actor_role != Role.MADMAN:
                    factors.append("白寄りの材料は投票を抑制")
            if not factors:
                factors = ["初夜の抽選" if not state.day else "材料が拮抗し同程度の候補から選択"]

        if state.phase in (Phase.NIGHT, Phase.VOTING, Phase.RUNOFF):
            review = reasoning_note(seat, target, action, state)
            profile = self.reasoning.profiles.get(pid)
            if profile:
                review = f"{profile.persona.name}・{review}"
            if action == "vote":
                if impact and impact.effects:
                    review += impact.summary(state)
                first = seat.state.current_execution_target
                if first and first in choices and first != target:
                    review += (
                        f"個人評価の候補は{self._name(first)}、実際の票は{self._name(target)}。"
                    )
            decision: dict[str, str | int] = {
                "day": state.day,
                "phase": state.phase.value,
                "round": state.vote_round if action == "vote" else 0,
                "actor": pid,
                "target": target,
                "action": action,
                "reason": "・".join(dict.fromkeys(factors)),
                "inference": review,
            }
            if action == "vote":
                facts = evidence[target]
                if impact and impact.baseline != target:
                    note = (note + "。" if note else "") + "議論で拮抗した候補を再評価"
                    for effect in impact.effects:
                        post = effect.position
                        if post.target == target:
                            label = f"{self._name(post.actor)}の{post.basis}（{post.message_id}）"
                            (facts.support if effect.weight > 0 else facts.opposition).append(label)
                if target in inputs.ally_ids and inputs.actor_role == Role.WEREWOLF:
                    facts.opposition.append("仲間を失う危険")
                if not note:
                    if len(choices) == 1:
                        note = "投票できる候補は一人"
                    elif scores[target] <= max(s for p, s in scores.items() if p != target):
                        note = "候補が拮抗し、個人の選好で決定"
                    else:
                        note = "他の候補と比較して最も優先"
                decision.update(
                    support="・".join(dict.fromkeys(facts.support)) or "明確な支持材料なし",
                    opposition="・".join(dict.fromkeys(facts.opposition)) or "明確な反対材料なし",
                    judgment=f"{note}。{self._name(target)}に投票",
                )
            self.decisions.append(decision)
        return target

    def _suspect(self, pid: str, choices: list[str]) -> str:
        return self._choose(pid, choices, "vote")

    def _night_target(
        self, pid: str, action: str, choices: list[str], claims: dict[str, Role]
    ) -> str:
        return self._choose(pid, choices, action)
