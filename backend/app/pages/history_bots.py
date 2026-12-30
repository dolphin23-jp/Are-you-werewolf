"""Optional browser opponents using the project's table signals and role utilities."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from app.ai.board_signals import speakers
from app.ai.reasoning.belief.utility import (
    RoleCertainty,
    UtilityInputs,
    attack_utility,
    divine_utility,
    execution_utility,
    guard_utility,
)
from app.ai.village import priorities
from app.engine.game import GameController
from app.engine.phases import Phase
from app.engine.roles import ROLE_DEFINITIONS
from app.engine.roles import RoleName as Role
from app.engine.state import ChatMessage
from app.pages.bots import Bots
from app.pages.phrases import PhraseBook, render_line

_UTILITIES = {
    "vote": execution_utility,
    "attack": attack_utility,
    "guard": guard_utility,
    "divine": divine_utility,
}


class HistoryBots(Bots):
    def __init__(self, game: GameController, seed: int | None = None):
        super().__init__(game, seed)
        self.book = PhraseBook()
        self.choice_seed = seed if seed is not None else self.rng.getrandbits(64)
        # Contains private actions. Only export with the completed match.
        self.decisions: list[dict[str, str | int]] = []

    def _custom_line(self, pid: str, target: str, reply: ChatMessage | None) -> str | None:
        return render_line(self, pid, target, reply)

    def _assessment(self, pid: str) -> tuple[UtilityInputs, dict[str, list[str]]]:
        """Keep public pressure separate from what this particular seat knows."""
        state = self.state
        role = self._role(pid)
        allies = frozenset(self._allies(pid))
        alive = frozenset(state.alive_ids())
        evidence: dict[str, list[str]] = defaultdict(list)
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
                if attack.wolf_id == pid and not attack.succeeded and attack.target_id in alive:
                    fox[attack.target_id] = 0.8
                    evidence[attack.target_id].append("襲撃不成立")
        elif role == Role.FREEMASON:
            for p in allies:
                certainty[p] = RoleCertainty.EXCLUDED
                evidence[p].append("共有相方")
        elif role == Role.SEER:
            for result in state.divine_records:
                if result.seer_id == pid:
                    target = result.target_id
                    divined.add(target)
                    certainty[target] = (
                        RoleCertainty.CONFIRMED if result.is_werewolf else RoleCertainty.EXCLUDED
                    )
                    evidence[target].append("自分の占いで" + ("黒" if result.is_werewolf else "白"))

        claims = {c.player_id: c.claimed_role for c in state.co_declarations}
        trust: dict[str, float] = {}
        for claimant, claim in claims.items():
            trust[claimant] = 0.35 if claim in (Role.SEER, Role.MEDIUM, Role.FREEMASON) else 0
            evidence[claimant].append(ROLE_DEFINITIONS[claim].label_ja + "CO")
        for pair in state.freemason_partner_claims:
            if pair.confirmed:
                for partner in (pair.claimant_id, pair.partner_id):
                    trust[partner] = 1.0
                    evidence[partner].append("相方確認済み")

        # A result published by another player is an allegation, not knowledge.
        # A medium can independently check verdicts on an executed player.
        medium = {r.target_id: r.is_werewolf for r in state.medium_records if r.medium_id == pid}
        for r in state.public_result_claims:
            if r.target_id in medium and medium[r.target_id] != r.is_werewolf:
                trust[r.claimant_id] = -1.0
                suspicion[r.claimant_id] += 3
                evidence[r.claimant_id].append("自分の霊媒結果と矛盾")
            if r.target_id not in alive:
                continue
            if r.target_id == pid and r.is_werewolf and role != Role.WEREWOLF:
                suspicion[r.claimant_id] += 3
                evidence[r.claimant_id].append("自分に黒判定")
            suspicion[r.target_id] += 2.1 if r.is_werewolf else -0.9
            evidence[r.target_id].append("公開の" + ("黒判定" if r.is_werewolf else "白判定"))

        # Only explicit, unretracted proposals and resolved ballots are public.
        calls: Counter[str] = Counter()
        proposals: dict[str, list[str]] = defaultdict(list)
        for speaker, (target, weight) in speakers(state, pid, revised=True).items():
            calls[target] += weight
            proposals[target].append(self._name(speaker))
        for target, weight in calls.items():
            suspicion[target] += min(3, weight) * 1.15
            authors = "、".join(proposals[target])
            evidence[target].append(f"{authors}の吊り提案")
        if state.vote_records:
            last = state.vote_records[-1]
            votes = Counter(
                v.target_id
                for v in state.vote_records
                if v.day == last.day and v.round == last.round
            )
            for target, count in votes.items():
                suspicion[target] += min(count, 4) * 0.3
                evidence[target].append(f"前回{count}票")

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

    def _choose(self, pid: str, choices: list[str], action: str) -> str:
        # Keep a seat's tie-breaks stable across repeated questions. Choosing a
        # different phrase must not by itself reroll the next ballot or action.
        state = self.state
        rng = random.Random(f"{self.choice_seed}:{state.day}:{state.vote_round}:{pid}:{action}")
        inputs, evidence = self._assessment(pid)
        utility = _UTILITIES[action]
        scores = {p: utility(inputs, p) for p in choices}
        if action in ("divine", "guard"):
            trusted = [p for p, score in inputs.claim_trust.items() if score >= 1]
            pool = choices.copy()
            rng.shuffle(pool)  # Equal historical priorities must not favour seat 0.
            ranked = priorities(self.state, pid, pool, trusted)
            for rank, p in enumerate(ranked):
                scores[p] += 1.8 * (1 - rank / len(ranked))
                evidence[p].append(f"夜の優先順位{rank + 1}位")
        if action == "vote":
            plan = self.plans.get(pid)
            if plan in scores:
                scores[plan] += 0.65
                evidence[plan].append("議論時の候補")

        # A late seer can run out of fresh targets. The engine still permits
        # another reading, so avoid choosing the first seat by an all-infinity tie.
        if max(scores.values()) == float("-inf"):
            target = rng.choice(choices)
            factors = ["全員占い済み・再確認"]
        else:
            # Vary close calls without overriding hard private evidence.
            target = max(choices, key=lambda p: scores[p] + rng.uniform(-1.1, 1.1))
            factors = evidence[target]
            if action == "vote" and inputs.actor_role == Role.WEREWOLF:
                factors.append("仲間への投票" if target in inputs.ally_ids else "仲間を避ける")
            if action == "vote" and inputs.actor_role == Role.MADMAN:
                if inputs.claim_trust.get(target, 0) > 0:
                    factors.append("信用のある役職候補を狙う")
                elif inputs.public_suspicion.get(target, 0) < 0:
                    factors.append("疑いの薄い人を狙う")
            if action == "vote" and inputs.actor_role == Role.FOX:
                factors.append("自分への票をそらす")
            if not factors:
                factors = ["初夜の抽選" if not self.state.day else "公開の材料なし・抽選"]

        if state.phase in (Phase.NIGHT, Phase.VOTING, Phase.RUNOFF):
            self.decisions.append(
                {
                    "day": state.day,
                    "phase": state.phase.value,
                    "round": state.vote_round if action == "vote" else 0,
                    "actor": pid,
                    "target": target,
                    "action": action,
                    "reason": "・".join(dict.fromkeys(factors)),
                }
            )
        return target

    def _suspect(self, pid: str, choices: list[str]) -> str:
        return self._choose(pid, choices, "vote")

    def _night_target(
        self, pid: str, action: str, choices: list[str], claims: dict[str, Role]
    ) -> str:
        return self._choose(pid, choices, action)
