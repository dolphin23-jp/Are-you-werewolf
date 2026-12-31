"""Seat-private 17A plans. Frequencies guide decisions, never constrain the deal."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, expm1, log, log1p
from typing import TYPE_CHECKING

from app.ai.board_history import discussion, history
from app.ai.board_signals import cut_signals, proposals, signals
from app.ai.board_weights import CUT_LOGIT, WOLF_LOGITS
from app.ai.execution_plan import Plan
from app.ai.fox_discovery import Shift, shifts_after_peace
from app.ai.fox_history import Execution, fox_history
from app.ai.fox_risk import covered_survivors, linked_blacks, peace_signal, recent_peace
from app.ai.progression_counts import BOARDS, FIRST_CUT
from app.ai.reasoning.belief.state import PlayerBeliefState, tiebreak
from app.ai.reasoning.belief.traits import CognitiveTraits
from app.ai.reasoning.solver.backend import BeliefSolver, Hypothesis, RoleCountAmong, has_role
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.state import DeathCause, GameState

if TYPE_CHECKING:
    from app.ai.reasoning.runtime import SeatReasoning


@dataclass(frozen=True)
class Scenario:
    wolves: int
    fox: int
    mad: int
    weight: float
    world: Hypothesis


@dataclass(frozen=True)
class Outlook:
    wolves: int
    fox: int
    mad: int
    fox_weight: float
    ropes: int
    worst: int
    world: Hypothesis

    scenarios: tuple[Scenario, ...] = ()
    peace: bool = False
    coverage: tuple[tuple[str, float], ...] = ()
    fox_executions: tuple[Execution, ...] = ()
    fox_bite_weight: float | None = None
    shifts: tuple[Shift, ...] = ()

    @property
    def hold_for_fox(self) -> bool:
        if self.wolves != 1 or not self.fox:
            return False
        # A guard-favoured peace is weak evidence for holding a reported
        # black. Require a majority for the *joint* danger before using it
        # to narrow the ballot. Direct LW claims and confirmed lines have
        # separate checks in village_plan.
        if self.fox_bite_weight is not None and self.fox_bite_weight < 0.5:
            return sum(x.weight for x in self.scenarios if x.wolves == 1 and x.fox) >= 0.5
        return True

    def fox_note(self, state: GameState | None = None) -> str:
        """Private guidance and post-game review, never public speech."""
        parts = []
        if self.fox_bite_weight is not None:
            parts.append(
                f"平和の内訳は護衛成功{1 - self.fox_bite_weight:.1%}、"
                f"狐噛み{self.fox_bite_weight:.1%}"
            )
        if self.fox_executions:
            top = max(self.fox_executions, key=lambda x: x.weight)
            if top.weight > 0:
                total = sum(x.weight for x in self.fox_executions)
                parts.append(
                    f"狐を処刑済みの重み{total:.1%}（うち{top.day}日目の処刑が{top.weight:.1%}）"
                )
        if state is not None and (detail := self.discovery_note(state)):
            parts.append(detail)
        return "。".join(parts)

    def discovery_note(self, state: GameState, target: str | None = None) -> str:
        moves = (x for x in self.shifts if target is None or x.target == target)
        move = max(moves, key=lambda x: x.strength, default=None)
        if move is None:
            return ""
        return (
            f"{move.day}日目の平和後、狼候補の{state.players[move.source].name}が"
            f"{move.kind}を{state.players[move.previous].name}から"
            f"{state.players[move.target].name}へ変更。狐を把握した可能性を考慮"
        )

    @property
    def margin(self) -> int:
        return self.ropes - self.wolves - self.fox - self.mad


def estimate(
    state: GameState, solver: BeliefSolver, belief: PlayerBeliefState, traits: CognitiveTraits
) -> Outlook | None:
    alive = tuple(state.alive_ids())
    n = len(alive)
    if n not in BOARDS:
        return None
    # A claimed black is soft evidence, even if nobody counterclaimed.
    black: dict[str, float] = {}
    for v in state.public_result_claims:
        if v.result_type == "medium" and v.is_werewolf and v.target_id not in alive:
            trust = belief.source_trust.get(v.claimant_id, 0)
            strength = max(0, min(2, traits.authority_bias + trust * traits.trust_sensitivity))
            black[v.target_id] = max(black.get(v.target_id, 0), strength)
    if n <= 6:
        for target in linked_blacks(state):
            black[target] = max(black.get(target, 0), 0.85)
    fox_signal = max((belief.fox_scores.get(p, 0) for p in alive), default=0)
    fox_bias = (
        1.3 * (traits.risk_aversion - 1) + max(0, min(1, fox_signal)) * traits.evidence_weight
    )
    peace = recent_peace(state)
    # A mandatory attack with no victim requires a living hunter in every
    # fox-dead story, including the allocation to individual executions.
    guard = Hypothesis(claims=(RoleCountAmong(alive, R.HUNTER, 1, 1),))
    dead_world = guard if peace else Hypothesis()
    shifts = shifts_after_peace(state, solver, belief)
    past = fox_history(state, solver, belief, dead_world, shifts)
    fox_bias += past.survival_adjustment
    # The historical counts already include typical early divinations. Revisit
    # coverage when interpreting a peace or comparing the last two ropes.
    coverage = covered_survivors(state, solver) if peace or n <= 6 else {}
    uncovered = 1 - sum(coverage.values()) / n
    # Early reports sample a small part of the roster. Increase their
    # weight as the pool of possible deaths approaches the survivor pool.
    fox_bias += min(1.0, (len(state.players) - n) / n) * log(uncovered)
    bonus = peace_signal(state, solver) if peace else 0.0
    # Only today's pivot can explain last night. Scale the bite path,
    # not the guard path, and don't stack correlated speakers.
    fresh = max(
        (x.strength for x in shifts if x.day == state.day and x.target in alive), default=0.0
    )
    if bonus and fresh:
        bonus = log1p(expm1(bonus) * exp(fresh))
    fox_bias += bonus
    worlds = []
    for (w, f, c), count in zip(product((1, 2, 3), (0, 1), (0, 1)), BOARDS[n], strict=True):
        if 2 * w >= n:
            continue
        h = Hypothesis(
            claims=(
                RoleCountAmong(alive, R.WEREWOLF, w, w),
                RoleCountAmong(alive, R.FOX, f, f),
                RoleCountAmong(alive, R.MADMAN, c, c),
            )
        )
        if peace and not f:
            h &= dead_world
        if not solver.is_possible(h):
            continue
        penalty = max(0, sum(black.values()) - (3 - w))
        weight = (count + 0.5) * exp(
            f * fox_bias - 1.8 * penalty + (w + c) * 0.45 * (traits.risk_aversion - 1)
        )
        worlds.append((weight, w, f, c, h))
    if not worlds:
        return None
    total = sum(x[0] for x in worlds)
    fox = sum(x[0] for x in worlds if x[2]) / total
    # Fox survival and last night's attack are distinct. In the live
    # branch exp(bonus) is the ratio (guard + bite) / guard.
    bite = None
    if peace:
        both = guard & Hypothesis(claims=(RoleCountAmong(alive, R.FOX, 1, 1),))
        bite = fox * (1 - exp(-bonus)) if solver.is_possible(both) else fox
    # Marginalise over the unknown madman. A single modal deal can favour
    # a wolf count merely because its madman distribution is less split.
    candidates = [x for x in worlds if x[2] == int(fox >= 0.5)]
    features = signals(state)
    # Personal credibility replaces the unweighted count of medium blacks.
    features = (*features[:7], sum(black.values()), *features[8:])
    logits = [0.0] + [
        sum(a * b for a, b in zip(coef, features, strict=True)) for coef in WOLF_LOGITS
    ]

    updates = history(state, belief, traits) if 7 <= n <= 11 else {}

    def wolf_rank(wolves: int, mass: float) -> float:
        caution = (0.95 if updates else 0.42) * (traits.risk_aversion - 1)
        return (
            updates.get(wolves, 0) + 0.75 * logits[wolves - 1] + 0.25 * log(mass) + caution * wolves
        )

    preferred = max(
        {x[1] for x in candidates},
        key=lambda k: wolf_rank(k, sum(x[0] for x in candidates if x[1] == k)),
    )
    # Endgame samples are sparse. Prefer the feasible joint deal over extrapolation.
    if n <= 6:
        preferred = max(candidates, key=lambda x: x[0])[1]
    pick = max((x for x in candidates if x[1] == preferred), key=lambda x: x[0])
    _, w, f, c, h = pick
    ropes = (n - 1) // 2
    # Preserve the fox marginal, then allocate each branch across wolf and madman counts.
    ranked = []
    for flag in (0, 1):
        branch = [x for x in worlds if x[2] == flag]
        masses = {k: sum(x[0] for x in branch if x[1] == k) for k in {x[1] for x in branch}}
        scores = {k: exp(wolf_rank(k, m)) if n > 6 else m for k, m in masses.items()}
        for weight, k, _, mad, world in branch:
            share = (fox if flag else 1 - fox) * scores[k] / sum(scores.values())
            ranked.append(Scenario(k, flag, mad, share * weight / masses[k], world))
    ranked.sort(key=lambda x: x.weight, reverse=True)
    return Outlook(
        w,
        f,
        c,
        fox,
        ropes,
        ropes - max(x[1] + x[2] + x[3] for x in worlds),
        h,
        tuple(ranked),
        peace,
        tuple(sorted(coverage.items())),
        past.posterior(fox),
        bite,
        shifts,
    )


def cut_now(
    day: int,
    count: int,
    margin: int,
    traits: CognitiveTraits,
    first: bool,
    *,
    state: GameState | None = None,
    trust_gap: float = 0,
    advocacy: float = 0,
) -> bool:
    if count < 2:
        return False
    if count >= 4:
        return True
    if first and state is not None:
        score = sum(a * b for a, b in zip(CUT_LOGIT, cut_signals(state), strict=True))
        # A specific weak claimant matters more than a contest alone.
        score += min(1.4, trust_gap) * 0.65 * traits.evidence_weight
        score += 0.15 if margin <= 0 else -0.12 * min(margin, 2)
        score += max(-2.5, min(2.5, advocacy)) * (0.85 + 0.5 * traits.conformity)
        pressure = 1 / (1 + exp(-score))
    elif first:
        hits, total = FIRST_CUT.get((day, count), (1, 2))
        pressure = (hits + 1) / (total + 2)
    else:
        pressure = 0.65 if margin <= 0 else 0.35
    threshold = 0.50 + 0.26 * (traits.risk_aversion - 1) + 0.11 * traits.contrarianism
    return pressure >= threshold


def seer_cut(
    state: GameState,
    pid: str,
    solver: BeliefSolver,
    belief: PlayerBeliefState,
    t: CognitiveTraits,
    o: Outlook,
) -> Plan:
    """Use the same timing and credibility comparison for advice and voting."""
    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    seers = [p for p, r in claims.items() if r == R.SEER and state.players[p].alive]
    if len(seers) < 2:
        return Plan()
    first = not any(
        claims.get(d.player_id) == R.SEER and d.cause == DeathCause.EXECUTED
        for d in state.death_records
    )
    legal = state.votable_ids(pid)

    def possible(p: str, r: R) -> bool:
        return solver.is_possible(o.world & has_role(p, r))

    calls = proposals(state, pid)
    pro = max((calls.get(p, 0) for p in seers), default=0)
    against = max((v for p, v in calls.items() if p not in seers), default=0)
    weak = sorted(
        (p for p in seers if p in legal),
        key=lambda p: (
            belief.claim_trust.get(p, 0) - min(2, calls.get(p, 0)) * 0.35 * t.conformity,
            -belief.public_suspicion_scores.get(p, 0),
            tiebreak(pid, p),
        ),
    )

    _, cut_calls = discussion(state, pid)
    # A lone generic call is weaker evidence than a named execution proposal.
    momentum = min(2, max(-2, cut_calls)) * (1.15 if abs(cut_calls) >= 2 else 0.52)
    if against > pro and momentum > 0:
        momentum *= 0.35
    if cut_now(
        state.day,
        len(seers),
        o.margin,
        t,
        first,
        state=state,
        advocacy=pro - against + momentum,
        trust_gap=max((belief.claim_trust.get(p, 0) for p in seers), default=0)
        - min((belief.claim_trust.get(p, 0) for p in seers), default=0),
    ):
        target = next(
            (p for p in weak if any(possible(p, r) for r in (R.WEREWOLF, R.FOX, R.MADMAN))), None
        )
        if target:
            return Plan(
                frozenset({target}),
                f"占い切りは{state.players[target].name}から検討。残りの真は決め打たない。",
            )
        return Plan(reason="真を切れないなら両視点の人外を探す。")
    return Plan()


def guidance(state: GameState, pid: str, seat: SeatReasoning) -> str:
    solver = seat.solver
    if solver is None or state.phase not in (Phase.DISCUSSION, Phase.VOTING, Phase.RUNOFF):
        return ""
    belief = seat.belief.state
    t = seat.traits
    o = estimate(state, solver, belief, t)
    if not o:
        return ""
    role = state.players[pid].role
    n = len(state.alive_ids())
    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    seers = [p for p, r in claims.items() if r == R.SEER and state.players[p].alive]
    legal = state.votable_ids(pid)

    def possible(p: str, r: R) -> bool:
        return solver.is_possible(o.world & has_role(p, r))

    def candidate(r: R) -> str:
        scores = belief.fox_scores if r == R.FOX else belief.public_suspicion_scores
        for p in sorted(legal, key=lambda p: (scores.get(p, 0), tiebreak(pid, p)), reverse=True):
            if scores.get(p, 0) > 0 and possible(p, r):
                return f"（{state.players[p].name}を検討）"
        return ""

    fox = (
        "死亡"
        if o.fox_weight == 0
        else "生存"
        if o.fox_weight == 1
        else "生存寄り"
        if o.fox
        else "死亡寄り"
    )
    notes = [
        f"【非公開の進行仮説】残{o.wolves}狼・狐{fox}・狂{o.mad}。通常{o.ropes}吊り、"
        f"余裕{o.margin:+}（最悪{o.worst:+}）。"
    ]
    if role not in (R.WEREWOLF, R.MADMAN, R.FOX) and (detail := o.fox_note(state)):
        notes.append(detail + "。")
    alternative = next((x for x in o.scenarios if x.wolves != o.wolves), None)
    if alternative and role not in (R.WEREWOLF, R.MADMAN, R.FOX):
        notes.append(
            f"対抗案は残{alternative.wolves}狼・狐{alternative.fox}・狂{alternative.mad}。霊結果と過去票を照合し、根拠が崩れたら切り替える。"
        )
    urgent = 2 * o.wolves >= n - 2
    if state.phase == Phase.RUNOFF:
        notes.append("決選候補内で、最後の狼吊りと飽和の危険を比較。候補外には投票しない。")
    elif role == R.FOX:
        notes.append("狼全滅か飽和に近い方へ誘導。占い切りを推すなら信用面で説明し、予告を避ける。")
    elif role == R.WEREWOLF:
        if o.fox and urgent:
            notes.append("飽和警戒。狐候補への誘導と夜の再襲撃を比較。仲間切りは合意を優先。")
        elif o.fox and o.wolves == 1:
            notes.append("LW生存を優先し、狐候補を灰詰めに含める。")
        else:
            notes.append(
                "真候補の信用を崩す時期と呪殺を利用する利点を比較。"
                if o.fox
                else "狐不在なら村票の分散を狙う。"
            )
    elif role == R.MADMAN:
        notes.append(
            "LW候補を庇いつつ狐候補に誘導。"
            if o.wolves == 1 and o.fox
            else "狼騙りを切る危険と真候補を吊る機会を比較。"
        )
    elif (plan := getattr(seat.belief, "plan", Plan())).targets.intersection(legal):
        notes.append(plan.reason)
    elif n == 4 and o.fox:
        notes.append("1狼1狐なら相互票と村票の分担で引き分けを提案。狂混じりに注意。")
    elif n <= 3 and o.fox:
        notes.append("狐生存なら村勝ち困難。引き分け可能性を検討。")
    elif o.wolves >= 2 and urgent:
        notes.append("村吊りからの飽和を避け狼を一人減らす" + candidate(R.WEREWOLF) + "。")
        if n == 6 and o.fox:
            notes.append("狐噛み・告発を交渉し、翌朝4人なら引き分けも検討。")
    elif o.wolves == 1 and o.fox and not o.hold_for_fox:
        notes.append("護衛成功も有力。平和だけでLWを飼わず、複数狼の内訳と比較する。")
    elif o.hold_for_fox:
        notes.append(
            "LW濃厚位置を飼う。狐候補を先に吊る" + candidate(R.FOX) + "。"
            if n <= 6 or o.margin <= 0 or not seers
            else "LW濃厚位置は飼い、予告占いと灰詰めで狐を探す。"
        )
    elif o.wolves == 1 and (n <= 5 or o.fox_weight == 0):
        notes.append(
            "狼狙い" + candidate(R.WEREWOLF) + "。狐残りの反証も確認。"
            if o.fox_weight
            else "狐処理済み。狼狙い" + candidate(R.WEREWOLF) + "。"
        )
    elif (cut := seer_cut(state, pid, solver, belief, t, o)).reason:
        notes.append(cut.reason)
    elif len(seers) >= 2:
        notes.append(
            "占い切りを一日待ち両視点を追う。共通の人外候補がなければ今日決断。"
            if o.margin <= 0
            else "占い切りを一日待ち、灰を詰める。"
        )
    elif o.margin <= 0:
        notes.append("余裕なし。灰の整理より人外狙い。占い欠けも比較。")
    else:
        notes.append("灰を詰め、明日の吊り余裕を再計算。")
    if o.fox and o.margin < 0 and n > 4 and role not in (R.WEREWOLF, R.MADMAN, R.FOX):
        notes.append("全人外を吊る縄が足りない。平和・呪殺・引き分けの条件を確認。")
    if o.mad and n <= 6:
        notes.append("狂生存なら票合わせを警戒。")
    if state.phase == Phase.DISCUSSION:
        notes.append(
            "進行を提案・反論する番なら今日の吊りと次の一手を公開根拠一つで短く主張。内訳や私情報の漏洩・同じ提案の反復は避ける。"
        )
    else:
        notes.append("仮説と反証を比べ、吊り順に沿う合法票を選ぶ。確定情報を優先。")
    return "".join(notes)
