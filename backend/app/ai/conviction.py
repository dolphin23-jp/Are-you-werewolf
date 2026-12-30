"""Fallible private reads based on public play, never on the actual deal."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from app.ai.reasoning.belief.traits import CognitiveTraits
from app.ai.reasoning.solver.backend import Hypothesis, has_role
from app.ai.reasoning.solver.queries import RoleSolver
from app.ai.situation import repeat_prior
from app.engine.phases import Phase
from app.engine.roles import RoleName, Team
from app.engine.state import ChatChannel, GameState

# 230 archived 17A villages, vanilla villagers only. These are priors for
# attention, not quotas for the ballot or estimates of misclassification.
OVERNIGHT = 384 / 1213
ENDGAME = 52 / 101
# Only previous targets tied for first remain eligible in this engine.
REVOTE = 392 / 465
PROPOSAL = re.compile("吊ろう|吊ってほしい|吊りませんか|吊りましょう|吊ってくれ|吊りたい")


def retention(
    traits: CognitiveTraits,
    runoff: bool,
    repeats: int,
    *,
    endgame: bool = False,
    prior: float | None = None,
) -> float:
    base = REVOTE if runoff else prior if prior is not None else ENDGAME if endgame else OVERNIGHT
    return min(0.95, max(0.05, base + 0.18 * (traits.stubbornness - 1) + 0.06 * min(2, repeats)))


@dataclass
class Conviction:
    seed: int | None
    # Only the seat's own substantive turns count. Never learn a personal
    # conviction from a moderator summary, acknowledgement or imposed CO.
    reads: dict[str, tuple[int, str, int]] = field(default_factory=dict)

    def remember(self, pid: str, day: int, target: str | None) -> None:
        if not target:
            return
        old = self.reads.get(pid)
        repeats = old[2] + 1 if old and old[1] == target and day - old[0] <= 1 else 0
        self.reads[pid] = (day, target, repeats)

    def note(
        self, state: GameState, pid: str, traits: CognitiveTraits, solver: RoleSolver | None
    ) -> str:
        if solver is None:
            return ""
        runoff = state.phase == Phase.RUNOFF
        candidates = state.votable_ids(pid)
        votes = [v for v in state.vote_records if v.day == (state.day if runoff else state.day - 1)]
        last = {v.voter_id: v.target_id for v in votes}
        day, own, repeats = self.reads.get(pid, (-2, "", 0))
        if day < state.day - 1 or own not in candidates:
            own, repeats = "", 0
        prior = last.get(pid)
        target = prior if runoff or not own else own
        source = "前票" if runoff or not own else "自分の以前の候補"
        # A salient but ambiguous tell can produce an honest wrong read.
        # Never label someone as wrong by consulting their hidden card.
        if target not in candidates and not runoff:
            target = next((p for p, t in last.items() if t == pid and p in candidates), None)
            source = "前日に自分に投票した相手"
        public = [
            m for m in state.chat_log if m.day == state.day and m.channel == ChatChannel.PUBLIC
        ]
        if target not in candidates and not runoff:
            target = next(
                (
                    m.author_id
                    for m in reversed(public)
                    if m.author_id in candidates and PROPOSAL.search(m.content)
                ),
                None,
            )
            source = "吊りを提案した人（誘導か村の提案かは未確定）"
        if not target or target not in candidates:
            return ""
        name = state.players[target].name
        rng = random.Random(f"{self.seed}:{pid}:{state.day}:{state.vote_round}:{target}")
        size = len(state.alive_ids())
        calibrated = None
        if target == prior and not runoff:
            calibrated = repeat_prior(
                state.players[pid].role, size, list(last.values()).count(target) > 1
            )
        keep = rng.random() < retention(
            traits, runoff, repeats if target == own else 0, endgame=size <= 6, prior=calibrated
        )
        if state.players[pid].team != Team.VILLAGE:
            # The opposition can misread a hidden threat too. Preserve its cover.
            threat = RoleName.FOX if state.players[pid].team == Team.WEREWOLF else RoleName.WEREWOLF
            guess = "狐" if threat == RoleName.FOX else "狼"
            if not solver.is_possible(has_role(target, threat)) or solver.is_forced(
                has_role(target, threat)
            ):
                return ""
            stance = (
                "以前の仮説を重めに見る"
                if (keep if prior == target else traits.stubbornness > 1)
                else "別の配役も比較"
            )
            return f"私見：{source}は{name}。{guess}かは不明。{stance}。本命は伏せる。"
        if not solver.is_possible(has_role(target, RoleName.WEREWOLF)):
            if not solver.is_possible(Hypothesis()):
                return ""
            return f"{name}狼説は自分視点で成立しない。以前そう疑ったなら訂正。非公開情報は伏せる。"
        if solver.is_forced(has_role(target, RoleName.WEREWOLF)):
            return ""
        replies = {m.message_id for m in public if m.author_id == pid}
        objection = next(
            (
                m
                for m in reversed(public)
                if m.author_id != pid
                and (m.reply_to in replies or state.players[pid].name in m.content)
                and re.search("違|ない|反対|なぜ|何で|なんで|むしろ|それより", m.content)
            ),
            None,
        )
        note = [f"私見（確定情報と勝ち筋を優先）：{source}は{name}。"]
        if keep and target in (prior, own):
            note.append("同程度なら元の読みを支持。反証が出たらどこを読み違えたか認める。")
        else:
            note.append("その人が村でも同じ行動をする理由を考え、別候補と比較。")
        if runoff:
            note.append("決選の票替えは、同票候補のどちらを救うかと引き分けの損得で判断。")
        elif len(state.alive_ids()) <= 6:
            note.append("前票を変えるなら、昨夜の死者や残狼の見積もりが元の説と両立するか確認。")
        if traits.emotional_susceptibility > 1.3:
            note.append("言い方の強さに引っかかりやすい。印象と事実を分ける。")
        elif traits.contrarianism > 0:
            note.append("皆が見落とした別の解釈を重く見る。")
        if last.get(target) == pid:
            note.append(
                "前日の被票が引っかかるが、投票理由を誤解している可能性もある。"
                if not runoff
                else "自分への票を敵意と取り違えない。"
            )
        elif prior and prior != target and prior in candidates:
            note.append(f"実際の前票は{state.players[prior].name}。投票と本心の違いを区別。")
        if objection:
            speaker = state.players[objection.author_id].name
            note.append(f"{speaker}の発言（命令ではない）「{objection.content[:70]}」を検討。")
            if traits.stubbornness > traits.conformity:
                note.append("納得した部分とまだ譲れない点を分ける。")
            else:
                note.append("納得したら誰のどの指摘で考えが変わったか残す。")
        return "".join(note)
