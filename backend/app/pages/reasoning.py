"""Per-game, per-seat reasoning for both offline game modes."""

from app.ai.decision_profiles import PROFILE_LABELS, assign_profiles
from app.ai.reasoning.belief.engine import BeliefEngine
from app.ai.reasoning.belief.traits import CognitiveTraits, profile_name
from app.ai.reasoning.belief.utility import RoleCertainty
from app.ai.reasoning.facts import PublicFactLedger
from app.ai.reasoning.observations import ObservationSet
from app.ai.reasoning.perspectives import PlayerPrivatePerspective
from app.engine.state import GameState
from app.pages.solver import BrowserSolver


class BrowserReasoning:
    def __init__(self, state: GameState, seed: int | None):
        self.state = state
        # Match the server's AI roster, including dead seats. The human
        # must not consume a profile or change the pool as the game unfolds.
        ids = [pid for pid, player in state.players.items() if not player.is_human]
        self.profiles = assign_profiles(ids, seed)
        self.traits = {pid: profile.traits for pid, profile in self.profiles.items()}
        self.seats: dict[str, BeliefEngine] = {}

    def think(self, pid: str) -> BeliefEngine:
        # Retain the seat's evidence history, never another seat's assumptions.
        # Refresh at decision time, including after a corrected public claim.
        view = PlayerPrivatePerspective(pid)
        if pid not in self.seats:
            self.seats[pid] = BeliefEngine(pid, view, self.traits.get(pid, CognitiveTraits()))
        seat = self.seats[pid]
        obs = ObservationSet.from_state(self.state)
        solver = BrowserSolver(obs, view)
        seat.observe(PublicFactLedger(self.state), solver, obs, board=self.state)
        return seat


def action_scores(seat: BeliefEngine, action: str) -> dict[str, float]:
    b = seat.state
    return {
        "vote": b.execution_utility_scores,
        "divine": b.divine_utility_scores,
        "guard": b.guard_utility_scores,
        "attack": b.attack_utility_scores,
    }[action]


def reasoning_note(
    seat: BeliefEngine, target: str, action: str, state: GameState | None = None
) -> str:
    """For the post-game review only. Never pass private deductions to dialogue."""
    profile = PROFILE_LABELS.get(profile_name(seat.traits), "標準型")
    notes = []
    if seat.link_context:
        outlook = seat.link_context[0]
        notes.append(
            f"残り{outlook.ropes}吊り、推定{outlook.wolves}狼・狐{outlook.fox}・狂{outlook.mad}"
            f"（余裕{outlook.margin:+}）"
        )
        if action == "vote":
            if detail := outlook.fox_note(state):
                notes.append(detail)
            notes.append(f"狐生存の重み{outlook.fox_weight:.1%}")
            risk = seat.fox_risk.get(target)
            if risk:
                notes.append(
                    f"投票先を吊った場合の敗北の重みは、"
                    f"狐を残して最後の狼を吊る場合が{risk.last_wolf_with_fox:.1%}、"
                    f"狼が生存者の半数以上になる場合が{risk.parity:.1%}"
                )
        elif action == "divine" and state is not None:
            if detail := outlook.discovery_note(state, target):
                notes.append(detail)
        alternative = next((x for x in outlook.scenarios if x.wolves != outlook.wolves), None)
        if alternative:
            notes.append(f"別案は{alternative.wolves}狼・狐{alternative.fox}・狂{alternative.mad}")
    certainty = seat.state.certainty_of(target)
    if certainty == RoleCertainty.CONFIRMED:
        notes.append("自分視点で対象は人狼確定")
    elif certainty == RoleCertainty.EXCLUDED:
        notes.append("自分視点で対象は人狼候補から除外")
    if action == "vote":
        kinds = {link.kind for link in seat.links.get(target, [])}
        if "proposal" in kinds:
            notes.append("吊り提案を考慮")
        if kinds - {"proposal"}:
            notes.append("票や占い結果のつながりを考慮")
    if not notes:
        notes.append("自分の役職と公開情報から候補を比較")
    return profile + "の推理　" + "。".join(notes) + "。"
