"""Seat-local attention and conditional execution consequences for standard play."""

from __future__ import annotations

from app.ai.reasoning.solver.backend import Hypothesis, RoleCountAmong, RoleIs
from app.ai.reasoning.solver.queries import RoleSolver
from app.engine.roles import RoleName, Team
from app.engine.state import ChatChannel, GameState


def attention(state: GameState, pid: str, persona: str, lean: str | None) -> list[tuple[str, str]]:
    # Rank evidence to revisit, never assign suspicion for silence or popularity.
    analytic = persona in {
        "冷静な論客",
        "皮肉屋の理系",
        "長考する参謀",
        "ベテランの古参",
        "無口な実務家",
    }
    skeptical = persona in {"疑り深い探偵", "慎重な観察者", "策略家", "情熱的な扇動家"}
    leader = persona in {"自信家のリーダー", "熱血な正義漢"}
    alive = set(state.alive_ids())
    scores: dict[str, int] = {}
    reasons: dict[str, list[str]] = {}

    def add(other: str | None, weight: int, reason: str) -> None:
        if not other or other == pid or other not in alive:
            return
        seen = reasons.setdefault(other, [])
        if reason not in seen:
            seen.append(reason)
            scores[other] = scores.get(other, 0) + weight

    add(lean, 5, "自分の注目先")
    votes: dict[str, str] = {}
    for v in state.vote_records:
        if v.day != state.day - 1:
            continue
        if v.voter_id in votes and votes[v.voter_id] != v.target_id:
            add(v.voter_id, 8 if analytic else 3, "前日票替え")
        votes[v.voter_id] = v.target_id
    add(votes.get(pid), 6 if analytic else 3, "自分の前日最終票")
    for m in reversed(state.chat_log):
        if m.day != state.day or m.channel != ChatChannel.PUBLIC:
            continue
        if state.players[pid].name in m.content:
            add(m.author_id, 4 if analytic or skeptical or leader else 8, "自分に言及")
        if any(t in m.content for t in ("指定", "吊ろ", "吊りたい")):
            add(m.author_id, 8 if skeptical else 2, "吊り先に言及")
        if any(t in m.content for t in ("飼い", "残り狼", "吊り余裕", "狐ケア")):
            add(m.author_id, 8 if leader else 2, "進行に言及")
    return [(p, "・".join(reasons[p])) for p in sorted(scores, key=lambda p: -scores[p])[:2]]


def risks(alive: tuple[str, ...], target: str, solver: RoleSolver) -> list[str]:
    remaining = tuple(p for p in alive if p != target)
    wolf, fox = RoleName.WEREWOLF, RoleName.FOX
    hazards = []
    if solver.is_possible(
        Hypothesis(
            claims=(
                RoleIs(target, wolf),
                RoleCountAmong(remaining, wolf, 0, 0),
                RoleCountAmong(remaining, fox, 1, 1),
            )
        )
    ):
        hazards.append("最後の狼吊りで狐勝ち")
    if len(remaining) <= 6:
        for n in (0, 1):
            if solver.is_possible(
                Hypothesis(
                    claims=(
                        RoleCountAmong(remaining, wolf, (len(remaining) + 1) // 2),
                        RoleCountAmong(remaining, fox, n, n),
                    )
                )
            ):
                hazards.append("狼が半数以上で" + ("狐勝ち" if n else "狼勝ち"))
    return hazards


def review(
    state: GameState, pid: str, persona: str, lean: str | None, solver: RoleSolver | None
) -> str:
    focus = attention(state, pid, persona, lean)
    lines = ["【自分用・公開しない】寡黙や多数票だけで決めず、自説が外れる材料と比べる。"]
    alive = tuple(state.alive_ids())
    if lean and lean in alive and lean != pid and all(p != lean for p, _ in focus):
        focus = [(lean, "自分の注目先"), focus[0]]
    for other, why in focus:
        name = state.players[other].name
        lines.append(f"見直す相手 {name}（{why}）。疑いとは限らない。")
        if solver and (state.day >= 3 or len(alive) <= 7):
            danger = risks(alive, other, solver)
            if danger:
                lines.append(
                    f"{name}処刑で成立し得る仮説（確率・確定情報ではない）：" + "／".join(danger)
                )
    lines.append(
        {
            Team.VILLAGE: "霊の真偽別に残狼を見積もり、狐狙いに使える縄を比べる。",
            Team.WEREWOLF: "狼を残す筋と狐勝ちを避ける筋を比較。仲間の情報は漏らさない。",
            Team.FOX: "自分が生きたまま狼全滅か狼半数に届く吊り順を比較。",
        }[state.players[pid].team]
    )
    return "\n".join(lines)
