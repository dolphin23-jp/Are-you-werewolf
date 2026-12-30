"""Private standard-mode guidance from the 130-game 17A sample."""

from __future__ import annotations

from collections import Counter
from statistics import median

from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, GameState

# Both partners alive and a recognizable first-day disclosure (28 unclear excluded).
FULL_REVEAL = 38 / 90
# Later disclosures per day at risk, both partners still alive.
DELAYED_REVEAL = 21 / 107


def fresh(state: GameState, pid: str, candidates: list[str]) -> list[str]:
    used = {v.target_id for v in state.divine_records if v.seer_id == pid}
    return [p for p in candidates if p not in used] or candidates


def priorities(state: GameState, pid: str, candidates: list[str], trusted: list[str]) -> list[str]:
    """Rank legal targets for comparison and recovery from an invalid model choice."""
    role = state.players[pid].role
    claims = {c.player_id: c.claimed_role for c in state.co_declarations}
    if role == RoleName.SEER:
        if not state.day:
            return []
        talk = Counter(
            m.author_id
            for m in state.chat_log
            if m.day == state.day and m.channel == ChatChannel.PUBLIC
        )
        votes = Counter(
            v.target_id for v in state.vote_records if v.day == state.day and v.round == 1
        )
        midpoint = median(talk[p] for p in state.alive_ids())
        whites = {
            v.target_id
            for v in state.public_result_claims
            if v.result_type == "seer" and not v.is_werewolf
        }

        def information(p: str) -> int:
            score = 2 * int(talk[p] >= midpoint) + 2 * int(not votes[p])
            if p in claims:
                score -= 8
            if p in whites and state.day <= 2:
                score -= 2
            return score

        return sorted(fresh(state, pid, candidates), key=information, reverse=True)
    if role != RoleName.HUNTER:
        return []
    last = next((v.target_id for v in reversed(state.guard_records) if v.hunter_id == pid), None)
    early = state.day <= 2

    def protection(p: str) -> int:
        kind = claims.get(p)
        weight = (
            {
                RoleName.SEER: 5 if early else 3,
                RoleName.MEDIUM: 3,
                RoleName.FREEMASON: 1 if early else 3,
            }.get(kind, 0)
            if kind
            else 0
        )
        if kind == RoleName.MEDIUM:
            blacks = {
                r.target_id
                for r in state.public_result_claims
                if r.claimant_id == p and r.result_type == "medium" and r.is_werewolf
            }
            if len(blacks) >= 2:
                weight -= 3
        return weight + 3 * int(p in trusted) + int(p == last)

    return sorted(candidates, key=protection, reverse=True)


def guidance(state: GameState, pid: str) -> str:
    role = state.players[pid].role
    if role not in (RoleName.SEER, RoleName.MEDIUM, RoleName.HUNTER, RoleName.FREEMASON):
        return ""
    names = {p: x.name for p, x in state.players.items()}
    notes = ["【自分用。作戦や相談内容は伏せる】"]
    night = state.phase == Phase.NIGHT
    if role == RoleName.SEER:
        if night and state.day:
            notes.append(
                "票が入らず発言のある灰と、対抗の囲い候補を比較。明日吊れる位置より、色で他の人の見方も変わる相手を優先。"
            )
        elif not night:
            notes.append(
                "判定を先に伝え、占った時点の発言か票に理由を結びつける。白でも狂人はあり得る。"
            )
    elif role == RoleName.MEDIUM:
        results = [r for r in state.medium_records if r.medium_id == pid]
        if not results:
            return ""
        result = results[-1]
        votes = [v for v in state.vote_records if v.day == result.day and v.round == 1]
        voters = [
            names[v.voter_id]
            for v in votes
            if v.target_id == result.target_id and state.players[v.voter_id].alive
        ]
        notes.append("未報告の判定は先に。報告済みなら繰り返さず票と照合。")
        if voters:
            notes.append(f"{names[result.target_id]}への初回票（生存者）：{'、'.join(voters)}。")
        notes.append(
            "黒への票も身内票を除外しない。"
            if result.is_werewolf
            else "白への投票を狼要素と決めつけず誘導と追随を区別。"
        )
        if len({r.target_id for r in results if r.is_werewolf}) >= 2:
            notes.append("狼を2人処刑済み。最後の狼を吊る前に狐の生存を検討。")
        for v in state.public_result_claims:
            if (
                v.result_type == "seer"
                and v.target_id == result.target_id
                and v.is_werewolf != result.is_werewolf
            ):
                notes.append(f"{names[v.claimant_id]}の占い判定と自分の霊結果は矛盾。")
    elif role == RoleName.HUNTER:
        history = [
            f"{v.day}夜{names[v.target_id]}" for v in state.guard_records if v.hunter_id == pid
        ]
        if history:
            notes.append("実護衛履歴：" + "、".join(history) + "。平和でも狐噛みかもしれない。")
        if night:
            notes.append(
                "真目の占いを失う損失を重視。霊結果が鍵なら霊も比較。"
                if state.day <= 2
                else "継続護衛と、霊・共有・確定白に護衛を移す利点を比較。"
            )
        else:
            notes.append(
                "原則潜伏。指定や対抗出現でCOする場合だけ実履歴を示す。護衛成功を断言しない。"
            )
    else:
        if night:
            notes.append("相方の候補と別の候補を比較。狩人CO時の変更先と翌日の進行を相談。")
        elif state.day == 1:
            notes.append("初手黒などの例外がなければグレランで票を残す。相方を吊り候補にしない。")
        else:
            notes.append(
                "仮指定と変更先を分け、COと反論を確認して本指定。相方と公開済みの役職を灰扱いしない。"
            )
    return "".join(notes) if len(notes) > 1 else ""
