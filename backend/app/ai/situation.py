"""Private standard-mode comparisons using only standing claims and closed ballots."""

from collections import Counter

from app.ai.ballot_counts import COUNTS
from app.ai.reasoning.belief.traits import CognitiveTraits
from app.engine.phases import Phase
from app.engine.roles import RoleName as R
from app.engine.state import GameState


def repeat_prior(role: R, size: int, supported: bool) -> float:
    i = (0 if size >= 12 else 2 if size >= 7 else 4) + int(supported)
    hits, n = COUNTS[role][i]
    # Pool sparse samples toward the same stage and vote split, across roles.
    pooled = sum(row[i][0] for row in COUNTS.values()) / sum(row[i][1] for row in COUNTS.values())
    return (hits + 30 * pooled) / (n + 30)


def guidance(state: GameState, pid: str, traits: CognitiveTraits, trust: dict[str, float]) -> str:
    alive = state.alive_ids()
    role = state.players[pid].role
    size = len(alive)
    day = state.day if state.phase in (Phase.NIGHT, Phase.RUNOFF) else state.day - 1
    counts = Counter({v.voter_id: v.target_id for v in state.vote_records if v.day == day}.values())
    claims = {c.player_id: c.claimed_role for c in state.co_declarations if c.player_id in alive}
    seers = [p for p, r in claims.items() if r == R.SEER]
    shared = R.FREEMASON in claims.values()
    if not counts and not claims:
        return ""
    notes = [f"非公開・残り{size}人。"]
    if size <= 11:
        if shared:
            notes.append(
                "共有COあり。指定の根拠を自分の本命と照合。"
                if traits.conformity >= 1
                else "共有COあり。指定で救われる候補も検討。"
            )
        else:
            notes.append("共有CO不在。票が割れた場合の次善案を考える。")
    if seers:
        notes.append(
            "占COの直近最終被票："
            + "、".join(f"{state.players[p].name}{counts[p]}票" for p in seers)
            + "。被票は真偽を決めない。"
            if counts
            else f"占CO{len(seers)}人。"
        )
        for p in sorted(
            (p for p in seers if p != pid), key=lambda p: abs(trust.get(p, 0)), reverse=True
        ):
            value = trust.get(p, 0)
            if not value:
                break
            name = state.players[p].name
            if value > 0 and counts[p]:
                notes.append(f"自分は{name}を信用寄り。被票の理由が判定を覆すか確認。")
            elif value < 0 and counts and not counts[p]:
                notes.append(f"自分は無票の{name}に懐疑的。疑いの根拠と反例を比較。")
            else:
                continue
            break
        results = state.public_result_claims
        conflict = next(
            (
                (a, b)
                for a in results
                for b in results
                if a.result_type == "seer"
                and a.claimant_id in seers
                and b.result_type == "medium"
                and claims.get(b.claimant_id) == R.MEDIUM
                and a.target_id == b.target_id
                and a.is_werewolf != b.is_werewolf
            ),
            None,
        )
        if conflict:
            a, b = conflict
            notes.append(
                f"{state.players[a.target_id].name}への{state.players[a.claimant_id].name}と"
                f"{state.players[b.claimant_id].name}の公表判定は不一致。両真を前提にしない。"
            )
        if any(counts[p] for p in seers):
            notes.append(
                "疑いが続く根拠を再点検。"
                if traits.trust_sensitivity >= 1 and not traits.contrarianism
                else "信用落としの誘導も検討。"
            )
    else:
        notes.append("占CO不在。過去の白も発言と票で再評価。")
    notes.append(
        {
            R.VILLAGER: "占い候補別に投票先が変わるか比較。"
            if len(seers) > 1
            else "霊COの判定と投票順を照合。"
            if R.MEDIUM in claims.values()
            else "票替えで助かった人の翌日の誘導を追う。",
            R.SEER: "信用が争点。対抗と判定が割れた時に情報が増す先を比較。"
            if counts[pid] or len(seers) > 1
            else "無票で吊りにくい灰の色を優先検討。",
            R.MEDIUM: "死亡者への票と霊結果から占い候補の主張を検算。"
            if seers
            else "霊結果を起点に身内票と救出票を区別。",
            R.HUNTER: "占い候補の被票と噛まれる価値を分け、真抜きに備える。"
            if seers
            else "共有候補と意見噛みされそうな灰の護衛価値を比較。"
            if shared
            else "次の吊り先を左右する発言者への噛みを読む。",
            R.FREEMASON: "票割れを防ぐ指定と反対理由の確認を優先。"
            if size <= 11
            else "指定前に自発的な投票希望を集める。",
            R.WEREWOLF: "仲間が指定圏なら救出と切りの損得を夜の合意と照合。"
            if size <= 11
            else "安全な仲間への身内票を急がない。",
            R.MADMAN: "占い候補の信用低下が狼騙りを巻き込む危険を検討。"
            if seers
            else "狼位置を決め打たず、票割れの利用を検討。",
            R.FOX: "信用の低い占い候補も真なら呪殺の脅威。"
            if seers
            else "占い不在と決めず、狼を吊り切れる票順を探る。",
        }[role]
    )
    return "".join(notes)
