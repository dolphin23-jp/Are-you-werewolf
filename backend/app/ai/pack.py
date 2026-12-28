"""Standard 17A. Team plans are private, ballots and COs are public."""

from __future__ import annotations

import random
import re
from collections import Counter

from app.ai.deception import WolfDeceptionAssignment
from app.engine.phases import Phase
from app.engine.roles import RoleName
from app.engine.state import ChatChannel, GameState


def cover(seed: int | None, role: RoleName) -> RoleName | None:
    # Separate draws: neither independent actor can coordinate with the pack.
    counts = {RoleName.MADMAN: (71, 14, 32), RoleName.FOX: (11, 7, 103)}
    return random.Random(None if seed is None else f"{seed}:cover:{role}").choices(
        [RoleName.SEER, RoleName.MEDIUM, None], weights=counts[role], k=1
    )[0]


def deal(ids: list[str], seed: int | None) -> WolfDeceptionAssignment:
    rng = random.Random(None if seed is None else f"{seed}:pack")
    order = ids.copy()
    rng.shuffle(order)
    # Joint counts, including seven medium-only tables missed by the old deal.
    n = rng.randrange(130)
    roles = {}
    if n < 97 and order:
        roles[order[0]] = RoleName.SEER
    if n < 8 and len(order) > 1:
        roles[order[1]] = RoleName.MEDIUM
    elif 97 <= n < 104 and order:
        roles[order[0]] = RoleName.MEDIUM
    pattern, label = {
        (): ("gamma", "全潜伏"),
        (RoleName.SEER,): ("alpha", "偽占い1+潜伏2"),
        (RoleName.MEDIUM,): ("beta", "偽霊媒1+潜伏2"),
        (RoleName.SEER, RoleName.MEDIUM): ("delta", "偽占い1+偽霊媒1+潜伏1"),
    }[tuple(roles.values())]
    return WolfDeceptionAssignment(pattern, label, roles, [p for p in order if p not in roles])


def pressure(state: GameState, faker: str, night: int) -> str | None:
    # Conservative choice: do not spend the last partner or contradict a result.
    wolves = [p.player_id for p in state.players_by_role(RoleName.WEREWOLF) if p.alive]
    if len(wolves) < 3 or night < 2 or faker not in wolves:
        return None
    prior = {
        r.target_id for r in state.public_result_claims if r.claimant_id == faker and r.day <= night
    }
    ballots = {v.voter_id: v.target_id for v in state.vote_records if v.day == night}
    counts = Counter(t for voter, t in ballots.items() if voter not in wolves)
    return next(
        (
            p
            for p, n in counts.most_common()
            if n >= 2 and p in wolves and p != faker and p not in prior
        ),
        None,
    )


def consent(state: GameState, faker: str, night: int) -> str | None:
    target = pressure(state, faker, night)
    if not target:
        return None
    name = state.players[target].name
    offered = False
    accepted = False
    for m in state.chat_log:
        if m.channel != ChatChannel.WOLF or m.day != night:
            continue
        text = m.content.strip().rstrip("。！!")
        if re.search("撤回|やめ|反対|中止|なし|無し|嫌|取り消|待って|やっぱ|切らない|切らず", text):
            offered = accepted = False
        elif m.author_id == target and text == "私に黒出しOK":
            offered = True
        elif offered and m.author_id == faker and text == f"{name}に黒出す":
            accepted = True
        elif m.author_id in (target, faker):
            offered = accepted = False
    return target if accepted else None


def night_job(state: GameState, pid: str, team: WolfDeceptionAssignment) -> str:
    faker = next((p for p, r in team.fake_role_by_player.items() if r == RoleName.SEER), None)
    if state.day == 0:
        duty = team.fake_role_by_player.get(pid)
        plan = {
            RoleName.SEER: "初手の色と囲いの要否を相談。",
            RoleName.MEDIUM: "霊媒COの時機と対抗が出た場合を相談。",
            None: "潜伏中に黒を受けた時の対応を相談。",
        }
        return "襲撃先は固定。" + plan[duty]
    if faker:
        partner = pressure(state, faker, state.day)
        if partner and pid in (partner, faker):
            name = state.players[partner].name
            if pid == partner:
                return "身内切りを望む時だけ「私に黒出しOK」とだけ返信。他は噛みを提案。"
            previous = [
                m
                for m in state.chat_log
                if m.day == state.day and m.channel == ChatChannel.WOLF and m.author_id == partner
            ]
            if previous and previous[-1].content.strip().rstrip("。！!") == "私に黒出しOK":
                return f"本人が希望。賛成なら「{name}に黒出す」とだけ返す。無理なら断る。"
    if pid == faker:
        return "仲間の噛み案に応じ、明日の占い先と色、呪殺時の対応を相談。既出判定と矛盾させない。"
    spoken = any(m.day == state.day and m.channel == ChatChannel.WOLF for m in state.chat_log)
    return (
        "先の案に賛否を示し、狐候補を残す危険か護衛リスクを一つ比較。噛み先を絞る。"
        if spoken
        else "占い即噛みと信用勝負を比較。狩人・狐の読みから今夜の噛み先を一人提案。"
    )


def tactics(state: GameState, pid: str, fake: RoleName | None) -> str:
    role = state.players[pid].role
    if role not in (RoleName.WEREWOLF, RoleName.MADMAN, RoleName.FOX):
        return ""
    claims = {
        c.player_id: c.claimed_role
        for c in state.co_declarations
        if state.players[c.player_id].alive
    }
    seers = [p for p, r in claims.items() if r == RoleName.SEER and p != pid]
    current = claims.get(pid, fake)
    verdicts = [
        r for r in state.public_result_claims if r.result_type == "seer" and r.claimant_id in seers
    ]
    notes = ["【非公開の作戦】"]
    if role == RoleName.WEREWOLF:
        known = {p.player_id for p in state.players_by_role(RoleName.WEREWOLF)}
        false_claims = {
            r.claimant_id
            for r in verdicts
            if r.claimant_id not in known and (r.target_id in known) != r.is_werewolf
        }
        if false_claims:
            names = "、".join(state.players[p].name for p in sorted(false_claims))
            notes.append(f"仲間の情報から{names}の判定は偽。狂人と狐を区別し、判明理由は伏せる。")
        if state.phase == Phase.NIGHT:
            notes.append("仲間の今夜の噛み案と護衛・狐の危険を照合。平和だけでは狐と断定しない。")
        else:
            if state.day == 1:
                notes.append("初日は仲間との距離作りよりグレラン生存を優先。")
            elif len(state.alive_ids()) <= 6:
                notes.append("終盤は仲間を失う票と狐勝ちの危険を比較し、組織票が必要か検討。")
            notes.append(
                "身内票と仲間への黒判定は別。指定・仲間との合意なく安全な仲間を吊りに行かない。"
            )
    elif role == RoleName.MADMAN:
        notes.append("狼は不明。対抗の白と投票から狼候補を二通り考え、囲いと誤爆のリスクを比較。")
        possible_cover = {
            r.target_id
            for r in verdicts
            if not r.is_werewolf and r.target_id != pid and state.players[r.target_id].alive
        }
        if possible_cover:
            names = "、".join(state.players[p].name for p in sorted(possible_cover))
            notes.append(f"他の占い候補の白は{names}。真の白と狼の囲いの両方を検討。")
        if len(state.alive_ids()) <= 5:
            notes.append(
                "狐生存と狼数を確認し、票を合わせて勝てる見込みがなければ狂人COを急がない。"
            )
        elif not current:
            notes.append("潜伏中は灰の推理で村に混ざり、狼候補への誘導に別の解釈を返す。")
    else:
        notes.append("占われず吊られない位置を探す。残狼次第で最後の狼吊りと狼半数の両筋を比較。")
        if not current:
            notes.append("基本は潜伏。指定された場合に限り、護衛履歴の辻褄が合うなら狩人COも比較。")
        false_seers = {r.claimant_id for r in verdicts if r.target_id == pid}
        if false_seers:
            names = "、".join(state.players[p].name for p in sorted(false_seers))
            notes.append(
                f"自分を占ったと主張する{names}は生存中の自分視点で偽。この理由は公開しない。"
            )
        seers = [p for p in seers if p not in false_seers]
        if not seers and not current:
            notes.append("真候補が見えなくても潜伏占いに注意。露骨な狼吊り誘導を避ける。")
        if seers:
            notes.append(
                "まだ真を切れない占い候補："
                + "、".join(state.players[p].name for p in seers)
                + "。予告と自分への判定で真偽を再評価。"
            )
    if current == RoleName.SEER:
        used = [
            state.players[r.target_id].name
            for r in state.public_result_claims
            if r.claimant_id == pid and r.result_type == "seer"
        ]
        notes.append("占い騙り。前日の票や発言から未判定の相手を選ぶ。二死体時は死体と判定を照合。")
        if used:
            notes.append("判定済み：" + "、".join(used))
    elif current == RoleName.MEDIUM:
        notes.append("霊媒騙り。処刑済みの人だけに結果を出し、残狼数と対抗の判定を照合。")
    return "".join(notes)
