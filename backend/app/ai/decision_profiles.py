"""A seat's stable preferences among plausible plays. No game state or role inputs."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from app.ai.personalities import Personality, assign_personalities
from app.ai.reasoning.belief.traits import (
    TRAIT_PROFILES,
    CognitiveTraits,
    assign_traits,
    profile_name,
)

PROFILE_VERSION = 1
ProfileMode = Literal["off", "matched", "guidance", "full"]


@dataclass(frozen=True)
class Preference:
    primary: str
    secondary: str
    focus: str
    reconsider: str


# Criteria, never sample lines or directives to choose a particular player.
PREFERENCES = {
    "冷静な論客": Preference(
        "evidence_driven", "sceptic", "判定と投票の時系列", "原文や訂正で矛盾が解消"
    ),
    "元気なムードメーカー": Preference(
        "impulsive", "conformist", "誰の発言から流れが変わったか", "賛同者が独立の根拠を示す"
    ),
    "慎重な観察者": Preference(
        "cautious", "evidence_driven", "日をまたぐ発言と票のずれ", "指定や手番の制約で説明できる"
    ),
    "自信家のリーダー": Preference(
        "stubborn", "impulsive", "自説から予測した次の展開", "予測が外れるか別案の安全性が明らか"
    ),
    "疑り深い探偵": Preference(
        "sceptic", "stubborn", "通説で得をする席や後付けの説明", "事前の予告や独立した裏付けがある"
    ),
    "優しい世話役": Preference(
        "conformist", "cautious", "弁明の機会が公平だったか", "答える機会を得ても論点を繰り返し移す"
    ),
    "皮肉屋の理系": Preference(
        "evidence_driven", "sceptic", "縄数と各視点の残り人数", "数え落とした死因や役職候補が判明"
    ),
    "熱血な正義漢": Preference(
        "impulsive", "stubborn", "集中した誘導に便乗して得をした人", "誘導前から同じ主張があった"
    ),
    "のんびり屋": Preference(
        "conformist", "cautious", "時間を置いても残る違和感", "別の日にも同じ行動が再発"
    ),
    "策略家": Preference(
        "sceptic", "evidence_driven", "選択後に敵が取れる最善の応手", "想定した応手が敵の損になる"
    ),
    "新人風の初々しさ": Preference(
        "conformist", "impulsive", "自分で確かめられる具体的な説明", "元発言と説明が違う"
    ),
    "ベテランの古参": Preference(
        "cautious", "stubborn", "定石を外したときの負け筋", "定石の前提が崩れる"
    ),
    "陽気なお調子者": Preference(
        "impulsive",
        "sceptic",
        "突かれた直後の返答と以前の主張の差",
        "過去の発言に一貫した理由がある",
    ),
    "無口な実務家": Preference(
        "evidence_driven", "cautious", "次の判定で切れる内訳", "判定役が翌朝残りにくい"
    ),
    "情熱的な扇動家": Preference(
        "stubborn", "conformist", "危険な票割れと賛同の広がり方", "自説が敵の票合わせに有利"
    ),
    "素朴な聞き手": Preference(
        "conformist", "evidence_driven", "最初の問いと答えの対応", "言い換え後に具体的な答えが出る"
    ),
    "長考する参謀": Preference(
        "cautious", "sceptic", "複数視点で負けにくい進行", "両視点を追うと逆に負ける分岐がある"
    ),
}

# Keep the existing weights and the number of seats of each type. Only the
# assignment changes. Each task gives a different meaning to the same tradeoff.
PROFILE_LABELS = {
    "evidence_driven": "証拠重視型",
    "conformist": "協調型",
    "sceptic": "懐疑型",
    "stubborn": "頑固型",
    "cautious": "慎重型",
    "impulsive": "直感型",
}

TRADEOFFS = {
    "evidence_driven": (
        "記録で検証できる根拠",
        "判定で絞れる内訳",
        "翌朝の検証に必要な役",
        "確定情報の増加を防ぐ効果",
    ),
    "conformist": (
        "独立した複数の指摘",
        "卓の対立が解ける判定",
        "村が頼る情報源",
        "仲間の方針との整合",
    ),
    "sceptic": (
        "通説で漏れた別解",
        "見過ごされた囲いや狐",
        "護衛を避けた裏の襲撃",
        "相手の予想を外す価値",
    ),
    "stubborn": (
        "まだ反証されていない仮説",
        "以前の疑いを検証できる先",
        "継続して信頼できる役",
        "進めてきた作戦の維持",
    ),
    "cautious": (
        "外した時の損失",
        "終盤まで判別困難な席",
        "失った場合の損失",
        "護衛や狐噛みで縄が増える危険",
    ),
    "impulsive": (
        "直近の変化を裏付ける事実",
        "急に立場を変えた席",
        "今日急に襲撃価値が増した席",
        "直近の信用変化を生かす好機",
    ),
}


@dataclass(frozen=True)
class DecisionProfile:
    persona: Personality
    kind: str

    @property
    def traits(self) -> CognitiveTraits:
        return TRAIT_PROFILES[self.kind]

    def guide(self, task: str) -> str:
        pref = PREFERENCES[self.persona.name]
        evidence, divine, guard, attack = TRADEOFFS[self.kind]
        action = {
            "discussion": (
                "plan_note.planに自分の見立て・根拠と「見直し条件」を簡記。"
                "suspectsの筆頭とexecution_targetは別でもよい。"
                "前回の条件を新事実と照合し、変化があればきっかけを残す。"
                "騙り中の本音は公開しない。"
            ),
            "vote": (
                "個人の疑い、進行上の吊り先、実際の票を区別。"
                "指定への追従だけで疑いを更新しない。発言数だけで決めず回答や反証を確認し、"
                "前の見立てと違う票なら理由を残す。"
            ),
            "divine": f"占い先は{divine}も比較。",
            "guard": f"護衛先は{guard}も比較。",
            "attack": f"襲撃先は{attack}も比較。",
            "wolf": f"仲間と相談し、{attack}も比較。",
            "shared": "相方と別案を比べ、次の指定で避ける負け筋を相談。",
        }[task]
        return (
            "【本人だけの判断基準】確定事実・反証・陣営の勝ち筋・公開義務を優先。"
            f"拮抗時の着眼点は{pref.focus}と{evidence}。見直す例は「{pref.reconsider}」。"
            f"{action}基準自体は読み上げない。"
        )


def assign_profiles(
    ids: Sequence[str], seed: int | None, *, match: bool = True
) -> dict[str, DecisionProfile]:
    personas = assign_personalities(list(ids), seed)
    original = {pid: profile_name(t) for pid, t in assign_traits(ids, seed).items()}
    if not match:
        return {pid: DecisionProfile(personas[pid], original[pid]) for pid in ids}
    return match_profiles(personas, list(original.values()), seed)


def match_profiles(
    personas: Mapping[str, Personality], pool: Sequence[str], seed: int | None
) -> dict[str, DecisionProfile]:
    """Maximise coverage first, then primary matches. At most 4**6 states for 17A."""
    seats = sorted(personas)
    counts = Counter(pool)
    kinds = sorted(counts)
    rng = random.Random(f"{seed}:profile-ties")
    rng.shuffle(seats)
    rng.shuffle(kinds)

    @lru_cache(None)
    def best(remaining: tuple[int, ...]) -> tuple[int, tuple[str, ...]]:
        index = len(seats) - sum(remaining)
        if index == len(seats):
            return 0, ()
        pref = PREFERENCES[personas[seats[index]].name]
        winner: tuple[int, tuple[str, ...]] = (-1, ())
        for i, kind in enumerate(kinds):
            if not remaining[i]:
                continue
            score, tail = best(remaining[:i] + (remaining[i] - 1,) + remaining[i + 1 :])
            if kind in (pref.primary, pref.secondary):
                score += len(seats) + 1 + int(kind == pref.primary)
            if score > winner[0]:
                winner = score, (kind, *tail)
        return winner

    _, chosen = best(tuple(counts[k] for k in kinds))
    best.cache_clear()
    return {
        pid: DecisionProfile(personas[pid], kind) for pid, kind in zip(seats, chosen, strict=True)
    }
