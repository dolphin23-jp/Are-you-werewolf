"""Compare previously recorded, fixed-seat trajectories without model calls."""

import csv
from collections import defaultdict
from pathlib import Path
from random import Random


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pct(a, n):
    return f"{a / n:.1%} ({a}/{n})" if n else "—"


def load(path):
    r = read(path)
    return {(x["id"], x["day"], x["profile"]): x for x in r}


old, new = [load(x + "/history.csv") for x in ["before", "after"]]
assert len(old) == len(new) == 4550 and old.keys() == new.keys()
assert all(
    all(v[k] == new[i][k] for k in ["seat", "size", "call", "human", "actual_wolves", "stated"])
    for i, v in old.items()
)
human = [v for k, v in old.items() if k[2] == "human"]
assert human == [v for k, v in new.items() if k[2] == "human"]
groups = [[v for k, v in data.items() if k[2] != "human"] for data in [old, new]]
games = sorted({r["id"] for r in human})
assert len(games) == 100


def live(r):
    return r["available"] == "1"


def wrong(r):
    return live(r) and r["old_role"] in {"村", "共", "霊", "占", "狩"}


def change(r):
    return r["target"] != r["prev"]


def stay(r):
    return not change(r)


def wolf(r):
    return r["role"] == "狼"


def opportunity(r):
    return live(r) and r["call"] and r["call"] != r["prev"]


def moved(r):
    return r["target"] == r["call"]


metrics = [
    ("前日の候補を変更", live, change),
    ("村陣営への票を継続", wrong, stay),
    ("素村への票を継続", lambda r: live(r) and r["old_role"] == "村", stay),
    ("狼への票を継続", lambda r: live(r) and r["old_role"] == "狼", stay),
    ("別候補の提案に移行", opportunity, moved),
    ("前日候補への提案で継続", lambda r: live(r) and r["call"] == r["prev"], stay),
    ("変更先が狼", lambda r: live(r) and change(r), wolf),
    ("村陣営から狼へ修正", wrong, wolf),
    ("初回票が狼", lambda r: True, wolf),
]


def count(seq, cond, fn):
    case = [x for x in seq if cond(x)]
    return sum(fn(x) for x in case), len(case)


rng = Random(96)
out = [
    "# 17A 固定席100村の再評価",
    "",
    "同じ650昼の人間票と6人格各650件を使用。実際の処刑・襲撃は固定。変更前は前回の保存履歴とバイト単位で一致。",
    "",
    "|指標|人間|変更前|変更後|前後差 pt|差の95%区間 pt|",
    "|---|---:|---:|---:|---:|---:|",
]


def split(seq):
    d = defaultdict(list)
    for x in seq:
        d[x["id"]].append(x)
    return d


by = list(map(split, groups))
for name, c, f in metrics:
    vals = [count(seq, c, f) for seq in [human, *groups]]
    stats = [(*count(by[0][g], c, f), *count(by[1][g], c, f)) for g in games]
    boot = []
    for _ in range(3000):
        a, b, x, y = map(sum, zip(*rng.choices(stats, k=100), strict=True))
        if b * y:
            boot.append(100 * (x / y - a / b))
    boot.sort()
    (a, b), (x, y) = vals[1:]
    out.append(
        "|"
        + name
        + "|"
        + "|".join(pct(*z) for z in vals)
        + f"|{100 * (x / y - a / b):+.1f}|{boot[75]:+.1f} ～ {boot[-76]:+.1f}|"
    )
out += [
    "",
    "## 人格別の変化（前 → 後）",
    "",
    "|人格|候補変更|村陣営票を継続|別候補の提案に移行|初回票が狼|",
    "|---|---:|---:|---:|---:|",
]
labels = {
    "evidence_driven": "証拠重視",
    "conformist": "協調",
    "sceptic": "懐疑",
    "stubborn": "頑固",
    "cautious": "慎重",
    "impulsive": "即断",
}
assert set(labels) == {r["profile"] for r in groups[0]}
for profile, label in labels.items():
    out.append(
        "|"
        + label
        + "|"
        + "|".join(
            " → ".join(
                pct(*count([r for r in group if r["profile"] == profile], c, f)).split()[0]
                for group in groups
            )
            for _, c, f in [metrics[i] for i in (0, 1, 4, 8)]
        )
        + "|"
    )
out += [
    "",
    "## 機会の違いを考慮した確認",
    "",
    "前後で同じ人格が前日に同じ生存者へ投票した場合に限定。",
]
for i in (0, 1, 3, 4):
    name, c, f = metrics[i]
    keys = [k for k, v in old.items() if k[2] != "human" and c(v) and v["prev"] == new[k]["prev"]]
    out.append(
        "- "
        + name
        + "　"
        + " → ".join(pct(sum(f(data[k]) for k in keys), len(keys)) for data in [old, new])
    )
out += [
    "",
    "提案信号を外すと他者の提案先を選ばなかった件数（提案先に移行したうち）　"
    + " → ".join(
        pct(
            *count(
                seq,
                lambda r: opportunity(r) and moved(r),
                lambda r: r["without_call"] != r["target"],
            )
        )
        for seq in groups
    ),
    "",
    "本人の人間票との一致　"
    + " → ".join(
        pct(*count(seq, lambda r: True, lambda r: r["target"] == r["human"])) for seq in groups
    ),
    "",
    "前日の投票先が生存している場合のみ変更可能とした。死亡で強制された変更は除外。人間の内心や説得の因果は不明。村陣営は村・占・霊・狩・共。提案先は本人を除く公開発言からの単独最多の吊り提案で、共有COの指定は2倍。区間は同じ村を前後セットで3,000回復元抽出。既知の100村による調整と生存者選択の偏りは含まない。",
]
Path("comparison.md").write_text("\n".join(out) + "\n")
