"""Read anonymised histories; compare only opportunities with a live incumbent."""

import json
from collections import defaultdict
from pathlib import Path
from random import Random

from analyze import save
from cohorts import read

rows = read("history.csv")
groups = defaultdict(list)
games = [r["id"] for r in read("archive.csv")]
assert set(games) == {x["id"] for x in rows} and len(games) == 100
for r in rows:
    groups[r["profile"]].append(r)
    if r["profile"] != "human":
        assert abs(sum(json.loads(r["worlds"]).values()) - 1) < 0.00001
human = groups.pop("human")
ai = [r for seq in groups.values() for r in seq]
assert len(groups) == 6
for seq in [human, *groups.values()]:
    last = {}
    assert len(seq) == len(human)
    for r, h in zip(seq, human, strict=True):
        assert all(r[k] == h[k] for k in ("id", "day", "seat", "human", "call"))
        prev = last.get(r["id"])
        if prev:
            assert prev["target"] == r["prev"] and prev["seat"] == r["seat"]
            assert int(prev["day"]) + 1 == int(r["day"])
        else:
            assert r["day"] == "2" and not r["prev"]
        last[r["id"]] = r


def live(x):
    return x["available"] == "1"


def switched(x):
    return x["prev"] != x["target"]


def opportunity(x):
    return live(x) and x["call"] and x["call"] != x["prev"]


def adopted(x):
    return x["call"] == x["target"]


def keep(x):
    return not switched(x)


def counts(seq, cond, event):
    selected = [x for x in seq if cond(x)]
    return sum(bool(event(x)) for x in selected), len(selected)


def fmt(pair):
    a, n = pair
    return f"{a / n:.1%} ({a}/{n})" if n else "—"


metrics = [
    ("前日の候補から変更", live, switched),
    ("村陣営への票を継続", lambda x: live(x) and x["old_role"] in village, keep),
    ("素村への票を継続", lambda x: live(x) and x["old_role"] == "村", keep),
    ("狼への票を継続", lambda x: live(x) and x["old_role"] == "狼", keep),
    ("別候補への提案に移動", opportunity, adopted),
    ("提案先が前日候補と同じとき継続", lambda x: live(x) and x["call"] == x["prev"], keep),
    ("変更先が狼", lambda x: live(x) and switched(x), lambda x: x["role"] == "狼"),
    (
        "村陣営から狼へ修正",
        lambda x: live(x) and x["old_role"] in village,
        lambda x: x["role"] == "狼",
    ),
    ("初回票が狼", lambda x: True, lambda x: x["role"] == "狼"),
]
village = {"村", "占", "霊", "狩", "共"}
out = [
    "# 17A 100村・固定席の追体験",
    f"人間 {len(human)}昼、AI {len(ai)}件。"
    "各村で最も長く生存した素村1席を選択し、6人格で同じ席を追跡。初回票を比較。",
    "",
    "|観測指標|人間|AI延べ|差（pt）|村単位95%区間（pt）|",
    "|---|---:|---:|---:|---:|",
]
rng = Random(96)


def bygame(seq):
    d = defaultdict(list)
    for r in seq:
        d[r["id"]].append(r)
    return d


hg, ag = map(bygame, (human, ai))
raw = []
for name, cond, event in metrics:
    a, b = counts(human, cond, event), counts(ai, cond, event)
    parts = [(*counts(hg[g], cond, event), *counts(ag[g], cond, event)) for g in games]
    boot = []
    for _ in range(3000):
        u, v, w, z = map(sum, zip(*rng.choices(parts, k=100), strict=True))
        if v * z:
            boot.append(100 * (w / z - u / v))
    boot.sort()
    gap = 100 * (b[0] / b[1] - a[0] / a[1])
    out.append(
        f"|{name}|{fmt(a)}|{fmt(b)}|{gap:+.1f}|"
        f"{boot[len(boot) // 40]:+.1f} ～ {boot[len(boot) * 39 // 40]:+.1f}|"
    )
    for k, seq in [("human", human), *groups.items()]:
        hits, total = counts(seq, cond, event)
        raw.append(dict(metric=name, profile=k, hits=hits, total=total))
save("metrics.csv", raw)
out += [
    "",
    "## 人格別",
    "",
    "|人格|変更|村陣営への継続|提案先に変更|変更先が狼|",
    "|---|---:|---:|---:|---:|",
]
for k, seq in [("human", human), *groups.items()]:
    out.append(
        "|" + k + "|" + "|".join(fmt(counts(seq, *metrics[i][1:])) for i in (0, 1, 4, 6)) + "|"
    )
out += [
    "",
    "## 提案の影響と発言の照合",
    "",
    "AIで別候補への提案に移ったうち、直接加点を除くとその候補を選ばなかった割合は "
    + fmt(
        counts(
            ai, lambda x: opportunity(x) and adopted(x), lambda x: x["target"] != x["without_call"]
        )
    )
    + "。",
    "本人の明示的な吊り提案と本人の初回票の一致は "
    + fmt(counts(human, lambda x: x["stated"], lambda x: x["target"] == x["stated"]))
    + "。AIの発言は生成していない。",
    "",
    "## 読み方",
    "",
    "前日の候補が生きている場合だけ、自発的な変更・継続の機会に数えた。村陣営は村・占・霊・狩・共。役職の真相は採点用で、投票の意図や内心は観測できない。",
    "提案は本人を除く当日の短い吊り提案・指定を発言者別に集約し、共有CO者の指定を2倍とした単独最多先。票先変更との関連を測る。人間が発言に説得された因果関係は不明。AIの比較では直接加点だけを除き、他の発言やCOは維持。",
    "同じ村の全日・全人格をまとめて復元抽出し、3,000回の差の中央95%を表示。人間とAIでは前日の候補が異なるため機会数が異なる。区間は生存者選択、抽出漏れ、既存の調整による偏りを含まない。",
    "実際の処刑・襲撃は固定。AIは票を変えても翌日の生存者を変えない。本人以外の再投票も履歴に保持するが、各AI自身の票は初回の一票のみ。",
]

matched = defaultdict(list)
for seq in groups.values():
    for h, a in zip(human, seq, strict=True):
        if live(h) and h["prev"] == a["prev"]:
            matched[h["id"], h["day"]].append(a)
out += [
    "",
    "## 前日の投票先が一致した場合",
    "",
    "前日の投票先が同じで、その候補が引き続き生きている局面に限定。各昼で該当する人格の平均を取り、人間1人と比較した。少数の局面に限られる。",
    "",
    "|指標|昼数|人間|AI|",
    "|---|---:|---:|---:|",
]
for label, cond, event in (metrics[0], metrics[1], metrics[3], metrics[4]):
    days = [h for h in human if cond(h) and (h["id"], h["day"]) in matched]
    if days:
        avg = sum(
            sum(event(a) for a in g) / len(g) for g in (matched[h["id"], h["day"]] for h in days)
        ) / len(days)
        out.append(f"|{label}|{len(days)}|{sum(event(h) for h in days) / len(days):.1%}|{avg:.1%}|")
Path("memory.md").write_text("\n".join(out) + "\n")
