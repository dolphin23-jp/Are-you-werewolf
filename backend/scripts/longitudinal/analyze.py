"""Offline validation and aggregation. No player names or raw text in output."""

import csv
import html
import re
import unicodedata
from collections import Counter


def clean(x):
    return re.sub(r"\s+", "", html.unescape(re.sub("<[^>]*>", "", x)))


def need(value, reason):
    if not value:
        raise ValueError(reason)


def parse(n, s, detail=None, rolepage=None):
    from join_pages import join, validate

    if rolepage is not None:
        s, win_role, survivors = join(n, s, rolepage)
        if detail is None:
            detail = {}
    title = re.search(r"<title>No\.(\d+)「(.*?)」村</title>", s)
    need(
        title and int(title[1]) == n and "</html>" in s.lower(),
        "HTML不完全・番号不一致",
    )
    name = unicodedata.normalize("NFKC", title[2])
    need("村7/狼3/占1/霊1/狂1/狩1/共2/狐1" in s[:10000], "配役違い")
    need(
        not re.search(
            "RP|身内|特殊|探偵|ニコ生|ダンガン|縛り村|大喜利|配役安価|クイズ|リア狂|交流戦",
            name,
            re.I,
        ),
        "普通村対象外・要確認",
    )
    need("突然死しました" not in s, "突然死")
    win = re.search(r'class="result">「<span[^>]*>(.*?)</span>」陣営の勝利です', s)
    need(rolepage is not None or win, "勝敗未確認（引分含む）")
    phases = re.split(r'<div class="d12150">([^<]+)</div>', s)
    days = []
    for key, body in zip(phases[1::2], phases[2::2], strict=True):
        m = re.fullmatch(r"(\d+)日目 昼", key)
        if not m:
            continue
        day = int(m[1])
        votes = []
        roles = {}
        for block in re.findall(
            r'class="cv">\d+日目\s*投票結果.*?<tbody>(.*?)</tbody>', body, re.S
        ):
            rows = re.findall(
                r"<tr><td>\[(.)\]<span[^>]*>(.*?)</span></td><td>(.*?)</td><td>投票先\s*→\s*\[(.)\]<span[^>]*>(.*?)</span></td></tr>",
                block,
                re.S,
            )
            need(len(rows) == block.count("投票先") > 0, "投票形式")
            v = {a: b for _, a, _, _, b in rows}
            need(len(v) == len(rows) and set(v.values()) <= v.keys(), "投票者不一致")
            counts = Counter(v.values())
            need(
                all(clean(x) == str(counts[a]) + "票" for _, a, x, _, _ in rows),
                "得票数不一致",
            )
            roles.update({a: role for role, a, _, _, _ in rows})
            need(
                all(roles[b] == target_role for _, _, _, target_role, b in rows),
                "投票配役不一致",
            )
            votes.append(v)
        votes.reverse()
        need(votes and len(votes) == body.count("投票結果<br>"), "投票欠損")
        for v in votes[:-1]:
            counts = Counter(v.values())
            need(list(counts.values()).count(max(counts.values())) >= 2, "再投票順序")
        first = votes[0]
        need(all(v.keys() == first.keys() for v in votes), "再投票人数")
        messages = re.findall(
            r"""<td class="cn" onClick="gloss\('(\d+)'\)"[^>]*>\s*(\d+)"""
            r"""(<span[^\n]*?</span>)</td><td class="cc">(.*?)</td>""",
            body,
            re.S,
        )
        need(messages, "公開発言なし")
        need(
            all(any(clean(a) == clean(label) for a in first) for _, _, label, _ in messages),
            "発言者不一致",
        )
        if detail is not None:
            detail[day] = (
                votes,
                roles,
                [(clean(a), clean(t)) for _, _, a, t in reversed(messages)],
            )
        need(len({clean(a) for a in first}) == len(first), "同名座席")
        days.append(dict(day=day, seats=len(first)))
    days.reverse()
    need(days and [x["day"] for x in days] == list(range(2, 2 + len(days))), "日付欠損")
    need(days[0]["seats"] in (15, 16), "初日人数")
    if rolepage is not None:
        validate(detail, survivors, clean)
        return win_role, days
    return clean(win[1]), days


def save(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
