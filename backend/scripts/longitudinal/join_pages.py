"""Validate a public daytime page against its separately saved final roster."""

import html
import re
from collections import Counter


def join(n, s, rolepage):
    title = re.search(r"<title>(No\.(\d+)「.*?」村) - 役職非表示のログ</title>", s)
    assert (
        title and int(title[2]) == n and f"<title>{title[1]} - 霊話のみのログ</title>" in rolepage
    )
    assert "</html>" in rolepage.lower() and "突然死しました" not in rolepage

    def roster(page):
        return re.findall(
            r'<td class="name(?: dv)?">(?:<a [^>]+>)?<span class="([^"]+)">([^<]+)</span>', page
        )

    labels = roster(rolepage)
    names = [v for c, v in labels]
    assert labels == roster(s) and len(set(names)) == len(names) == 17
    roles = {
        "村人": "村",
        "人狼": "狼",
        "妖狐": "狐",
        "占い師": "占",
        "霊能": "霊",
        "狂人": "狂",
        "共有": "共",
        "狩人": "狩",
    }
    data = re.findall(r'<td class="val( dv)?">(?:(?!</td>).)*?<span class="oc0.">([^<]+)', rolepage)
    cards = {p: roles[re.sub(r"\s+", "", v)] for p, (_, v) in zip(names, data, strict=True)}
    assert Counter(cards.values()) == Counter("村村村村村村村狼狼狼狐狂占霊共共狩")
    survivors = {p for c, p in labels if c != "dead"}
    alive = Counter(cards[p] for p in survivors)
    assert survivors and (alive["狼"] == 0 or 2 * alive["狼"] >= len(survivors) - alive["狐"])
    winner = "妖狐" if alive["狐"] else ("人狼" if alive["狼"] else "村人")

    # Add actual roster labels only to vote-table spans. The game only sees anonymous IDs.
    def attach(m):
        return m[1] + "[" + cards[m[3]] + "]" + m[2]

    s = re.sub(r'(<tr><td>|投票先\s*→\s*)(<span class="name">([^<]+)</span>)', attach, s)
    s = s.replace(title[0], f"<title>{title[1]}</title>")
    return s, winner, {html.unescape(p) for p in survivors}


def validate(detail, survivors, clean):
    prev = None
    for _day, (votes, roles, _msgs) in sorted(detail.items()):
        scores = Counter(votes[-1].values())
        p, hits = scores.most_common(1)[0]
        assert list(scores.values()).count(hits) == 1
        living = {clean(k) for k in roles}
        if prev is not None:
            assert living <= prev and len(prev - living) <= 2
        prev = living - {clean(p)}
    assert survivors <= prev and len(prev - survivors) <= 2
