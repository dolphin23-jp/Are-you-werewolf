"""Fit public speech tendencies; never store identities or quotes. Run from backend."""

import csv
import hashlib
import importlib
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from app.ai.speech_context import situation
from app.engine.roles import RoleName as R

sys.path.insert(0, str(Path(__file__).parent / "longitudinal"))
parse = importlib.import_module("analyze").parse


def examples(
    root: Path, manifest: str, seen: set[str]
) -> Iterator[tuple[str, str, tuple[int, int]]]:
    with (root / manifest).open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    for row in rows:
        n = row["id"]
        assert n not in seen
        seen.add(n)
        raw = (root / "private" / ("log" + n)).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        detail: dict[int, tuple[object, dict[str, str], list[tuple[str, str]]]] = {}
        parse(int(n), raw.decode(), detail)
        claims: dict[str, R] = {}
        for d, (_, roles, msgs) in sorted(detail.items()):
            history: list[tuple[str, str]] = []
            for author, line in msgs:
                t = unicodedata.normalize("NFKC", line)
                key = situation(
                    d - 1,
                    len(roles),
                    claims.get(author),
                    author,
                    [s for a, s in history[-6:] if a != author],
                    len(history),
                )
                history.append((author, line))
                m = re.match(r"^[【「!]*(占い?師?|霊能|霊媒|共有者?|狩人)CO", t, re.I)
                if m:
                    claims[author] = {
                        "占": R.SEER,
                        "霊": R.MEDIUM,
                        "共": R.FREEMASON,
                        "狩": R.HUNTER,
                    }[m[1][0]]
                    continue
                if re.match(r"^(?:指定(?:先)?[:は→]?|おはよう[!。]*$|おは[!。]*$)", t) or re.search(
                    r"CO|[●〇○◯]", t, re.I
                ):
                    continue
                if "?" in t:
                    kind = 0
                elif re.search("吊|指定|決め打|グレラン|ロラ|飼い", t):
                    kind = 1
                elif re.search("怪し|疑|人外|真目|偽|村目|狼目|白い|黒い|信用|真切", t):
                    kind = 2
                else:
                    kind = 3
                yield n, key, (int(len(line) <= 15), kind)


def fit(train: Path, test: Path, out: Path) -> None:
    seen: set[str] = set()
    table: defaultdict[str, Counter[int]] = defaultdict(Counter)
    for _, k, (short, kind) in examples(train, "selection.csv", seen):
        for key in (k, k.split("/")[0]):
            table[key][kind] += 1
            table[key][4] += short
    assert len(seen) == 230

    def probs(k: str) -> list[float]:
        counts = table[k]
        v = [counts[i] for i in range(5)]
        n = sum(v[:4])
        if "/" not in k:
            return [x / n for x in v]
        parent = probs(k.split("/")[0])
        return [(x + 120 * p) / (n + 120) for x, p in zip(v, parent, strict=True)]

    data = {k: tuple(round(x, 5) for x in probs(k)) for k in sorted(table)}
    losses: defaultdict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    for game, k, (short, kind) in examples(test, "archive.csv", seen):
        v = losses[game]
        v[4] += 1
        for i, key in enumerate([k.split("/")[0], k]):
            p = data.get(key, data[k.split("/")[0]])
            v[i] -= math.log(p[kind])
            v[i + 2] += (p[4] - short) ** 2
    assert len(seen) == 330
    print("train", sum(sum(table[k][j] for j in range(4)) for k in data if "/" not in k))
    print("validation", len(losses), list(map(sum, zip(*losses.values(), strict=True))))
    print("better games", [sum(x[i + 1] < x[i] for x in losses.values()) for i in (0, 2)])
    out.write_text(
        '"""230 games. Question, execution, read, other; marginal short share."""\n\nRATES = '
        + repr(data)
        + "\n"
    )


if __name__ == "__main__":
    train, test, out = map(Path, sys.argv[1:])
    fit(train, test, out)
