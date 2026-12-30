"""Paired replay of pressure responses, without generating text."""

import math
import sys
from collections import Counter, defaultdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from replay_speech import RATES, adjusted, data, game, save

from app.ai.reaction_context import refined
from app.ai.reaction_rates import DELTAS


def run(games, out):
    out.mkdir(exist_ok=True)
    obs = defaultdict(Counter)
    for _, rows in games[:330]:
        for (key, _, kind, _, op, _), num in rows.items():
            if op:
                for k in (key, key.split("/")[0]):
                    obs[k][kind >= 0] += num

    def samples(part):
        for n, rows in part:
            for (key, events, kind, short, op, tags), num in rows.items():
                if not tags:
                    continue
                phase = key.split("/")[0]
                parent = obs[phase]
                v = obs[key]
                prob = (v[True] + 200 * parent[True] / sum(parent.values())) / (
                    sum(v.values()) + 200
                )
                old = adjusted(RATES.get(key, RATES[phase]), events, DELTAS)
                yield n, events, kind, short, op, tags, num, prob, old

    totals = defaultdict(Counter)
    for _, _events, k, short, op, tags, num, p, old in samples(games[:330]):
        for tag in tags:
            t = totals[tag]
            if k >= 0:
                t["lines"] += num
                t["short"] += num * short
                t["ask"] += num * (k == 0)
                t["push"] += num * (k == 1)
                for i in range(5):
                    t[i] += num * ((short if i == 4 else k == i) - old[i])
            if op:
                t["op"] += num
                t["turn"] += num * (k >= 0)
                t[5] += num * ((k >= 0) - p - old[5])
    # Shrink sparse groups and damp correlated observations.
    # Center proposal effects on the training mean to avoid counting pressure twice.
    pooled = sum((t for tag, t in totals.items() if tag.startswith("push:")), Counter())
    avg = pooled[1] / pooled["lines"]
    for tag, t in totals.items():
        t[0] = t[2] = t[3] = 0
        t[1] = (
            t[1] - avg * t["lines"] if tag.startswith(("push:", "partner:", "false_seer:")) else 0
        )
    weights = {
        tag: tuple(
            round(0.32 * t[i] / (t["lines"] + 250 if i < 5 else t["op"] + 1500), 7)
            for i in range(6)
        )
        for tag, t in sorted(totals.items())
    }
    (out / "pressure_rates.py").write_text("WEIGHTS = " + repr(weights) + "\n")
    save(
        out / "breakdown.csv",
        [
            dict(tag=tag, **{k: t[k] for k in "lines short ask push op turn".split()})
            for tag, t in totals.items()
        ],
    )
    groups = defaultdict(Counter)
    for n, events, k, short, op, tags, num, p, old in samples(games[330:]):
        new = refined(old, tags, weights)
        for event in ("false_seer", "partner", "both_groups"):
            if event != "both_groups" and event not in events:
                continue
            z = groups[n, event]
            z["lines"] += num * (k >= 0)
            z["op"] += num * op
            for prefix, row in [("old_", old), ("new_", new)]:
                if k >= 0:
                    z[prefix + "topic"] -= num * math.log(row[k])
                    z[prefix + "short"] += num * (row[4] - short) ** 2
                if op:
                    z[prefix + "turn"] += num * (max(0.005, min(0.995, p + row[5])) - (k >= 0)) ** 2
    save(
        out / "paired.csv",
        [
            dict(
                id=n,
                event=e,
                **{
                    k: z[k]
                    for k in (
                        "lines op old_topic new_topic old_short new_short old_turn new_turn"
                    ).split()
                },
            )
            for (n, e), z in groups.items()
        ],
    )
    for event in ("false_seer", "partner", "both_groups"):
        t = sum((z for (_, e), z in groups.items() if e == event), Counter())
        print(event, t["lines"], t["op"])
        for key in ("topic", "short", "turn"):
            den = t["op" if key == "turn" else "lines"]
            a, b = t["old_" + key] / den, t["new_" + key] / den
            print(key, round(a, 6), round(b, 6), round(100 * (1 - b / a), 3))


if __name__ == "__main__":
    a, b, c, out = map(Path, sys.argv[1:])
    jobs = data(a, "selection.csv") + data(b, "archive.csv") + data(c, "archive.csv")
    assert len(jobs) == 430 and all(len({r[k] for _, r in jobs}) == 430 for k in ("id", "sha256"))
    with Pool(4) as pool:
        run(pool.map(partial(game, detailed=True), jobs), out)
