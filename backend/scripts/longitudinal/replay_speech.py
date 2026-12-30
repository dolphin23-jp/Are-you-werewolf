"""Fit on 230 + 100 villages, then replay disjoint public prefixes. No model calls."""

import hashlib
import math
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from analyze import clean, parse, save
from cohorts import read

from app.ai.reaction_context import (
    PUSH,
    READ,
    SCENES,
    Line,
    adjusted,
    norm,
    pressure_features,
    scenes,
)
from app.ai.speech_context import situation
from app.ai.speech_rates import RATES
from app.engine.roles import RoleName as R

CLAIM = re.compile(r"^[【「!]*(占い?師?|霊能|霊媒|共有者?|狩人)CO", re.I)
ROLES = {"占": R.SEER, "霊": R.MEDIUM, "共": R.FREEMASON, "狩": R.HUNTER}


def game(job, detailed=False):
    root, row = job
    n = row["id"]
    path = root / "private"

    def load(prefix, key):
        data = (path / (prefix + n)).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row[key]
        return data.decode()

    detail = {}
    parse(
        int(n),
        load("log", "sha256"),
        detail,
        load("role", "role_sha256") if row.get("role_sha256") else None,
    )
    claims = {}
    previous = {}
    victim = None
    samples = []
    for d, (votes, roles, msgs) in sorted(detail.items()):
        people = {norm(clean(p)): r for p, r in roles.items()}
        assert len(people) == len(roles)
        mates = {
            a: tuple(p for p in people if people[p] == "狼" and p != a) if r == "狼" else ()
            for a, r in people.items()
        }
        history = []
        white = False
        for i, (author, text) in enumerate(msgs):
            a = norm(author)
            line = Line.make(a, text)
            t = line.text
            claim = CLAIM.match(t)
            if (
                not claim
                and not re.search(r"CO|[●〇○◯]", t, re.I)
                and not re.match(r"^(?:指定(?:先)?[:は→]?|おはよう[!。]*$|おは[!。]*$)", t)
            ):
                kind = 0 if "?" in t else 1 if PUSH.search(t) else 2 if READ.search(t) else 3
                for p, role in people.items():
                    spoke = p == a
                    if not spoke and (not history or p == history[-1].speaker):
                        continue
                    recent = [x.text for x in history[-6:] if x.speaker != p]
                    key = situation(d - 1, len(people), claims.get(p), p, recent, i)
                    triggered = scenes(
                        history,
                        p,
                        claims.get(p) == R.SEER,
                        role == "占",
                        mates[p],
                        white and previous.get(p) == victim,
                        len(people),
                    )
                    # Mark repeats for the content comparison only.
                    opportunity = bool(history and p != history[-1].speaker)
                    samples.append(
                        (
                            key,
                            triggered,
                            kind if spoke else -1,
                            int(len(text) <= 15) if spoke else 0,
                            opportunity,
                            *(
                                (pressure_features(history, p, mates[p], triggered, len(people)),)
                                if detailed
                                else ()
                            ),
                        )
                    )
            # Apply the observed statement only AFTER scoring.
            if claim:
                claims[a] = ROLES[claim[1][0]]
            if (
                claims.get(a) == R.MEDIUM
                and victim
                and re.match(
                    r"^(?:霊(?:能|媒)?(?:CO)?[:】!]?)?(?:"
                    + re.escape(victim)
                    + r"(?:さん)?(?:は|:)?)?[○〇◯]",
                    t,
                    re.I,
                )
            ):
                white = True
            history.append(line)
        previous = {norm(clean(p)): norm(clean(q)) for p, q in votes[-1].items()}
        victim = Counter(previous.values()).most_common(1)[0][0]
    return n, Counter(samples)


def data(root, manifest):
    return [(root, row) for row in read(root / manifest)]


def replay(train, test, out):
    # Next speaker baseline conditional on the original context, shrunk to phase.
    obs = defaultdict(Counter)
    for _, rows in train:
        for (key, _events, kind, _short, op), num in rows.items():
            if op:
                for k in [key, key.split("/")[0]]:
                    obs[k][kind >= 0] += num

    def baseline(key):
        parent = obs[key.split("/")[0]]
        v = obs[key]
        return (v[True] + 200 * parent[True] / sum(parent.values())) / (sum(v.values()) + 200)

    def prior(key):
        return RATES.get(key, RATES[key.split("/")[0]])

    totals = defaultdict(Counter)
    for _gameid, rows in train:
        for (key, events, kind, short, op), num in rows.items():
            for e in events:
                t = totals[e]
                if kind >= 0:
                    t["lines"] += num
                    for j, p in enumerate(prior(key)):
                        t[j] += num * ((short if j == 4 else int(j == kind)) - p)
                    t["short"] += num * short
                    t["ask"] += num * (kind == 0)
                if op:
                    t["op"] += num
                    t[5] += num * ((kind >= 0) - baseline(key))
                    t["turn"] += num * (kind >= 0)
    rates = {
        e: tuple(
            round(max(-0.12, min(0.12, t[j] / (t["lines"] + 120 if j < 5 else t["op"] + 500))), 6)
            for j in range(6)
        )
        for e, t in totals.items()
    }
    assert set(rates) == set(SCENES)
    (out / "reaction_rates.py").write_text(
        '"""Residuals: question, execution, read, other, short, next speaker."""\n\nDELTAS = '
        + repr(dict(sorted(rates.items())))
        + "\n"
    )
    records = []
    for n, rows in test:
        groups = defaultdict(Counter)
        for (key, events, kind, short, op), num in rows.items():
            if not events:
                continue
            base = prior(key)
            new = adjusted(base, events, rates)
            prob = baseline(key)
            for e in (*events, "all"):
                z = groups[e]
                if kind >= 0:
                    z["lines"] += num
                    z["short"] += num * short
                    z["ask"] += num * (kind == 0)
                    z["old_topic"] -= num * math.log(base[kind])
                    z["new_topic"] -= num * math.log(new[kind])
                    z["old_short"] += num * (base[4] - short) ** 2
                    z["new_short"] += num * (new[4] - short) ** 2
                if op:
                    z["op"] += num
                    z["turn"] += num * (kind >= 0)
                    z["old_turn"] += num * (prob - (kind >= 0)) ** 2
                    z["new_turn"] += (
                        num * (max(0.005, min(0.995, prob + new[5])) - (kind >= 0)) ** 2
                    )
        for e, z in groups.items():
            records.append(
                dict(
                    id=n,
                    event=e,
                    **{
                        k: z[k]
                        for k in (
                            "lines short ask turn op old_topic new_topic "
                            "old_short new_short old_turn new_turn"
                        ).split()
                    },
                )
            )
    save(out / "by_game.csv", records)
    save(
        out / "train.csv",
        [
            dict(event=e, **{k: t[k] for k in ["lines", "short", "ask", "turn", "op"]})
            for e, t in totals.items()
        ],
    )
    for label, part in [("train", train), ("test", test)]:
        print(
            label,
            len(part),
            sum(v for _, rows in part for (_, _, kind, _, _), v in rows.items() if kind >= 0),
        )
    for e in (*SCENES, "all"):
        z = Counter()
        for row in records:
            if row["event"] == e:
                z.update({k: v for k, v in row.items() if k not in ("id", "event")})
        print(
            e,
            totals[e]["lines"]
            if e != "all"
            else sum(
                num for _, rows in train for (_, ev, k, _, _), num in rows.items() if ev and k >= 0
            ),
            z["lines"],
            z["op"],
            *[
                round(100 * (1 - z["new_" + k] / z["old_" + k]), 2) if z["old_" + k] else None
                for k in ("topic", "short", "turn")
            ],
        )


if __name__ == "__main__":
    a, b, c, out = map(Path, sys.argv[1:])
    jobs = data(a, "selection.csv") + data(b, "archive.csv") + data(c, "archive.csv")
    assert len(jobs) == 430 and all(len({r[k] for _, r in jobs}) == 430 for k in ("id", "sha256"))
    out.mkdir(exist_ok=True)
    with Pool(4) as pool:
        events = pool.map(game, jobs, chunksize=2)
    replay(events[:330], events[330:], out)
