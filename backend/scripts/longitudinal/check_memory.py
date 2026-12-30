"""Check real log parsing and no feedback from the observed seat or future."""

import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from track import follow, parse, propagate, read, run


class Checks(unittest.TestCase):
    def test_carry_is_personal_and_normalized(self):
        branches = [NS(wolves=w, fox=0, mad=0, weight=0.5) for w in (1, 3)]
        from dataclasses import make_dataclass

        branch = make_dataclass("Branch", ["wolves", "fox", "mad", "weight"])
        outlook = make_dataclass("Outlook", ["scenarios"])(
            tuple(branch(**vars(b)) for b in branches)
        )
        prior = {(1, 0, 0): 1.0}
        a = propagate(prior, outlook, 0.5)
        b = propagate(prior, outlook, 1.8)
        self.assertGreater(b.scenarios[0].weight, a.scenarios[0].weight)
        self.assertAlmostEqual(sum(x.weight for x in b.scenarios), 1)
        self.assertEqual(outlook.scenarios[0].weight, 0.5)

    def test_prefix(self):
        row = read("archive.csv")[0]
        detail = {}
        parse(int(row["id"]), Path("private/log" + row["id"]).read_text(), detail)
        saved = [
            x
            for x in read("history.csv")
            if x["id"] == row["id"] and x["profile"] != "human" and int(x["day"]) <= 3
        ]
        p = saved[0]["seat"]
        from analyze import clean

        name = sorted(map(clean, detail[2][1]))[int(p[1:])]
        for d in (2, 3):
            votes, roles, msgs = detail[d]
            for rd in votes:
                a = next(x for x in rd if clean(x) == name)
                rd[a] = next(x for x in rd if x != a and x != rd[a])
            msgs.append((name, "指定：" + next(clean(x) for x in roles if clean(x) != name)))
            for a in roles:
                if clean(a) != name:
                    roles[a] = "村"
        # Keep the recorded execution unchanged when mutating a past vote.
        from collections import Counter

        original = {}
        parse(int(row["id"]), Path("private/log" + row["id"]).read_text(), original)
        if (
            Counter(detail[2][0][-1].values()).most_common(1)[0][0]
            != Counter(original[2][0][-1].values()).most_common(1)[0][0]
        ):
            detail[2][0][:] = original[2][0]
        actual = follow(row["id"], {d: detail[d] for d in (2, 3)}, p)
        self.assertEqual(
            [(x["profile"], x["target"], x["worlds"]) for x in saved],
            [(x["profile"], x["target"], x["worlds"]) for x in actual if x["profile"] != "human"],
        )

    def test_separate_roster(self):
        row = next(x for x in read("archive.csv") if x["role_sha256"])
        expected = [x for x in read("history.csv") if x["id"] == row["id"]]
        self.assertEqual(expected, [{k: str(v) for k, v in r.items()} for r in run(row)])


if __name__ == "__main__":
    unittest.main()
