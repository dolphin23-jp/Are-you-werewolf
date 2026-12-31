"""Count daytime language patterns in the two development cohorts, without exporting text."""

import hashlib
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from analyze import parse
from cohorts import read

# Skip reports, claims and greetings. The game handles these separately.
REQUIRED = re.compile(r"CO|[●〇○◯]|^おは(?:よう)?[!。]*$", re.I)
PATTERNS = {
    "question": re.compile(r"\?"),
    "reply": re.compile(r">>\d+"),
    "ballot": re.compile("票|捨て票|吊り逃れ"),
    "death": re.compile("噛|死体|平和|呪殺|銃殺"),
    "push": re.compile("吊|指定|決め打|グレラン|ロラ|飼い"),
    "compare": re.compile("より|比べ|どっち|比較|なら|どちら"),
    "read": re.compile("怪し|疑|人外|真目|偽|村目|狼目|白い|黒い|信用|真切"),
}


def load(folder, row, prefix, key):
    raw = (folder / "private" / (prefix + row["id"])).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row[key]:
        raise ValueError("Archive checksum mismatch")
    return raw.decode()


def profile(root):
    counts = {phase: Counter() for phase in ("first", "middle", "late")}
    seen = set()
    for group, manifest in [("ruru230", "selection.csv"), ("holdout", "archive.csv")]:
        folder = root / group
        for row in read(folder / manifest):
            village = row["id"]
            if not village.isdecimal() or village in seen:
                raise ValueError("Invalid or repeated village")
            seen.add(village)

            detail = {}
            parse(
                int(village),
                load(folder, row, "log", "sha256"),
                detail,
                load(folder, row, "role", "role_sha256") if row.get("role_sha256") else None,
            )
            for day, (_, people, messages) in detail.items():
                phase = "first" if day == 2 else "late" if len(people) <= 6 else "middle"
                count = counts[phase]
                for _, text in messages:
                    count["all"] += 1
                    text = unicodedata.normalize("NFKC", text)
                    if not text or REQUIRED.search(text):
                        continue
                    count["optional"] += 1
                    count["short"] += len(text) <= 15
                    for label, pattern in PATTERNS.items():
                        count[label] += bool(pattern.search(text))
    print(len(seen), "villages")
    for phase, count in counts.items():
        rates = {key: round(count[key] / count["optional"], 2) for key in ("short", *PATTERNS)}
        print(phase, count["all"], count["optional"], rates)


if __name__ == "__main__":
    profile(Path(sys.argv[1]))
