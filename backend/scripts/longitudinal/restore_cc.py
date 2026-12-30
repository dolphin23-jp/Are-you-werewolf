"""Restore only the new sample from public Common Crawl WARC ranges."""

import gzip
import hashlib
import re
import subprocess
import time
from pathlib import Path

from cohorts import read


def restore():
    Path("private").mkdir(exist_ok=True)
    wanted = {r["id"]: r["sha256"] for r in read("archive.csv")}
    rows = read("archive.csv")
    assert len(wanted) == len(rows) == 100 and set(wanted) == {r["id"] for r in rows}
    for row in rows + read("roles.csv"):
        n = row["id"]
        assert n.isdigit()
        out = Path("private") / (("role" if row["url"].endswith("_r.html") else "log") + n)
        if out.exists():
            assert hashlib.sha256(out.read_bytes()).hexdigest() == row["sha256"]
            continue
        filename = row["filename"]
        if not filename:
            from collect import get, url

            get(url(int(n)), out)
            assert hashlib.sha256(out.read_bytes()).hexdigest() == row["sha256"]
            continue
        if not re.fullmatch(
            r"crawl-data/CC-MAIN-[0-9-]+/segments/[0-9.]+/warc/[a-zA-Z0-9.-]+\.warc\.gz",
            filename,
        ):
            raise ValueError(filename)
        start = int(row["offset"])
        size = int(row["length"])
        assert 0 < size < 1000000 and start >= 0
        time.sleep(1)
        data = subprocess.check_output(
            [
                "curl",
                "--proto",
                "=https",
                "-fsS",
                "--max-time",
                "45",
                "--max-filesize",
                str(size),
                "-r",
                f"{start}-{start + size - 1}",
                "https://data.commoncrawl.org/" + filename,
            ]
        )
        assert len(data) == size
        raw = gzip.decompress(data).split(b"\r\n\r\n", 2)[2]
        for _ in range(6):
            if hashlib.sha256(raw).hexdigest() == row["sha256"]:
                out.write_bytes(raw)
                break
            if not raw.endswith(b"\r\n"):
                raise ValueError(n)
            raw = raw[:-2]
        else:
            raise ValueError(n)
    print("Verified 100 new logs.")


if __name__ == "__main__":
    restore()
