"""Fetch from public Wayback snapshots, sequentially. No credentials required."""

import subprocess
import sys
import time


def url(n):
    folder = "log" if n < 100000 else f"log{n // 100000 + 1}"
    return f"https://web.archive.org/web/20260512id_/https://ruru-jinro.net/{folder}/log{n}.html"


def get(u, p):
    if p.exists():
        return True
    time.sleep(3)
    r = subprocess.run(
        [
            "curl",
            "--proto",
            "=https",
            "--max-time",
            "90",
            "-sSL",
            "-w",
            "%{http_code}",
            u,
        ],
        capture_output=True,
    )
    b, status = r.stdout[:-3], r.stdout[-3:]
    if status in (b"429", b"403"):
        sys.exit("stop " + str(status))
    if (
        r.returncode
        or status != b"200"
        or b"Temporarily Offline" in b
        or not (b"</html>" in b.lower() or b.startswith(b"[["))
    ):
        print("unavailable", p, status, flush=True)
        if status == b"503":
            time.sleep(20)
        return False
    p.write_bytes(b)
    return True
