"""Measure time from launching run.sh to receiving a pass/fail result on macOS."""

import json
import platform
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SEED = 40100
COUNT = 5


def measure(*args):
    command = ["./run.sh", *args, "--seed", str(SEED)]
    seconds = []
    for _ in range(COUNT):
        start = perf_counter()
        run = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=False
        )
        seconds.append(round(perf_counter() - start, 3))
        if run.returncode:
            raise RuntimeError(run.stdout + run.stderr)
        directory = Path(run.stdout.splitlines()[0])
        rows = (directory / "results.jsonl").read_text().splitlines()
        if len(rows) != (7 if args[0] == "all" else 1) or not all(
            json.loads(row)["pass_trial"] for row in rows
        ):
            raise ValueError(f"Incomplete run at {directory}")
    return {"command": command, "seconds": seconds, "median_s": median(seconds)}


if __name__ == "__main__":
    report = {
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "pen": measure("penspin"),
        "atari": measure("atari"),
        "suite": measure("all", "--reactive"),
    }
    print(json.dumps(report, indent=2))
