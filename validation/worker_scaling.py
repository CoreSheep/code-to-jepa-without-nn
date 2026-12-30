"""Measure end-to-end CLI time, with process startup, on fixed development cases."""

import csv
import json
import statistics
import subprocess
import sys
import time


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "cases", "workers", "repeat", "elapsed_s"])
    for name, count in (("examples.catch:task", 32), ("penspin", 32), ("atari", 12)):
        seeds = ",".join(str(100_000 + i) for i in range(count))
        baseline = None
        elapsed = {w: [] for w in (1, 2, 4, 8)}
        for i, order in enumerate(((1, 2, 4, 8), (4, 8, 1, 2), (8, 4, 2, 1)), 1):
            for w in order:
                start = time.perf_counter()
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "trinkle",
                        "eval",
                        name,
                        "--seeds",
                        seeds,
                        "--workers",
                        str(w),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=360,
                )
                seconds = time.perf_counter() - start
                if baseline is None:
                    baseline = result.stdout
                    if len(json.loads(baseline)["trials"]) != count:
                        raise RuntimeError(f"Incomplete serial result for {name}")
                if baseline != result.stdout:
                    raise RuntimeError(
                        f"Different trial results from {name} with {w} workers"
                    )
                elapsed[w].append(seconds)
                writer.writerow([name, count, w, i, f"{seconds:.5f}"])
                sys.stdout.flush()
        print(
            name,
            {w: round(statistics.median(ts), 3) for w, ts in elapsed.items()},
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
