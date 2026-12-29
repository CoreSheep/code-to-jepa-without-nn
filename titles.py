"""One catalogue for CLI, reports, interactive playback and exported footage."""

import json
from importlib.metadata import version

from evidence import REPORT, fingerprints
from policy_sizes import sizes

TASK_NAMES = {
    "jepa": "Spell JEPA",
    "tracking": "Restore the Letter J",
    "cube": "Turn a Cube Layer",
    "marker": "Place Two Pens in a Cup",
    "airpods": "Dock the Earbud and Close the Case",
    "penspin": "Five-Finger Pen Spin",
    "atari": "Atari Brick Breaker",
    "pendulum": "Balance the Inverted Pendulum",
    "reacher": "Reach the Target",
}


def title(task):
    return f"{tuple(TASK_NAMES).index(task) + 1:02d}", TASK_NAMES[task]


def clear_rate(path=REPORT):
    """Suppress stale results and recompute the numerator from the individual episodes."""
    if not path.is_file():
        return ""
    from validate import STANDARD, schedule

    report = json.loads(path.read_text())
    if report["signature"] != fingerprints() or any(
        version(k) != v for k, v in report["versions"].items()
    ):
        return ""
    rows = [r for r in report["runs"] if r["group"] == "atari"]
    if [r["seed"] for r in rows] != [s for g, s in schedule() if g == "atari"]:
        return ""
    count = sum(
        r["standard"]
        and r["score"] == 432
        and r["bricks_cleared"] == 108
        and not r["bricks_remaining"]
        and not r["wall_restored"]
        for r in rows
    )
    return f"{count / STANDARD:.0%}  ({count}/{STANDARD})"


def caption(task, speed, *, reactive=True):
    number, name = title(task)
    fields = [number, name, f"Playback  {speed:g}×"]
    if int(number) <= 7:
        code = sizes(reactive)
        fields.append(f"Policy code   {code['by_task'][task] / 1024:.2f} KiB")
        if task == "atari":
            fields.extend([clear_rate(), f"{code['unique'] / 1024:.2f} KiB"])
    return fields
