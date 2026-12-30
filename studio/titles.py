"""One catalogue for CLI, reports, interactive playback and exported footage."""

import json
from importlib.metadata import version

from trinkle.tasks import GROUPS, title
from validation.evidence import REPORT, matches_report
from validation.policy_sizes import sizes


def clear_rate(path=REPORT):
    """Suppress stale results and recompute the numerator from the individual episodes."""
    if not path.is_file():
        return ""
    from validation.validate import STANDARD, schedule

    report = json.loads(path.read_text())
    if not matches_report(report) or any(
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
    if task in GROUPS["all"]:
        code = sizes(reactive)
        fields.append(f"Policy code   {code['by_task'][task] / 1024:.2f} KiB")
        if task == "atari":
            fields.extend([clear_rate(), f"{code['unique'] / 1024:.2f} KiB"])
    return fields
