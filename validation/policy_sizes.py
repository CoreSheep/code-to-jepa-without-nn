"""Count original UTF-8 bytes for each policy, keeping the pinned source formatting."""

import json

from .evidence import ROOT, digest, source_manifest

# Inclusive, one-based spans in the pinned sim/policy.py. Every policy includes
# its dispatch conditions, applicable initial targets, shared helpers and go().
PIN = "02ed572c1cc00cc78d08e3285ffa4f50e856b7d0dc5f6357c21efe87ff8e0b1f"
SPANS = {
    "jepa": [(1, 22), (25, 40), (44, 56), (68, 75)],
    "tracking": [(1, 23), (25, 37), (39, 67)],
    "cube": [(1, 22), (25, 34), (97, 119)],
    "marker": [(1, 22), (25, 34), (76, 96)],
    "airpods": [(1, 1), (21, 22), (24, 32), (34, 34), (120, 147)],
}


def sizes(reactive=True):
    data = (ROOT / "sim/policy.py").read_bytes()
    if digest(data) != PIN:
        raise ValueError(
            "Update the per-task source spans for the modified sim/policy.py"
        )
    lines = data.splitlines(keepends=True)
    total = source_manifest()
    files = total["files"]
    tasks = {}
    covered = set()
    for task, spans in SPANS.items():
        selected = {i for start, end in spans for i in range(start, end + 1)}
        covered.update(selected)
        tasks[task] = sum(len(lines[i - 1]) for i in selected)
    assert covered == set(range(1, len(lines) + 1))
    extra = files["tracking.py"]["bytes"]
    if reactive:
        tasks["tracking"] += extra
    tasks["penspin"] = files["penspin.py"]["bytes"]
    tasks["atari"] = files["brick_policy.py"]["bytes"]
    return {"by_task": tasks, "unique": total["bytes"] - (0 if reactive else extra)}


if __name__ == "__main__":
    print(json.dumps(sizes(), indent=2))
