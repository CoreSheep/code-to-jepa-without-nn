"""Reproducible source count for the seven chapters, including shared code once."""

import hashlib
import json
from pathlib import Path

from ._pins import REPLAY_SHA

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "validation"
REPORT = DATA / "results.json"
PLAN = DATA / "plan.json"
PLAN_SHA = "810825b39884911948d99f724db1a9b916f1fa78d7b3bac79d41414309ff5441"

# Identical files retain the digests from the original pre-evaluation commit.
RELOCATED = {
    "brick_policy.py": "src/trinkle/tasks/gym/brick_policy.py",
    "penspin.py": "src/trinkle/tasks/pen/hand.py",
    "tracking.py": "src/trinkle/tasks/tabletop/tracking.py",
    "docking.py": "src/trinkle/tasks/tabletop/docking.py",
}
# Pin the new integration code separately. The original plan and logs never change.
INTEGRATION = (
    "src/trinkle/__init__.py",
    "src/trinkle/__main__.py",
    "src/trinkle/eval.py",
    "src/trinkle/memory.py",
    "src/trinkle/strategy.py",
    "src/trinkle/presets.py",
    "src/trinkle/sdk.py",

    "src/trinkle/policy.py",
    "src/trinkle/loop.py",
    "src/trinkle/search.py",
    "src/trinkle/team.py",
    "src/trinkle/batch.py",
    "src/trinkle/records.py",
    "src/trinkle/splits.py",
    "src/trinkle/tasks/__init__.py",
    "src/trinkle/tasks/_base.py",
    "src/trinkle/tasks/gym/__init__.py",
    "src/trinkle/tasks/gym/control.py",
    "src/trinkle/tasks/gym/atari.py",
    "src/trinkle/tasks/pen/__init__.py",
    "src/trinkle/tasks/tabletop/__init__.py",
    "src/trinkle/tasks/tabletop/upstream.py",
    "studio/runner.py",
    "validation/evidence.py",
    "validation/validate.py",
    "validation/holdout.py",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_manifest():
    sources = {}
    for name in ("sim/policy.py", "tracking.py", "penspin.py", "brick_policy.py"):
        full = (ROOT / RELOCATED.get(name, name)).read_bytes()
        code = full
        if name == "tracking.py":
            code = full[: full.index(b"def evaluate_reactive(")]
        elif name == "penspin.py":
            # Keep constants, inverse kinematics, servo targets and interpolation.
            code = (
                full[: full.index(b"def make_model(")]
                + full[full.index(b"def ik(") : full.index(b"class Spin:")]
                + full[full.index(b"def simulate(") : full.index(b"def evaluate_spin(")]
            )
        sources[name] = {"bytes": len(code), "sha256": digest(code)}
    return {"files": sources, "bytes": sum(r["bytes"] for r in sources.values())}


def archived():
    raw = PLAN.read_bytes()
    if digest(raw) != PLAN_SHA:
        raise ValueError("The published test plan changed")
    return json.loads(raw)["signature"]


def published():
    original = archived()
    raw = (DATA / "replay.json").read_bytes()
    if digest(raw) != REPLAY_SHA:
        raise ValueError("The replay source manifest changed")
    pinned = json.loads(raw)
    if set(pinned) != set(INTEGRATION):
        raise ValueError("Incomplete replay source manifest")
    return {
        **{v: original[k] for k, v in RELOCATED.items()},
        **{
            k: v
            for k, v in original.items()
            if k.startswith("sim/") or k == "requirements-mac.txt"
        },
        **pinned,
    }


def fingerprints(*, external=True):
    return {
        path: digest((ROOT / path).read_bytes())
        for path in published()
        if external or not path.startswith("sim/")
    }


def matches_report(report):
    """Suppress legacy video captions if the live implementation has changed."""
    expected = published()
    old = archived()
    recorded = report["signature"]
    legacy = {
        key: value
        for key, value in old.items()
        if key not in {"lab.py", "protocol"} and not key.endswith((".xml", ".csv"))
    }
    return recorded in (legacy, expected) and fingerprints() == expected
