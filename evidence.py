"""Reproducible source count for the seven chapters, including shared code once."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "validation" / "results.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_manifest():
    sources = {}
    for name in ("sim/policy.py", "tracking.py", "penspin.py", "brick_policy.py"):
        full = (ROOT / name).read_bytes()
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


def fingerprints():
    # Include score rules and environmental assistance in the reproducibility
    # fingerprint even though they are not counted as controller source.
    return {
        f: digest((ROOT / f).read_bytes())
        for f in (
            "brick_policy.py",
            "control.py",
            "sim/policy.py",
            "sim/env.py",
            "sim/evaluate.py",
            "penspin.py",
            "docking.py",
            "tracking.py",
            "requirements-mac.txt",
            "validate.py",
            "evidence.py",
        )
    }
