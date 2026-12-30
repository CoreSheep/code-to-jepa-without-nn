"""Offline instrumentation for memory. Step forward or extrapolate an older edit."""

import json
from dataclasses import replace

from . import catch

task = replace(catch.task, case_group=int, revision="catch-v1")


def _advance(prompt, step):
    data = json.loads(prompt.split("\n", 1)[1])

    def coefficient(policy):
        rule = policy["target"]
        return 0 if rule == "x" else float(rule.split()[2])

    current = coefficient(data["incumbent"])
    card = data.get("memory")
    if card and card["advice"] == "explore":
        # Deliberately make a larger step available only through exploration.
        step = max(step, current - coefficient(card["changes"]))
    return json.dumps({"target": f"x + {current + step} * speed * seconds"})


def fast(prompt):
    return _advance(prompt, 1 / 16)


def slow(prompt):
    return _advance(prompt, 1 / 32)
