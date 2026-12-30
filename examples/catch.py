"""A dependency-free example. Replace the episode with your own simulator."""

import json
from random import Random

from trinkle import Output, Task, Trial


def episode(act, seed):
    rng = Random(seed)
    x, speed, seconds = rng.uniform(-5, 5), rng.uniform(-2, 2), rng.uniform(1, 3)
    target = act(x=x, speed=speed, seconds=seconds)["target"]
    miss = abs(target - (x + speed * seconds))
    return Trial(miss < 0.1, -miss, {"miss": miss})


task = Task(
    "catch",
    "Intercept a moving object. Minimize miss distance.",
    ("x", "speed", "seconds"),
    {"target": Output("x", -12, 12)},
    episode,
    feedback=("miss",),
)


def coach(prompt):
    """A local rule for trying the constant-velocity intercept after a miss."""
    data = json.loads(prompt.split("\n", 1)[1])
    if data["feedback"]["mean"] < 0:
        return json.dumps({"target": "x + speed * seconds"})
    return "{}"


def _estimate(prompt, factor):
    """Two deliberately biased estimates. Challenge a peer by splitting the difference."""
    data = json.loads(prompt.split("\n", 1)[1])
    target = f"x + {factor} * speed * seconds"
    if "challenge" in data:
        peer = data["challenge"]["policy"]["target"]
        target = f"(({target}) + ({peer})) / 2"
    return json.dumps({"target": target})


def early(prompt):
    return _estimate(prompt, 0.75)


def late(prompt):
    return _estimate(prompt, 1.25)
