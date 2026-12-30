"""Adjust the paddle impact offset using observations from the RGB planner."""

from ...policy import Output
from .._base import bind, simulation
from . import brick_policy as bricks
from . import control


def build(entry):
    def rollout(scene, seed, act, save):
        def choose(landing, slope, tiles, incoming, stale):
            planned = bricks.plan(landing, slope, tiles, incoming, stale)
            result = act(
                landing=float(landing),
                slope=float(slope),
                remaining=int(tiles.sum()),
                incoming=float(incoming),
                stale=int(stale),
                planned=int(planned),
            )
            return result["offset"]

        class Player(bricks.Player):
            aim = bind(bricks.Player.aim, plan=choose)

        return control.evaluate_control(scene, seed, save, controller=Player())

    return simulation(
        entry.name,
        "Clear 108 bricks, then minimize frames. At each new RGB landing prediction "
        "set a paddle offset in pixels. Paddle target = landing - offset. planned "
        "is the ray-traced shot (+/-2), incoming is horizontal direction, stale "
        "counts returns without a hit. Try changing direction on repeated misses.",
        ("landing", "slope", "remaining", "incoming", "stale", "planned"),
        {"offset": Output("planned", -4, 4)},
        scene=control.Control,
        rollout=rollout,
        quality=lambda end: end["bricks_cleared"] - end["steps"] / 100_000,
        feedback=(
            "bricks_remaining",
            "observed_returns",
            "planned_left_right",
            "steps",
            "lives",
        ),
    )
