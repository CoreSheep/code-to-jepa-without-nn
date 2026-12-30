"""Shared RGB motor-target adapter for the five tabletop experiments."""

from types import SimpleNamespace

from ...policy import Output
from .._base import bind, simulation
from .upstream import Scene, evaluate, policy


def build(entry, *, reactive=True):
    from . import docking, tracking

    task = entry.name
    factory = docking.DockingScene if task == "airpods" else Scene
    width = 16 if task == "airpods" else 14
    names = tuple(f"u{i}" for i in range(width))

    def rollout(scene, seed, act, save):
        # Wrap only planner commands. The scorer retains its independent final holds.
        def corrected(step):
            def command(action):
                values = dict(zip(names, map(float, action), strict=True))
                result = act(t=float(scene.d.time), **values)
                step([result[k] for k in names])

            return command

        if task == "tracking" and reactive:

            def track(look, step, home):
                tracking.run(look, corrected(step), home)

            scorer = bind(tracking.evaluate_reactive, run=track)
        else:

            def plan(name, look, step):
                policy.run(name, look, corrected(step))

            scorer = bind(evaluate, policy=SimpleNamespace(run=plan))
            if task == "airpods":
                scorer = bind(docking.evaluate_docking, evaluate=scorer)
        return scorer(scene, seed, save=save)

    def quality(end):
        if task in ("jepa", "tracking"):
            return -sum(end["error_mm"].values())
        if task == "cube":
            return -abs(end["turn_deg"] - 90)
        if task == "marker":
            return sum(end["in_cup"].values())
        return -end["socket_mm"]

    layout = (
        "right then left, seven angles each, then two grippers"
        if width == 16
        else "left then right, six angles and one gripper per arm"
    )
    return simulation(
        task,
        f"{entry.title}. Refine the RGB planner's motor targets at 50 Hz. "
        f"Time t in seconds. Channels in radians and gripper meters, {layout}. "
        "Prefer small conditional corrections. Minimize final position or angle error.",
        ("t", *names),
        {k: Output(k, -8, 8) for k in names},
        scene=factory,
        rollout=rollout,
        quality=quality,
        feedback=(
            "error_mm",
            "angle_deg",
            "turn_deg",
            "in_cup",
            "socket_mm",
            "lid_open_deg",
        ),
    )
