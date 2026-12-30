"""Gymnasium adapters for the featured Atari task and two extra MuJoCo controls."""

from ...policy import Output
from .._base import simulation
from . import atari, control


def build(entry, *, reactive=True):
    task = entry.name
    if task == "atari":
        return atari.build(entry)
    pendulum = task == "pendulum"
    inputs = tuple(f"x{i}" for i in range(4 if pendulum else 10))
    names = ("u0",) if pendulum else ("u0", "u1")
    limit = 3 if pendulum else 1

    def rollout(scene, seed, act, save):
        base = control.stabilizer(scene.m) if pendulum else control.reach

        def command(obs):
            values = dict(
                zip((*inputs, *names), map(float, (*obs, *base(obs))), strict=True)
            )
            target = act(**values)
            return [target[k] for k in names]

        return control.evaluate_control(scene, seed, save, controller=command)

    return simulation(
        task,
        f"{entry.title} in {control.GYM[task]}. Maximize return. "
        "x fields are the observation vector, u fields the original controller action.",
        (*inputs, *names),
        {k: Output(k, -limit, limit) for k in names},
        scene=control.Control,
        rollout=rollout,
        quality=lambda end: end["reward"],
        feedback=("steps", "peak_angle_deg", "last_5_max_mm", "final_mm"),
    )
