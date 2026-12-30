"""Adapt scene-based simulators to the same Task API used by external environments."""

from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType

from ..eval import Task, Trial
from ..policy import Output, checked, rules


def bind(fn, **dependencies):
    """Inject callbacks into frozen functions without changing shared module globals."""
    return FunctionType(
        fn.__code__,
        fn.__globals__ | dependencies,
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )


@dataclass(frozen=True)
class Simulation:
    task: Task
    scene: type
    rollout: Callable

    def score(self, scene, seed, save=None):
        """Use the framework baseline on an existing scene, optionally recording frames."""
        act = checked(self.task, rules(self.task, self.task.baseline()))
        return self.rollout(scene, seed, act, save)


def simulation(
    name: str,
    goal: str,
    inputs: tuple[str, ...],
    outputs: dict[str, Output],
    *,
    scene: type,
    rollout: Callable,
    quality: Callable,
    feedback: tuple[str, ...],
) -> Simulation:
    """One rollout for both the numeric evaluation API and the frame-aware runner."""

    def run(act, seed):
        with scene(name, seed) as env:
            row, _ = rollout(env, seed, act, None)
        end = row["end"].copy()
        end.pop("impacts", None)  # Video-only events can span hundreds of frames.
        return Trial(row["pass_trial"], quality(end), end)

    return Simulation(Task(name, goal, inputs, outputs, run, feedback), scene, rollout)
