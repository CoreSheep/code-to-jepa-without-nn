"""Simulator-independent evaluation. The trusted task owns reset, stepping and scoring."""

import json
import keyword
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from statistics import fmean

from .policy import Output, Policy, checked, rules
from .splits import CaseGroup


@dataclass(frozen=True)
class Trial:
    passed: bool
    score: float = 0.0  # Larger is better. Pass count takes precedence.
    metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        if type(self.passed) is not bool or type(self.score) not in (int, float):
            raise ValueError("Expected boolean pass and numeric score")
        if not isinstance(self.metrics, dict):
            raise TypeError("Trial metrics must be a dictionary")
        json.dumps(asdict(self), allow_nan=False)


@dataclass(frozen=True)
class Task:
    name: str
    goal: str
    inputs: tuple[str, ...]
    outputs: dict[str, Output]
    run: Callable[[Callable[..., dict[str, float]], int], Trial]
    feedback: tuple[str, ...] = ()  # Only these metric fields may leave the simulator.
    case_group: CaseGroup | None = None  # Equal keys identify equivalent starts.
    revision: str | None = None  # Optional environment, data and scorer version.

    def __post_init__(self):
        if self.revision is not None and (
            not isinstance(self.revision, str) or not self.revision.strip()
        ):
            raise ValueError("Provide a nonempty task revision")
        if self.case_group is not None and not callable(self.case_group):
            raise TypeError("case_group must map an integer seed to a scenario ID")
        if not self.outputs or len(set(self.inputs)) != len(self.inputs):
            raise ValueError("Declare unique inputs and at least one output")
        if not all(
            name.isidentifier() and not keyword.iskeyword(name)
            for name in (*self.inputs, *self.outputs)
        ):
            raise ValueError("Use identifiers for input and output names")
        if set(self.inputs) & {"obs", "abs", "min", "max"}:
            raise ValueError("Input name reserved by the policy API")
        if not callable(self.run) or not all(
            isinstance(v, Output) for v in self.outputs.values()
        ):
            raise TypeError("Provide a trial runner and Output specifications")
        rules(self, {})

    def baseline(self, python=False) -> Policy:
        defaults = {k: spec.default for k, spec in self.outputs.items()}
        if not python:
            return defaults
        bindings = "".join(f"    {k} = obs[{k!r}]\n" for k in self.inputs)
        items = "".join(f"        {k!r}: {v},\n" for k, v in defaults.items())
        return f"def act(obs):\n{bindings}    return {{\n{items}    }}\n"


@dataclass(frozen=True)
class Report:
    task: str
    seeds: tuple[int, ...]
    trials: tuple[Trial, ...]

    @property
    def passes(self):
        return sum(t.passed for t in self.trials)

    @property
    def mean(self):
        return fmean(t.score for t in self.trials)

    def summary(self):
        return {"passes": self.passes, "total": len(self.trials), "mean": self.mean}

    def data(self):
        return {**self.summary(), **asdict(self)}


def improves(gained, lost, mean, previous_mean):
    """The same gate for live comparisons and their recorded paired counts."""
    return not lost and (gained > 0 or mean > previous_mean + 1e-8)


def beats(candidate: Report, reference: Report):
    if (candidate.task, candidate.seeds) != (reference.task, reference.seeds):
        raise ValueError("Compare the same task and cases")
    lost = any(
        old.passed and not new.passed
        for old, new in zip(reference.trials, candidate.trials, strict=True)
    )
    return improves(
        candidate.passes - reference.passes, lost, candidate.mean, reference.mean
    )


def evaluate(task: Task, seeds: Iterable[int], policy: Policy | None = None) -> Report:
    cases = tuple(seeds)
    if (
        not cases
        or len(set(cases)) != len(cases)
        or any(type(s) is not int for s in cases)
    ):
        raise ValueError("Provide distinct integer case IDs")
    if policy is None:
        policy = task.baseline()
    if isinstance(policy, str):
        from .sandbox import isolated

        def run(seed):
            with isolated(policy) as act:
                return task.run(checked(task, act), seed)
    else:
        act = checked(task, rules(task, policy))

        def run(seed):
            return task.run(act, seed)

    trials = []
    for case in cases:
        trial = run(case)
        if not isinstance(trial, Trial):
            raise TypeError("A task runner must return Trial")
        trials.append(trial)
    return Report(task.name, cases, tuple(trials))
