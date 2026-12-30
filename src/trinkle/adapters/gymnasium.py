"""Turn a trusted, single-agent Gymnasium environment into a Trinkle task."""

from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, Any

from .. import InvalidPolicy, Output, Task, Trial
from ..splits import CaseGroup

if TYPE_CHECKING:
    from gymnasium import Env


@dataclass(frozen=True)
class Episode:
    """Final state available to the trusted scorer only."""

    steps: int
    total_reward: float
    terminated: bool
    truncated: bool
    observation: Any
    info: dict

    @property
    def capped(self) -> bool:
        """The adapter stopped an episode still running at max_steps."""
        return not (self.terminated or self.truncated)


def gymnasium_task(
    *,
    name: str,
    goal: str,
    inputs: tuple[str, ...],
    outputs: dict[str, Output],
    make_env: Callable[[], "Env"],
    observe: Callable[[Any], Mapping[str, Real]],
    action: Callable[[dict[str, float]], Any],
    score: Callable[[Episode], Trial],
    max_steps: int,
    feedback: tuple[str, ...] = (),
    case_group: CaseGroup | None = None,
) -> Task:
    """Create one environment per trial. Only named scalar inputs reach the policy."""
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    expected = frozenset(inputs)

    def run(act, seed):
        with closing(make_env()) as env:
            observation, _ = env.reset(seed=seed)
            total = 0.0
            for step in range(1, max_steps + 1):
                fields = observe(observation)
                if fields.keys() != expected or any(
                    not isinstance(v, Real) or not isfinite(v) for v in fields.values()
                ):
                    raise ValueError(
                        "Expected the declared finite numeric observations"
                    )
                command = action(act(**{k: float(fields[k]) for k in inputs}))
                if not env.action_space.contains(command):
                    raise InvalidPolicy("Action outside the environment's action space")
                observation, reward, terminated, truncated, info = env.step(command)
                total += float(reward)
                if not isfinite(total):
                    raise ValueError("Non-finite episode return")
                if terminated or truncated:
                    break
            return score(
                Episode(
                    step, total, bool(terminated), bool(truncated), observation, info
                )
            )

    return Task(name, goal, inputs, outputs, run, feedback, case_group)
