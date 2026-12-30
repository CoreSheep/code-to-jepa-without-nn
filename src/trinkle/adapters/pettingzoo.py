"""One controlled seat in a turn-based PettingZoo environment."""

from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from random import Random
from typing import TYPE_CHECKING, Any

from .. import InvalidPolicy, Output, Task, Trial
from ..splits import CaseGroup

if TYPE_CHECKING:
    from pettingzoo import AECEnv


@dataclass(frozen=True)
class Episode:
    steps: int
    total_reward: float
    terminated: bool
    truncated: bool

    @property
    def capped(self):
        return not (self.terminated or self.truncated)


def _legal(space, observation, info):
    if (
        not isinstance(getattr(space, "n", None), Integral)
        or getattr(space, "shape", ()) != ()
        or getattr(space, "start", 0) != 0
    ):
        raise ValueError("Expected a zero-based discrete action space")
    mask = info.get("action_mask")
    if mask is None and isinstance(observation, Mapping):
        mask = observation.get("action_mask")
    if mask is None:
        return tuple(range(space.n))
    if len(mask) != space.n or any(x not in (0, 1) for x in mask) or not any(mask):
        raise ValueError("Expected a binary mask with at least one legal action")
    return tuple(i for i, allowed in enumerate(mask) if allowed)


def aec_task(
    *,
    name: str,
    goal: str,
    inputs: tuple[str, ...],
    outputs: dict[str, Output],
    make_env: Callable[[], "AECEnv"],
    seat: str,
    observe: Callable[[Any, tuple[int, ...]], Mapping[str, Real]],
    action: Callable[[dict[str, float]], int],
    opponent: Callable[[str, Any, tuple[int, ...], Random], int],
    score: Callable[[Episode], Trial],
    max_steps: int,
    feedback: tuple[str, ...] = (),
    case_group: CaseGroup | None = None,
) -> Task:
    """A fixed roster plays up to max_steps live moves, counting every seat."""
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    expected = frozenset(inputs)

    def run(act, seed):
        with closing(make_env()) as env:
            env.reset(seed=seed)
            if seat not in env.agents:
                raise ValueError("Controlled seat missing at reset")
            rng = Random(seed)
            steps, total = 0, 0.0
            terminated = truncated = False
            # Reserve one final step(None) per seat even at the live move limit.
            for player in env.agent_iter(max_iter=max_steps + len(env.agents)):
                state, _, done, timeout, info = env.last()
                if done or timeout:
                    if player == seat:
                        terminated, truncated = bool(done), bool(timeout)
                    env.step(None)
                    continue
                if steps == max_steps or terminated or truncated:
                    break
                legal = _legal(env.action_space(player), state, info)
                if player == seat:
                    fields = observe(state, legal)
                    if fields.keys() != expected or any(
                        not isinstance(v, Real) or not isfinite(v)
                        for v in fields.values()
                    ):
                        raise ValueError(
                            "Expected the declared finite numeric observations"
                        )
                    move = action(act(**{k: float(fields[k]) for k in inputs}))
                else:
                    move = opponent(player, state, legal, rng)
                if (
                    not isinstance(move, Integral)
                    or isinstance(move, bool)
                    or move not in legal
                ):
                    if player == seat:
                        raise InvalidPolicy("Illegal action for the controlled seat")
                    raise ValueError("Illegal opponent action")
                env.step(int(move))
                steps += 1
                # last() accumulates rewards since that player's previous turn.
                # Instant rewards include the last move even when the cap intervenes.
                total += float(env.rewards[seat])
                if not isfinite(total):
                    raise ValueError("Non-finite episode return")
            return score(Episode(steps, total, terminated, truncated))

    return Task(name, goal, inputs, outputs, run, feedback, case_group)
