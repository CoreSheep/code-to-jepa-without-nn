"""Contract tests for the optional single-agent Gymnasium adapter."""

import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from tests import source_env
from trinkle import InvalidPolicy, Output, Trial, evaluate, optimize, run_test
from trinkle.adapters.gymnasium import gymnasium_task


class Counter:
    """A two-step environment with private reset data and a configurable ending."""

    def __init__(self, terminated=True, truncated=False):
        self.ending = terminated, truncated
        self.actions = []
        self.closed = False
        self.action_space = self

    def contains(self, action):
        return type(action) is int and action in (0, 1)

    def reset(self, *, seed):
        self.seed = seed
        return {"x": 0, "private": 1}, {"seed": seed}

    def step(self, action):
        self.actions.append(action)
        flags = self.ending if len(self.actions) == 2 else (False, False)
        return {"x": 1}, action - 0.25, *flags, {"step": len(self.actions)}

    def close(self):
        self.closed = True


def counter_task(factory, **options):
    config = {
        "name": "counter",
        "goal": "Follow x",
        "inputs": ("x",),
        "outputs": {"move": Output("x", 0, 1)},
        "make_env": factory,
        "observe": lambda state: {"x": state["x"]},
        "action": lambda command: int(command["move"]),
        "score": lambda end: Trial(end.terminated, end.total_reward),
        "max_steps": 3,
    }
    return gymnasium_task(**(config | options))


class GymnasiumAdapterTests(unittest.TestCase):
    def test_seeded_fresh_environments_and_policy_boundary(self):
        first, second = Counter(), Counter()
        task = counter_task(Mock(side_effect=[first, second]))
        seen = []

        def act(**obs):
            seen.append(obs)
            return {"move": obs["x"]}

        self.assertEqual(task.run(act, 21), Trial(True, 0.5))
        self.assertEqual(seen, [{"x": 0.0}, {"x": 1.0}])
        self.assertEqual(evaluate(task, [22], {"move": "1"}).mean, 1.5)
        self.assertEqual((first.seed, second.seed), (21, 22))
        self.assertEqual((first.actions, second.actions), ([0, 1], [1, 1]))
        self.assertTrue(first.closed and second.closed)

    def test_each_end_reason_reaches_the_scorer(self):
        for terminated, truncated, capped in (
            (True, False, False),
            (False, True, False),
            (True, True, False),
            (False, False, True),
        ):
            with self.subTest(terminated=terminated, truncated=truncated):
                env = Counter(terminated, truncated)

                score = Mock(return_value=Trial(True))
                evaluate(counter_task(Mock(return_value=env), score=score), [123])
                (end,) = score.call_args.args
                self.assertEqual(end.terminated, terminated)
                self.assertEqual(end.truncated, truncated)
                self.assertEqual(end.capped, capped)
                self.assertEqual(end.steps, 3 if capped else 2)
                self.assertEqual(end.info, {"step": end.steps})
                self.assertEqual(end.observation, {"x": 1})
                self.assertTrue(env.closed)

    def test_invalid_inputs_and_actions_stop_before_step_and_close(self):
        for changes, error in (
            ({"observe": lambda state: state}, ValueError),
            ({"observe": lambda _: {"x": float("nan")}}, ValueError),
            ({"observe": lambda _: {"x": "1"}}, ValueError),
            ({"action": lambda _: 10}, InvalidPolicy),
        ):
            with self.subTest(changes=changes):
                env = Counter()
                with self.assertRaises(error):
                    evaluate(counter_task(Mock(return_value=env), **changes), [123])
                self.assertFalse(env.actions)
                self.assertTrue(env.closed)

    def test_exception_during_reset_closes_the_environment(self):
        env = Counter()
        env.reset = Mock(side_effect=RuntimeError("broken reset"))
        with self.assertRaisesRegex(RuntimeError, "broken reset"):
            evaluate(counter_task(lambda: env), [1])
        self.assertTrue(env.closed)

    def test_invalid_budget_is_rejected_at_construction(self):
        for size in (0, True, 1.1):
            with self.assertRaises(ValueError):
                counter_task(Counter, max_steps=size)

    def test_example_does_not_import_gymnasium_until_run(self):
        subprocess.run(
            [sys.executable, "-S", "-m", "trinkle", "init", "examples.cartpole:task"],
            env=source_env(),
            check=True,
            capture_output=True,
        )

    @unittest.skipUnless(find_spec("gymnasium"), "optional Gymnasium dependency")
    def test_real_cartpole_balance_and_failure(self):
        from examples.cartpole import task

        self.assertEqual(evaluate(task, [40100, 40101]).passes, 2)
        failed = evaluate(task, [40100], {"force": "1"}).trials[0]
        self.assertFalse(failed.passed)
        self.assertLess(failed.metrics["steps"], 500)

    @unittest.skipUnless(find_spec("gymnasium"), "optional Gymnasium dependency")
    def test_real_cartpole_fixed_proposal_and_deferred_test(self):
        from examples.cartpole import task

        out = Path(self.enterContext(TemporaryDirectory())) / "run"
        selection = optimize(
            task,
            lambda _: json.dumps(task.baseline()),
            initial={"force": "1"},
            out=out,
            seed=15,
            rounds=1,
            train_size=2,
            validation_size=2,
            test_size=2,
            defer_test=True,
        )
        self.assertEqual(selection["decisions"], ["accept"])
        self.assertIsNone(selection["test"])
        final = run_test(task, out=out)["test"]
        self.assertEqual(final["baseline"]["total"], 2)
        self.assertEqual(final["selected"]["total"], 2)
        self.assertGreater(final["selected"]["mean"], final["baseline"]["mean"])
