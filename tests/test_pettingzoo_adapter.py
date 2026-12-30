"""AEC turn, reward and visibility invariants independent of PettingZoo."""

import unittest
from contextlib import closing
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

from trinkle import InvalidPolicy, Output, Trial, evaluate
from trinkle.adapters.pettingzoo import aec_task


class Duel:
    """The rival acts first. The controlled player earns rewards on both turns."""

    def __init__(self, timeout=False):
        self.timeout = timeout
        self.actions = []
        self.closed = False

    def reset(self, *, seed):
        self.seed = seed
        self.agents = ["rival", "hero"]

    def agent_iter(self, max_iter):
        for self.player in ("rival", "hero", "rival", "hero")[:max_iter]:
            yield self.player

    def action_space(self, player):
        return SimpleNamespace(n=2)

    def last(self):
        if len(self.actions) >= 2:
            return (
                None,
                (3 if self.player == "hero" else -5),
                not self.timeout,
                self.timeout,
                {},
            )
        if self.player == "rival":
            return {"private": 99, "action_mask": [1, 0]}, 0, False, False, {}
        return {"x": 1}, 2, False, False, {"action_mask": [0, 1], "seed": self.seed}

    def step(self, action):
        self.actions.append(action)
        if action is None:
            self.agents.remove(self.player)
            self.rewards = dict.fromkeys(self.agents, 0)
        else:
            amount = 2 if self.player == "rival" else 3
            self.rewards = {"hero": amount, "rival": -amount}

    def close(self):
        self.closed = True


def duel(env, **options):
    config = {
        "name": "duel",
        "goal": "Play a legal move",
        "seat": "hero",
        "inputs": ("x",),
        "outputs": {"move": Output("x", 0, 1)},
        "make_env": lambda: env,
        "observe": lambda state, legal: state,
        "action": lambda out: int(out["move"]),
        "opponent": lambda player, state, legal, rng: legal[0],
        "score": lambda e: Trial(
            e.terminated,
            e.total_reward,
            {
                "steps": e.steps,
                "capped": e.capped,
                "truncated": e.truncated,
            },
        ),
        "max_steps": 2,
    }
    return aec_task(**(config | options))


class PettingZooTests(unittest.TestCase):
    def test_only_own_fields_reach_policy_and_dead_steps_are_free(self):
        env = Duel()
        act = Mock(return_value={"move": 1})
        trial = duel(env).run(act, 123)
        act.assert_called_once_with(x=1.0)
        self.assertEqual(env.seed, 123)
        self.assertEqual(env.actions, [0, 1, None, None])
        self.assertTrue(env.closed and trial.passed)
        self.assertEqual(trial.score, 5)
        self.assertEqual(
            trial.metrics, {"steps": 2, "capped": False, "truncated": False}
        )

    def test_truncation_at_limit_and_forced_cutoff_are_distinct(self):
        trial = evaluate(duel(Duel(timeout=True)), [12]).trials[0]
        self.assertFalse(trial.passed)
        self.assertTrue(trial.metrics["truncated"])
        self.assertFalse(trial.metrics["capped"])
        env = Duel()
        trial = evaluate(duel(env, max_steps=1), [13]).trials[0]
        self.assertEqual(env.actions, [0])
        self.assertEqual(trial.score, 2)
        self.assertTrue(trial.metrics["capped"])
        self.assertTrue(env.closed)

    def test_masks_in_info_and_observation_are_both_enforced(self):
        env = Duel()
        with self.assertRaises(InvalidPolicy):
            evaluate(duel(env), [1], {"move": "0"})
        self.assertEqual(env.actions, [0])
        self.assertTrue(env.closed)
        bad = Duel()
        with self.assertRaisesRegex(ValueError, "opponent"):
            evaluate(duel(bad, opponent=lambda *_: 1), [2])
        self.assertEqual(bad.actions, [])
        self.assertTrue(bad.closed)

    def test_multibinary_is_not_a_scalar_discrete_action_space(self):
        env = Duel()
        env.action_space = Mock(return_value=SimpleNamespace(n=2, shape=(2,)))
        with self.assertRaisesRegex(ValueError, "discrete action space"):
            evaluate(duel(env), [1])
        self.assertEqual(env.actions, [])
        self.assertTrue(env.closed)

    def test_invalid_budget_seat_or_observation(self):
        with self.assertRaises(ValueError):
            duel(Duel(), max_steps=0)
        for changes in (
            {"seat": "other"},
            {"observe": lambda *_: {"x": 0, "private": 1}},
        ):
            env = Duel()
            with self.assertRaises(ValueError):
                evaluate(duel(env, **changes), [1])
            self.assertTrue(env.closed)


@unittest.skipUnless(
    find_spec("pettingzoo") and find_spec("pygame"), "requires PettingZoo classic"
)
class TicTacToeTests(unittest.TestCase):
    def test_asymmetric_positions_match_the_games_action_numbering(self):
        from examples.tictactoe import make_env, observe, task
        from trinkle.policy import rules

        play = rules(task, task.baseline())
        for moves, win, chosen in (((0, 3, 1, 4), 2, 2), ((0, 3, 7, 4), -1, 5)):
            with self.subTest(moves=moves), closing(make_env()) as env:
                env.reset(seed=7)
                for move in moves:
                    env.step(move)
                state, *_ = env.last()
                legal = tuple(i for i, ok in enumerate(state["action_mask"]) if ok)
                fields = observe(state, legal)
                self.assertEqual((fields["win"], fields["block"]), (win, 5))
                actual = round(play(fields)["move"])
                self.assertIn(actual, legal)
                self.assertEqual(actual, chosen)
                env.step(actual)
                self.assertEqual(env.rewards["player_1"], int(win == chosen))

    def test_real_tictactoe_win_draw_replay_and_illegal_move(self):
        from examples.tictactoe import task

        first = evaluate(task, [40100, 100007])
        self.assertEqual(first, evaluate(task, first.seeds))
        self.assertEqual(
            first.trials,
            (
                Trial(True, 1, {"moves": 5}),
                Trial(False, 0, {"moves": 9}),
            ),
        )
        with self.assertRaises(InvalidPolicy):
            evaluate(task, [40100], {"move": "4"})
