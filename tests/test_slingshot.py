"""Development-only physical and policy checks for the slingshot game."""

import unittest
from itertools import pairwise

from trinkle import InvalidPolicy, evaluate
from trinkle.games import slingshot as game
from trinkle.policy import checked, rules


def replay(name, seed=100000):
    frames = []
    act = checked(game.task, rules(game.task, game.CANDIDATES[name]))
    result = game.play(act, seed, record=frames.append)
    return result, frames


class Slingshot(unittest.TestCase):
    def test_exact_replay_and_new_target_layouts(self):
        result, frames = replay("bank_intercept")
        self.assertEqual((result, frames), replay("bank_intercept"))
        self.assertNotEqual(frames[0], replay("bank_intercept", 100001)[1][0])
        report = evaluate(game.task, [100000], game.CANDIDATES["bank_intercept"])
        self.assertEqual(report.trials, (result,))
        self.assertEqual(
            len(frames), 1 + game.SHOTS * (game.PULL + game.RELEASE + game.FLIGHT)
        )

    def test_shots_bounce_touch_and_return_to_sling(self):
        result, frames = replay("bank_intercept")
        self.assertTrue(result.passed)
        self.assertEqual(result.metrics["bank_hits"], game.SHOTS)
        self.assertGreaterEqual(result.metrics["bounces"], game.SHOTS)
        self.assertEqual(
            len({(f["target_x"], f["target_y"]) for f in frames}), game.SHOTS
        )
        for previous, frame in pairwise(frames):
            self.assertLessEqual(
                abs(frame["launcher_x"] - previous["launcher_x"]),
                game.TRAVEL / game.FPS + 1e-8,
            )
            self.assertTrue(
                game.BALL_RADIUS <= frame["x"] <= game.WIDTH - game.BALL_RADIUS
            )
            if frame["score"] > previous["score"]:
                self.assertFalse(previous["hit"])
                self.assertTrue(frame["hit"])
                distance2 = (frame["x"] - frame["target_x"]) ** 2 + (
                    frame["y"] - frame["target_y"]
                ) ** 2
                self.assertLessEqual(
                    distance2, (game.BALL_RADIUS + game.TARGET_RADIUS) ** 2
                )
            if frame["catches"] > previous["catches"]:
                self.assertAlmostEqual(frame["y"], game.LAUNCH_Y)
                self.assertLessEqual(
                    abs(frame["x"] - frame["launcher_x"]), game.HALF_SPAN
                )
        self.assertEqual(frames[-1]["catches"], game.SHOTS)

    def test_first_miss_stops_the_game(self):
        result, frames = replay("direct")
        self.assertFalse(result.passed)
        self.assertEqual(result.metrics["shots"], result.metrics["catches"] + 1)
        self.assertEqual(frames[-1]["phase"], "miss")
        self.assertGreaterEqual(frames[-1]["y"], game.HEIGHT + game.BALL_RADIUS)

    def test_rule_quality_and_bounds(self):
        reports = {
            label: evaluate(game.task, range(100000, 100016), rule)
            for label, rule in {
                "baseline": game.task.baseline(),
                **game.CANDIDATES,
            }.items()
        }
        winner = reports["bank_intercept"]
        self.assertEqual(winner.passes, 16)
        self.assertGreater(winner.passes, reports["baseline"].passes)
        self.assertGreater(winner.passes, reports["bank_track"].passes)
        self.assertGreater(winner.mean, reports["direct_intercept"].mean)
        for policy in ({"aim": "801"}, {"catch_x": "-1"}, {"aim": "seed"}):
            with self.subTest(policy=policy), self.assertRaises(InvalidPolicy):
                evaluate(game.task, [100000], policy)
