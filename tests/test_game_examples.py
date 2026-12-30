"""The rules linked in the gallery must run without a renderer or a model."""

import json
import unittest
from pathlib import Path

from trinkle import evaluate
from trinkle.games import mosaic, orchard, slingshot


class GameExamples(unittest.TestCase):
    def test_gallery_rules_reproduce_the_demo_outcomes(self):
        root = Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text()
        for game, rule, metrics in (
            (orchard, "smooth_space", {"peak": 384, "moves": 98}),
            (mosaic, "well_seal", {"lines": 26, "moves": 60}),
            (slingshot, "bank_intercept", {"hits": 7, "catches": 7}),
        ):
            with self.subTest(game=game.task.name):
                path = f"validation/arcade/{game.task.name}.json"
                self.assertIn(f"]({path})", readme)
                policy = json.loads((root / path).read_bytes())
                self.assertEqual(policy, game.CANDIDATES[rule])
                trial = evaluate(game.task, [40100], policy).trials[0]
                self.assertTrue(trial.passed)
                for key, value in metrics.items():
                    self.assertEqual(trial.metrics[key], value)
