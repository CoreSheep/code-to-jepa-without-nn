"""Adapter regressions against the original simulator entry points."""

import unittest

from hl import evaluate
from hl.tasks import load


class SimulatorAdapters(unittest.TestCase):
    def test_penspin_has_the_same_contacts_and_a_controllable_launch(self):
        from lab import components

        factory, score = components("penspin")
        with factory("penspin", 40100) as scene:
            expected = score(scene, 40100)[0]
        task = load("penspin")
        original = evaluate(task, [40100]).trials[0]
        self.assertEqual(original.metrics, expected["end"])
        self.assertTrue(original.passed)
        changed = evaluate(task, [40100], {"rate": "10"}).trials[0]
        self.assertFalse(changed.passed)
        self.assertEqual(evaluate(task, [40100]).trials[0], original)

    def test_invalid_motor_target_is_not_scored_as_an_ordinary_miss(self):
        from hl import InvalidPolicy

        with self.assertRaises(InvalidPolicy):
            evaluate(load("jepa"), [40100], {"u0": "9"})

    def test_atari_and_tabletop_match_frozen_scorers(self):
        from lab import components
        from tracking import evaluate_reactive

        for name in ("jepa", "tracking", "cube", "marker", "airpods", "atari"):
            with self.subTest(task=name):
                factory, score = components(name)
                with factory(name, 40100) as scene:
                    if name == "tracking":
                        score = evaluate_reactive
                    expected = score(scene, 40100)[0]
                expected["end"].pop("impacts", None)
                result = evaluate(load(name), [40100]).trials[0]
                self.assertEqual(result.passed, expected["pass_trial"])
                self.assertEqual(result.metrics, expected["end"])
