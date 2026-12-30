"""Adapter regressions against the original simulator entry points."""

import unittest

from trinkle import evaluate
from trinkle.tasks import load


class SimulatorAdapters(unittest.TestCase):
    def test_penspin_has_the_same_contacts_and_a_controllable_launch(self):
        from trinkle.tasks.pen.hand import Spin, evaluate_spin

        with Spin("penspin", 40100) as scene:
            expected = evaluate_spin(scene, 40100)[0]
        task = load("penspin")
        original = evaluate(task, [40100]).trials[0]
        self.assertEqual(original.metrics, expected["end"])
        self.assertTrue(original.passed)
        changed = evaluate(task, [40100], {"rate": "10"}).trials[0]
        self.assertFalse(changed.passed)
        self.assertEqual(evaluate(task, [40100]).trials[0], original)

    def test_invalid_motor_target_is_not_scored_as_an_ordinary_miss(self):
        from trinkle import InvalidPolicy

        with self.assertRaises(InvalidPolicy):
            evaluate(load("jepa"), [40100], {"u0": "9"})

    def test_adapters_match_original_scorers(self):
        from trinkle.tasks.gym.control import Control, evaluate_control
        from trinkle.tasks.tabletop.docking import DockingScene, evaluate_docking
        from trinkle.tasks.tabletop.tracking import evaluate_reactive
        from trinkle.tasks.tabletop.upstream import Scene
        from trinkle.tasks.tabletop.upstream import evaluate as tabletop_score

        references = {
            "jepa": (Scene, tabletop_score),
            "tracking": (Scene, evaluate_reactive),
            "cube": (Scene, tabletop_score),
            "marker": (Scene, tabletop_score),
            "airpods": (DockingScene, evaluate_docking),
            "atari": (Control, evaluate_control),
            "pendulum": (Control, evaluate_control),
            "reacher": (Control, evaluate_control),
        }
        for name, (factory, score) in references.items():
            with self.subTest(task=name):
                with factory(name, 40100) as scene:
                    expected = score(scene, 40100)[0]
                expected["end"].pop("impacts", None)
                result = evaluate(load(name), [40100]).trials[0]
                self.assertEqual(result.passed, expected["pass_trial"])
                self.assertEqual(result.metrics, expected["end"])
