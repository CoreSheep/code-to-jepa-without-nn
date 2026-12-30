"""A policy designs a map. An independent solver judges the resulting tiles."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.level_design import (
    HEIGHT,
    Terrain,
    board,
    coach,
    layout,
    shortest_path,
    task,
)
from trinkle import InvalidPolicy, evaluate, optimize, run_test


class LevelDesign(unittest.TestCase):
    def test_playable_detour_and_missing_landing(self):
        terrain = Terrain(1, 3, 0, 5, 4, 9)
        self.assertEqual(shortest_path(board(terrain, 4)), 8)
        self.assertEqual(shortest_path(board(terrain, 5)), 10)
        for row in (3, 6):
            with self.subTest(row=row):
                self.assertIsNone(shortest_path(board(terrain, row)))

    def test_distinct_terrain_and_bounded_placement(self):
        terrains = {task.case_group(seed) for seed in range(50)}
        self.assertGreater(len(terrains), 40)
        report = evaluate(task, range(50))
        self.assertGreater(report.passes, 0)
        self.assertLess(report.passes, 50)
        for row in ("-1", str(HEIGHT)):
            with self.subTest(row=row), self.assertRaises(InvalidPolicy):
                evaluate(task, [1], {"bridge": row})

    def select(self):
        out = Path(self.enterContext(TemporaryDirectory())) / "design"
        result = optimize(
            task,
            coach,
            out=out,
            rounds=2,
            seed=19,
            train_size=16,
            validation_size=16,
            test_size=32,
            defer_test=True,
        )
        return out, result

    def test_offline_revision_then_one_fresh_test(self):
        out, result = self.select()
        self.assertEqual(result["decisions"], ["accept", "accept"])
        self.assertGreater(result["validation"]["gained"], 0)
        self.assertIsNone(result["test"])
        self.assertFalse((out / "freeze.json").exists())
        test = run_test(task, out=out)["test"]
        self.assertEqual(test["selected"]["passes"], 32)
        self.assertEqual(test["lost"], 0)

        plan = json.loads((out / "plan.json").read_text())
        seeds = plan["development"] + plan["confirmation"] + plan["validation"]
        seeds += json.loads((out / "freeze.json").read_text())["seeds"]
        self.assertEqual(len({layout(seed) for seed in seeds}), len(seeds))

    def test_selected_placement_matches_shortest_of_all_possible_bridges(self):
        out, _ = self.select()
        rule = json.loads((out / "best.json").read_text())
        report = evaluate(task, range(50), rule)
        for seed, trial in zip(report.seeds, report.trials, strict=True):
            with self.subTest(seed=seed):
                terrain = layout(seed)
                lengths = [shortest_path(board(terrain, row)) for row in range(HEIGHT)]
                self.assertEqual(
                    trial.metrics["steps"], min(d for d in lengths if d is not None)
                )
