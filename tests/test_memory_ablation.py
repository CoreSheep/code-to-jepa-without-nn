"""Small independent fixtures for the deferred, paired memory comparison."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from trinkle import records
from validation import memory_ablation as bench


class MemoryAblation(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_validation_groups_are_isolated_across_the_whole_task(self):
        for name, task in bench.TASKS.items():
            group = task.case_group or int
            plans, excluded = bench.blocks(name)
            self.assertEqual(len(plans), 12)
            seen, validation = set(), set()
            for _, plan in plans:
                seeds = plan["development"] + plan["confirmation"] + plan["validation"]
                current = set(map(group, seeds))
                held = set(map(group, plan["validation"]))
                self.assertEqual(len(current), len(seeds))
                self.assertTrue(current.isdisjoint(validation))
                self.assertTrue(held.isdisjoint(seen))
                seen.update(current)
                validation.update(held)
            self.assertEqual(set(map(group, excluded)), seen)

    def test_repair_interpolates_an_older_gain_and_exploration_changes_direction(self):
        output, rule, _ = bench.MODELS["drift"]
        context = {
            "incumbent": {output: rule.format(1, 0, 0, 0)},
            "previous": [{"proposal": {output: rule.format(1, 0, 0, 1)}}],
            "feedback": {"mean": -1},
            "memory": {
                "changes": {output: rule.format(1, 0.5, 0, 0)},
                "advice": "repair",
                "gained": 1,
                "lost": 1,
                "mean_delta": 0,
            },
        }

        def draft():
            reply = bench.propose("drift", "axis", context)
            return json.loads(reply)[output]

        repaired = draft()
        self.assertEqual(repaired, rule.format(1.0, 0.25, 0.0, 0.0))
        context["memory"]["advice"] = "explore"
        self.assertNotEqual(draft(), repaired)
        first = draft()
        self.assertEqual(first, draft())

    def tiny(self, name, mode):
        with patch.dict(bench.SIZES, {name: (4, 4)}), patch.object(bench, "BLOCKS", 1):
            plans, excluded = bench.blocks(name)
            seed, plan = plans[0]
            return bench.measure(name, mode, self.root / mode, seed, plan, excluded)

    def test_off_counts_real_trials_without_reading_strategy(self):
        row = self.tiny("drift", "off")
        self.assertEqual(row["calls"], 24)
        self.assertEqual(row["probes"], 0)
        self.assertFalse((self.root / "off" / "strategy.json").exists())
        self.assertGreaterEqual(row["trials"], (2 + row["scored"]) * 4)

    def test_extra_answers_are_scored_as_ordinary_and_never_open_a_test(self):
        row = self.tiny("drift", "extra")
        self.assertEqual((row["calls"], row["probes"]), (28, 0))
        out = self.root / "extra"
        events = [
            json.loads(e) for e in (out / "events.jsonl").read_text().splitlines()
        ]
        extras = [e for e in events if len(e["attempts"]) == 3]
        self.assertEqual([e["round"] for e in extras], [4, 6, 8, 10])
        self.assertEqual(
            [e["attempts"][-1]["member"] for e in extras], ["axis", "mix"] * 2
        )
        self.assertFalse((out / "test.sqlite").exists())
        self.assertFalse((out / "audit.json").exists())
        self.assertIsNone(bench.read(out / "summary.json")["test"])

    def test_challenges_and_probe_costs_include_repeated_drafts(self):
        row = self.tiny("catch", "adaptive")
        self.assertEqual(row["target"]["calls"], 4)
        self.assertEqual(row["calls"], 48 + row["probes"])
        self.assertGreater(row["repeated"], 0)
        self.assertEqual(row["promotions"], 0)
        self.assertEqual(row["mask"], [True] * 4)

    def test_paired_selection_counts_regressions_and_uses_earliest_tie(self):
        def row(mask, lost=0):
            return {
                "mask": mask,
                "passes": sum(mask),
                "mean": 0,
                "lost": lost,
                "repeated": 0,
                "scored": 2,
                "calls": 2,
                "probes": 0,
                "duplicate": 0,
                "target": None,
            }

        arms = {
            "off": row([1, 0, 0, 0]),
            "fixed": row([1, 1, 0, 0]),
            "adaptive": row([0, 1, 1, 1], 1),
            "extra": row([1, 1, 0, 0]),
        }
        result = bench.summarize("drift", {"9": arms, "7": arms})
        self.assertEqual(result["choice"], "drift/7/fixed")
        pair = result["paired"]["adaptive-extra"]
        self.assertEqual((pair["gained"], pair["lost"]), (4, 2))
        self.assertEqual(pair["interval"], [0.25, 0.25])
        self.assertEqual(result["totals"]["adaptive"]["misses"], 2)

    def test_post_test_overlap_uses_every_block_and_equivalent_worlds(self):
        chosen = "drift/1/fixed"
        for seed in ("1", "2"):
            out = self.root / "drift" / seed / "off"
            out.mkdir(parents=True)
            plan = {
                "development": [int(seed) * 4],
                "validation": [],
                "confirmation": [],
            }
            records.write(out / "plan.json", plan)
        records.write(
            self.root / "report.json",
            {"drift": {"choice": chosen, "blocks": {"1": {}, "2": {}}}},
        )
        (self.root / chosen).mkdir()
        records.write(self.root / chosen / "audit.json", {"selected": {"seeds": [11]}})
        self.assertEqual(bench.audit_overlap(self.root, "drift"), 1)
