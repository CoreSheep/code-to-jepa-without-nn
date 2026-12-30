"""Recount the matched runs and replay the recorded test cases without a new draw."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from trinkle import evaluate, records
from trinkle.splits import AUDIT
from validation import memory_ablation as bench
from validation import memory_transfer as transfer

EVIDENCE = Path(__file__).resolve().parents[1] / "validation" / "memory-results.jsonl"


class MemoryEvidence(unittest.TestCase):
    def test_transfer_allocations_and_costs(self):
        _, main = bench.blocks("drift")
        seen = set(map(bench.world, main))
        for src, dst in transfer.allocations():
            used = set()
            for _, plan in (src, dst):
                self.assertTrue(seen.isdisjoint(map(bench.world, plan["validation"])))
                for stage in ("development", "confirmation", "validation"):
                    for case in plan[stage]:
                        key = bench.world(case)
                        self.assertNotIn(key, used)
                        used.add(key)
                seen.update(used)
        with TemporaryDirectory() as home, patch.object(bench, "BLOCKS", 1):
            root = Path(home) / "transfer"
            result = transfer.compare(root)
            self.assertFalse(list(root.rglob("test.sqlite")))
            for mode in ("cold", "warm"):
                arm = result["totals"][mode]
                self.assertEqual((arm["calls"], arm["probes"]), (24, 0))

    def test_recount_selections_and_replay_reserved_tests(self):
        studies, tests = {}, {}
        for line in EVIDENCE.read_text().splitlines():
            row = json.loads(line)
            if "test" in row:
                self.assertNotIn(row["test"], tests)
                tests[row["test"]] = row
                continue
            study = studies.setdefault(row.pop("study"), {})
            arms = study.setdefault(row.pop("block"), {})
            mode = row.pop("mode")
            self.assertNotIn(mode, arms)
            arms[mode] = row
            row["mask"] = [int(x) for x in row["mask"]]
            self.assertEqual(row["passes"], sum(row["mask"]))
            self.assertEqual(
                row["passes"] - row["baseline"], row["gained"] - row["lost"]
            )
        self.assertEqual(set(tests), set(bench.TASKS))
        sources = studies.pop("transfer")
        self.assertEqual(set(sources), {str(s[0]) for s, _ in transfer.allocations()})
        for arms in sources.values():
            self.assertEqual(set(arms), {"warm", "cold", "source"})
        self.assertEqual(set(studies), set(bench.TASKS))
        for name, task in bench.TASKS.items():
            study, test = studies[name], tests[name]
            plans, excluded = bench.blocks(name)
            self.assertEqual(set(study), {str(s) for s, _ in plans})
            for arms in study.values():
                self.assertEqual(set(arms), set(bench.MODES))
                for row in arms.values():
                    self.assertEqual(len(row["mask"]), bench.SIZES[name][1])
            self.assertEqual(test["choice"], bench.summarize(name, study)["choice"])
            seeds, policy = test["seeds"], test["policy"]
            self.assertEqual(records.digest(records.serialize(policy)), test["sha256"])
            group = task.case_group or int
            held = set(map(group, seeds))
            self.assertEqual(len(held), 64)
            self.assertEqual(len(seeds), 64)
            self.assertTrue(all(s in AUDIT for s in seeds))
            self.assertTrue(held.isdisjoint(map(group, excluded)))
            ref, selected = evaluate(task, seeds), evaluate(task, seeds, policy)
            outcome = test["comparison"]
            self.assertEqual(ref.summary(), outcome["baseline"])
            self.assertEqual(selected.summary(), outcome["selected"])
            pairs = list(zip(ref.trials, selected.trials, strict=True))
            self.assertEqual(
                sum(a.passed and not b.passed for a, b in pairs), outcome["lost"]
            )
            self.assertEqual(
                sum(not a.passed and b.passed for a, b in pairs), outcome["gained"]
            )
