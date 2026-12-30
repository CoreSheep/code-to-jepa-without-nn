"""Audit the archived test split independently of task success."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from validation.holdout import OLD, PLAN, draw, jobs
from validation.verify import DATA, DIMS, check_draw, load, recount


class HeldOutTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load("plan.json")
        cls.rows = [
            json.loads(line)
            for line in (DATA / "holdout.jsonl").read_text().splitlines()
        ]

    def test_replay_rejects_source_or_manifest_changes(self):
        from validation.evidence import published

        for name in (
            "src/trinkle/tasks/pen/hand.py",
            "src/trinkle/tasks/pen/__init__.py",
        ):
            self.assertIn(name, published())
            with (
                self.subTest(source=name),
                patch(
                    "validation.holdout.fingerprints",
                    return_value=published() | {name: "changed"},
                ),
                self.assertRaisesRegex(ValueError, "frozen controllers"),
            ):
                jobs(PLAN)
        with (
            patch("validation.evidence.REPLAY_SHA", "0" * 64),
            self.assertRaisesRegex(ValueError, "replay source manifest"),
        ):
            jobs(PLAN)

    def test_legacy_signature_only_accepted_for_original_plan(self):
        with TemporaryDirectory() as folder:
            copy = Path(folder) / "modified-plan.json"
            copy.write_bytes(PLAN.read_bytes())
            self.assertEqual(jobs(copy), jobs(PLAN))
            plan = json.loads(copy.read_bytes())
            plan["seeds"].reverse()
            copy.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "changed since the draw"):
                jobs(copy)

    def test_replay_checks_each_trial_even_when_totals_match(self):
        from validation.verify import compare_replay

        raw = (DATA / "holdout.jsonl").read_bytes()
        first, second, rest = raw.split(b"\n", 2)
        compare_replay(raw, raw)
        with self.assertRaisesRegex(ValueError, "trial 1$"):
            compare_replay(raw, b"\n".join((second, first, rest)))
        with self.assertRaisesRegex(ValueError, "trial 2$"):
            compare_replay(raw, first + b"\n")
        with self.assertRaisesRegex(ValueError, "trial 1001$"):
            compare_replay(raw, raw + first)

    def test_exact_schedule_and_ranges(self):
        check_draw(self.plan, self.rows, OLD)
        self.assertEqual(
            jobs(PLAN), [(r["task"], r["group"], r["seed"]) for r in self.rows]
        )
        self.assertEqual(len(recount(self.rows)), 14)

    def test_missing_or_reused_seeds_rejected(self):
        with self.assertRaises(ValueError):
            check_draw(self.plan, self.rows[:-1], OLD)
        seeds = self.plan["seeds"].copy()
        seeds[0] = seeds[-1]
        with self.assertRaises(ValueError):
            check_draw(dict(self.plan, seeds=seeds), self.rows, OLD)
        with TemporaryDirectory() as folder:
            plan = Path(folder) / "draw.json"
            draw(plan)
            self.assertEqual(len(jobs(plan)), 1000)
            with self.assertRaises(FileExistsError):
                draw(plan)

    def test_fresh_comparison_rejects_reuse_and_unscheduled_cases(self):
        from validation.evidence import published
        from validation.verify import check_fresh

        archived = set(self.plan["seeds"])
        seeds = [s for s in range(2_050_000_000, 2_050_002_000) if s not in archived]
        plan = {"seeds": seeds[:1000], "signature": published()}
        # Construct a second log with the original pass flags and distinct positions.
        rows = []
        for r, seed in zip(self.rows, plan["seeds"], strict=True):
            start = list(r["start"])
            if r["task"] != "atari":
                start[0] += 1e-10
            rows.append(dict(r, seed=seed, start=start))
        self.assertEqual(check_fresh(plan, rows, self.rows), recount(self.rows))
        with self.assertRaisesRegex(ValueError, "Seed reused"):
            check_fresh(dict(plan, seeds=self.plan["seeds"]), rows, self.rows)
        with self.assertRaisesRegex(ValueError, "start reused"):
            check_fresh(
                plan, [dict(rows[0], start=self.rows[0]["start"]), *rows[1:]], self.rows
            )
        with self.assertRaisesRegex(ValueError, "schedule"):
            check_fresh(plan, rows[::-1], self.rows)
        with self.assertRaisesRegex(ValueError, "different simulator"):
            check_fresh(dict(plan, signature={}), rows, self.rows)

    def test_positions_follow_seeds(self):
        # Reconstruct the geometry independently of the simulator's reset method.
        # Compare starts with the development, demo and original evaluation seeds.
        previous = {2026, 2027, *range(40100, 40200)}
        previous.update(r["seed"] for r in OLD["runs"])
        seen = {}
        for task, dim in DIMS.items():
            if task == "atari":
                continue
            limit = 1 if task == "penspin" else 12
            seen[task] = {
                tuple(np.random.default_rng(s).uniform(-limit, limit, dim).round(6))
                for s in previous
            }
        for r in self.rows:
            task, seed = r["task"], r["seed"]
            if task == "atari":
                continue
            rng = np.random.default_rng(seed)
            shifted = r["group"] == "shifted"
            if task == "penspin":
                offset = rng.uniform(-1, 1)
                if shifted:
                    offset = np.sign(offset) * (1 + 3 * abs(offset))
                expected = [offset]
            else:
                limit = 20 if shifted else 12
                expected = rng.uniform(-limit, limit, DIMS[task])
                while shifted and max(abs(expected)) <= 12:
                    expected = rng.uniform(-limit, limit, DIMS[task])
            np.testing.assert_allclose(r["start"], expected, atol=5.1e-7, rtol=0)
            position = tuple(r["start"])
            self.assertNotIn(position, seen[task])
            seen[task].add(position)

    def test_duplicate_start_rejected_even_with_different_seeds(self):
        rows = self.rows.copy()
        repeat = next(
            i
            for i, row in enumerate(rows)
            if i and row["task"] == "jepa" and row["group"] == "standard"
        )
        rows[repeat] = dict(rows[repeat], start=rows[0]["start"])
        with self.assertRaises(ValueError):
            recount(rows)

    def test_published_counts_and_demo_links(self):
        sizes = load("policy-sizes.json")["by_task"]
        counts = recount(self.rows)
        readme = (DATA.parent / "README.md").read_text()
        table = [line for line in readme.splitlines() if line.startswith("| 0")]
        for i, (task, line) in enumerate(zip(DIMS, table, strict=True), 1):
            number, _, size, standard, shifted, demo = [
                field.strip() for field in line.split("|")[1:-1]
            ]
            self.assertEqual(number, f"{i:02}")
            self.assertEqual(size, f"{sizes[task] / 1024:.2f} KiB")
            for label, value in (("standard", standard), ("shifted", shifted)):
                passed, total = counts[task, label]
                self.assertEqual(value, f"{passed}/{total}")
            self.assertIn(f"[{number}]", demo)
            self.assertRegex(
                readme,
                rf"(?m)^\[{number}\]: https://github.com/.*/{number}-[\w-]+\.mp4$",
            )
