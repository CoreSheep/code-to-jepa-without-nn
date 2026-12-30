"""Transfer only reviewed strategy choices, with private split provenance."""

import json
import random
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from trinkle import presets, records
from trinkle.games import mosaic
from trinkle.splits import AUDIT, SplitPlan, check_test, draw_test

TEAM = {
    "parallelism": 2,
    "challenge": True,
    "members": [
        {"name": name, "agent": "custom", "focus": "", "fingerprint": name * 64}
        for name in ("a", "b")
    ],
    "memory": {"schema": 1, "mode": "adaptive", "probe_calls": 4},
}
STRATEGIES = {
    "a": {"advice": "explore", "retrieve": "losses"},
    "b": {"advice": "repair", "retrieve": "gains"},
}
SIZES = {"rounds": 2, "train_size": 2, "validation_size": 1, "test_size": 3, "seed": 3}


def plan_for(task, options):
    split = SplitPlan.draw(
        **SIZES, group=task.case_group, exclude=options.get("lineage")
    )
    return {
        **split.data(),
        **options,
        "task": task.name,
        "task_revision": task.revision,
        "contract": records.task_contract(task),
        "team": TEAM,
        "mode": "json",
    }


def cases(plan):
    return [*plan["development"], *plan["confirmation"], *plan["validation"]]


class Presets(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.task = replace(mosaic.task, revision="pieces1-score1-opening1")

    def freeze(self, name="source", **source):
        out = self.root / name
        out.mkdir()
        _, options = presets.prepare(self.task, TEAM, "json", export=True, **source)
        plan = plan_for(self.task, options)
        records.write(out / "plan.json", plan)
        files = presets.export(self.task, plan, STRATEGIES, out)
        files["plan.json"] = records.serialize(plan)
        hashes = {k: records.digest(v) for k, v in files.items()}
        records.write(out / "selection.json", hashes)
        return plan, {"preset": out / "preset.json", "digest": hashes["preset.json"]}

    def test_only_choices_transfer_to_fixed_budget_and_no_test_for_source(self):
        plan, source = self.freeze()
        fixed = TEAM | {"memory": {"mode": "fixed", "schema": 1}}
        strategies, options = presets.prepare(self.task, fixed, "json", **source)
        self.assertEqual(strategies, STRATEGIES)
        self.assertEqual(options["preset_sha256"], source["digest"])
        self.assertEqual(len(options["lineage"]), len(cases(plan)))
        self.assertEqual(
            set(json.loads(source["preset"].read_bytes())),
            {
                "schema",
                "task_revision",
                "contract",
                "mode",
                "team_sha256",
                "strategies",
                "plan_sha256",
                "groups_sha256",
            },
        )
        with (
            patch("trinkle.splits.random.SystemRandom", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "source"),
        ):
            draw_test(plan, self.task.case_group)
        self.assertEqual(presets.prepare(mosaic.task, None, "py"), (None, {}))

    def test_mosaic_blocks_an_equivalent_opening_in_an_unseen_test_seed(self):
        first, source = self.freeze()
        _, options = presets.prepare(self.task, TEAM, "json", **source)
        fresh = plan_for(self.task, options)
        openings = {mosaic.opening(s) for s in cases(first)}
        self.assertTrue(openings.isdisjoint(map(mosaic.opening, cases(fresh))))
        # A new audit seed repeats the first unused source confirmation opening.
        repeat = 2010149580
        self.assertIn(mosaic.opening(repeat), openings)
        with patch("trinkle.splits.random.SystemRandom") as rng:
            rng.return_value.sample.return_value = [repeat, *AUDIT[:63]]
            test = draw_test(fresh, mosaic.opening)
        self.assertEqual(len(test), 3)
        self.assertNotIn(repeat, test)
        check_test(fresh, mosaic.opening, test)
        with self.assertRaisesRegex(ValueError, "fresh"):
            check_test(fresh, mosaic.opening, [repeat, *test[1:]])

    def test_full_lineage_survives_json_and_resume_without_source_files(self):
        def group(seed):
            return ("private", (seed % 18, None))

        self.task = replace(self.task, case_group=group)
        first, parent = self.freeze()
        second, child = self.freeze("second", **parent)
        _, options = presets.prepare(self.task, TEAM, "json", **child)
        last = json.loads(records.serialize(plan_for(self.task, options)))
        for source in (parent, child):
            source["preset"].unlink()
        self.assertNotIn("private", json.dumps(options))
        self.assertEqual(len(last["lineage"]), 10)
        with patch("trinkle.splits.random.SystemRandom", return_value=random.Random(3)):
            test = draw_test(last, group)
        all_cases = cases(first) + cases(second) + cases(last) + test
        self.assertEqual(len(set(map(group, all_cases))), 18)
        check_test(last, group, test)
        with self.assertRaisesRegex(ValueError, "fresh"):
            check_test(last, group, [test[0], test[0], test[1]])
        for lineage in (None, [], ["bad"], ["c" * 64] * 2):
            with self.subTest(lineage=lineage), self.assertRaises(ValueError):
                check_test(last | {"lineage": lineage}, group, test)

    def test_draw_and_resume_exclude_other_runs_selection_groups(self):
        repeat = 2010149580
        elsewhere = 765941
        self.assertEqual(mosaic.opening(repeat), mosaic.opening(elsewhere))
        plan = plan_for(self.task, {"test_exclude": [elsewhere]})
        plan["confirmation"] = [500010, 500020]
        with patch("trinkle.splits.random.SystemRandom") as rng:
            rng.return_value.sample.return_value = [repeat, *AUDIT[:63]]
            test = draw_test(plan, mosaic.opening)
        self.assertNotIn(repeat, test)
        with self.assertRaisesRegex(ValueError, "fresh"):
            check_test(plan, mosaic.opening, [repeat, *test[1:]])

    def test_refuse_unsafe_groups_and_respect_numeric_equality(self):
        for invalid in ([], object(), float("nan"), (float("inf"),), frozenset()):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                SplitPlan.draw(**SIZES, group=lambda _, key=invalid: key, exclude=[])
        self.task = replace(self.task, case_group=lambda s: (s, True, 0))
        _, source = self.freeze()
        same = replace(self.task, case_group=lambda s: (float(s), 1.0, -0.0))
        presets.prepare(same, TEAM, "json", **source)
        for changed in (lambda s: (s,), lambda _: 0, lambda _: object()):
            with self.subTest(group=changed), self.assertRaises(ValueError):
                job = replace(self.task, case_group=changed)
                presets.prepare(job, TEAM, "json", **source)

    def test_insufficient_groups_fail_closed_for_both_draws(self):
        for n in (9, 12):
            self.task = replace(self.task, case_group=lambda s, size=n: s % size)
            _, source = self.freeze(str(n))
            _, options = presets.prepare(self.task, TEAM, "json", **source)
            if n == 9:
                with self.assertRaisesRegex(ValueError, "distinct"):
                    plan_for(self.task, options)
            else:
                plan = plan_for(self.task, options)
                with self.assertRaisesRegex(ValueError, "distinct"):
                    draw_test(plan, self.task.case_group)

    def test_require_exact_identity_and_reviewed_digest(self):
        _, source = self.freeze()
        for task in (
            mosaic.task,
            replace(self.task, revision="new-scorer"),
            replace(self.task, goal="new-goal"),
            replace(self.task, case_group=None),
        ):
            with self.subTest(task=task), self.assertRaises(ValueError):
                presets.prepare(task, TEAM, "json", **source)
        a, b = TEAM["members"]
        for team in (
            TEAM | {"members": [b, a]},
            TEAM | {"members": [a | {"fingerprint": "c" * 64}, b]},
            TEAM | {"members": [a | {"fingerprint": ""}, b]},
            TEAM | {"memory": {"schema": 2}},
            TEAM | {"challenge": False},
            None,
        ):
            with self.subTest(team=team), self.assertRaises(ValueError):
                presets.prepare(self.task, team, "json", **source)
        with self.assertRaises(ValueError):
            presets.prepare(self.task, TEAM, "py", **source)
        for update in (
            {"digest": None},
            {"digest": "0" * 64},
            {"digest": source["digest"][:8]},
            {"preset": None},
            {"preset": source["preset"].parent / "plan.json"},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                presets.prepare(self.task, TEAM, "json", **(source | update))

    def test_require_complete_provenance_and_reject_test_reservations(self):
        _, source = self.freeze()
        out = source["preset"].parent
        files = ("plan.json", "preset.json", "preset-groups.json", "selection.json")
        for name in files:
            path = out / name
            data = path.read_bytes()
            path.unlink()
            with self.subTest(missing=name), self.assertRaises(ValueError):
                presets.prepare(self.task, TEAM, "json", **source)
            path.write_bytes(b"{}")
            with self.subTest(changed=name), self.assertRaises(ValueError):
                presets.prepare(self.task, TEAM, "json", **source)
            path.write_bytes(data)
        (out / "test.sqlite").touch()
        with self.assertRaisesRegex(ValueError, "tested"):
            presets.prepare(self.task, TEAM, "json", **source)

    def test_preset_digest_pins_the_plan_even_if_selection_is_rewritten(self):
        source_plan, source = self.freeze()
        out = source["preset"].parent
        source_plan["development"] = [100001, 100002]
        records.write(out / "plan.json", source_plan)
        selection = json.loads((out / "selection.json").read_bytes())
        selection["plan.json"] = records.digest(records.serialize(source_plan))
        records.write(out / "selection.json", selection)
        job = replace(self.task, case_group=self.fail)
        with self.assertRaisesRegex(ValueError, "provenance"):
            presets.prepare(job, TEAM, "json", **source)

    def test_no_extra_fields_or_free_text_in_strategies(self):
        plan, _ = self.freeze()
        for strategies in (
            {"a": STRATEGIES["a"]},
            STRATEGIES | {"a": STRATEGIES["a"] | {"note": "private"}},
            STRATEGIES | {"b": STRATEGIES["b"] | {"advice": "anything else"}},
        ):
            with self.subTest(strategies=strategies), self.assertRaises(ValueError):
                presets.export(self.task, plan, strategies, self.root)
