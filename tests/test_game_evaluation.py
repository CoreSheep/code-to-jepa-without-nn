"""Small independent smoke samples. Never consume a published game test."""

import hashlib
import json
import subprocess
import sys
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests import source_env
from trinkle.games import GAMES, mosaic
from trinkle.games.experiment import PILOT, run
from trinkle.splits import AUDIT, DEVELOPMENT, VALIDATION, draw_test

SMALL = {"seed": 19, "train_size": 3, "validation_size": 2, "test_size": 2}


def read(path):
    return json.loads(path.read_bytes())


class GameEvaluation(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory())) / "games"

    def test_candidate_cannot_overwrite_the_comparison_baseline(self):
        with (
            patch.dict(mosaic.CANDIDATES, baseline={"rank": "peak"}),
            self.assertRaisesRegex(ValueError, "baseline"),
        ):
            run(self.out, **SMALL)
        self.assertFalse(any(self.out.glob("*/test.json")))

    def test_freeze_before_draw_and_paired_reports(self):
        def draw(*args):
            for name in GAMES:
                self.assertTrue((self.out / name / "freeze.json").is_file())
                self.assertFalse((self.out / name / "test.json").exists())
            return draw_test(*args)

        with patch("trinkle.games.experiment.draw_test", side_effect=draw) as draws:
            result = run(self.out, **SMALL)
        self.assertEqual(draws.call_count, len(GAMES))
        self.assertEqual(result, read(self.out / "summary.json"))
        for game in GAMES:
            root = self.out / game
            plan = read(root / "plan.json")
            train, val = plan["development"], plan["validation"]
            test = read(root / "test-seeds.json")
            self.assertEqual([len(train), len(val), len(test)], [3, 2, 2])
            self.assertTrue(all(s in DEVELOPMENT and s not in PILOT for s in train))
            self.assertTrue(all(s in VALIDATION for s in val))
            self.assertTrue(all(s in AUDIT for s in test))
            group = import_module("trinkle.games." + game).task.case_group or int
            seen = set(map(group, PILOT))
            for seed in train + val + test:
                self.assertNotIn(group(seed), seen)
                seen.add(group(seed))
            for stage, seeds in (("train", train), ("validation", val), ("test", test)):
                reports = read(root / f"{stage}.json")
                for report in reports.values():
                    self.assertEqual(report["seeds"], seeds)
                    self.assertEqual(len(report["trials"]), len(seeds))
            self.assertEqual(set(reports), {"baseline", "selected"})
            final = result[game]["test"]
            self.assertEqual(
                final["gained"] - final["lost"],
                final["selected"]["passes"] - final["baseline"]["passes"],
            )
        for path, digest in read(self.out / "checksums.json").items():
            data = (self.out / path).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            self.assertNotIn(str(self.out).encode(), data)

    def test_serial_and_parallel_selection_agree_before_independent_tests(self):
        run(self.out, **SMALL)
        other = self.out.parent / "cli"
        subprocess.run(
            [
                sys.executable,
                "-S",
                "-m",
                "trinkle.games",
                "--out",
                other,
                "--seed",
                "19",
                "--workers",
                "2",
                "--train-size",
                "3",
                "--validation-size",
                "2",
                "--test-size",
                "2",
            ],
            env=source_env(),
            check=True,
            capture_output=True,
        )
        for name in GAMES:
            self.assertEqual(
                read(self.out / name / "freeze.json"),
                read(other / name / "freeze.json"),
            )
            checks = read(other / name / "freeze.json")["files"]
            for filename in checks:
                self.assertEqual(
                    (self.out / name / filename).read_bytes(),
                    (other / name / filename).read_bytes(),
                )

    def test_shortlist_uses_only_training_and_winner_uses_validation(self):
        scores = run(self.out, **SMALL)
        for name, result in scores.items():
            train = result["train"]

            def rank(stage, key, result=result):
                row = result[stage][key]
                return row["passes"], row["mean"]

            contenders = [k for k in train if k != "baseline"]
            leaders = sorted(contenders, key=lambda k: rank("train", k), reverse=True)[
                :3
            ]
            expected = ["baseline", *leaders]
            self.assertEqual(set(result["validation"]), set(expected))
            self.assertEqual(
                result["winner"], max(expected, key=lambda k: rank("validation", k))
            )
            root = self.out / name
            self.assertEqual(
                read(root / "best.json"),
                read(root / "candidates.json")[result["winner"]],
            )

    def test_edited_policy_aborts_before_testing(self):
        def tamper(*args):
            (self.out / GAMES[0] / "best.json").write_text("{}")
            return draw_test(*args)

        with (
            patch("trinkle.games.experiment.draw_test", side_effect=tamper),
            self.assertRaisesRegex(ValueError, "best.json changed"),
        ):
            run(self.out, **SMALL)
        self.assertFalse(any(self.out.glob("*/test.json")))

    def test_bad_sizes_and_accidental_overwrite(self):
        with self.assertRaises(ValueError):
            run(self.out, test_size=0)
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            run(self.out, **SMALL)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_upgrades_compare_the_previous_winner_on_unseen_groups(self):
        from validation.game_replay import verify

        run(self.out, **SMALL)
        previous = self.out
        seen = {name: set() for name in GAMES}
        for step in (1, 2):
            new = self.out.parent / f"followup-{step}"
            # Only the previous policy and split IDs may influence a follow-up.
            for name in GAMES:
                (previous / name / "test.json").unlink()
            run(new, previous=previous, **SMALL)
            verify(new)
            for name in GAMES:
                old = previous / name
                path = new / name
                self.assertEqual(read(path / "baseline.json"), read(old / "best.json"))
                group = import_module(f"trinkle.games.{name}").task.case_group or int

                def cases(folder, group=group):
                    plan = read(folder / "plan.json")
                    return set(
                        map(
                            group,
                            plan["development"]
                            + plan["validation"]
                            + read(folder / "test-seeds.json"),
                        )
                    )

                seen[name].update(cases(old))
                self.assertTrue(cases(path).isdisjoint(seen[name]))
            previous = new

    def test_reject_modified_previous_policy(self):
        run(self.out, **SMALL)
        (self.out / GAMES[0] / "best.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "previous best.json"):
            run(self.out.parent / "upgrade", previous=self.out, **SMALL)
