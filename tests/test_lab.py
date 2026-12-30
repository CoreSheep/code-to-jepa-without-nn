"""Integration checks for a fully installed Mac. No fixtures or network needed."""

import ast
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np

from studio.render import export
from studio.runner import ROOT, TASKS, assemble, resample
from studio.titles import caption, clear_rate
from trinkle.tasks import GROUPS, components, title
from trinkle.tasks.pen.hand import Spin, evaluate_spin, joints
from trinkle.tasks.tabletop.tracking import SettledLetter, evaluate_reactive
from trinkle.tasks.tabletop.upstream import Scene, policy
from validation.evidence import RELOCATED


class LocalTrials(unittest.TestCase):
    def test_controller_dependencies(self):
        # A review tripwire, not a proof of algorithmic behavior. Keep the
        # list of controller dependencies short and flag changes for review.
        allowed = {
            "numpy",
            "mujoco",
            "scipy.linalg",
            "gymnasium",
            "ale_py",
            "policy",
            "brick_policy",
            "evaluate",
        }
        standard = {"time", "math", "xml.etree", "collections"}
        for path in (
            "sim/policy.py",
            "src/trinkle/tasks/gym/control.py",
            *RELOCATED.values(),
        ):
            tree = ast.parse((ROOT / path).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name, allowed | standard, path)
                elif isinstance(node, ast.ImportFrom):
                    self.assertIn(node.module, allowed | standard, path)
                    if node.module == "scipy.linalg":
                        for alias in node.names:
                            self.assertIn(alias.name, {"expm", "solve_discrete_are"})

    def test_feature_reel(self):
        main = ("jepa", "tracking", "cube", "marker", "airpods", "penspin", "atari")
        self.assertEqual(GROUPS["all"], main)
        self.assertEqual(GROUPS["robots"], main[:6])
        self.assertEqual(
            [title(key)[0] for key in main], [f"{k:02d}" for k in range(1, 8)]
        )
        self.assertEqual(title("atari"), ("07", "Atari Brick Breaker"))

    def test_registered_controllers(self):
        self.assertEqual(len(TASKS), 9)
        for task in TASKS:
            factory, score = components(task)
            with self.subTest(task=task), factory(task, 40100) as e:
                self.assertEqual(e.m.opt.solver, mj.mjtSolver.mjSOL_NEWTON)
                result, _ = score(e, 40100)
                self.assertTrue(result["pass_trial"], result)
                json.dumps(result, allow_nan=False)
                if task == "pendulum":
                    self.assertEqual(result["end"]["reward"], 1000)
                if task == "atari":
                    self.assertGreater(result["end"]["score"], 0)

    def test_ball_does_not_replace_a_brick_in_an_empty_cell(self):
        from trinkle.tasks.gym.control import read_court

        factory, _ = components("atari")
        with factory("atari", 40100) as e:
            frame = e.obs.copy()
            _, ball, full = read_court(frame)
            self.assertTrue(full.all())
            self.assertIsNone(ball)
            # Even in the red row, a ball in an empty slot is still identifiable.
            frame[57:63, 24:32] = 0
            frame[58:62, 27:29] = frame[57, 8]
            _, ball, tiles = read_court(frame)
            self.assertEqual(ball, (27.5, 59.5))
            self.assertEqual(np.argwhere(~tiles).tolist(), [[0, 2]])
            # On blue scanlines ALE draws the ball in blue as well.
            frame = e.obs.copy()
            frame[87:93, 24:32] = 0
            frame[88:92, 27:29] = frame[87, 8]
            _, ball, tiles = read_court(frame)
            self.assertEqual(ball, (27.5, 89.5))
            self.assertEqual(np.argwhere(~tiles).tolist(), [[5, 2]])

    def test_ale_impacts_leave_visible_gaps(self):
        factory, score = components("atari")
        with factory("atari", 40100) as e:
            tiles = np.array(
                [[e.m.body(f"tile_{r}_{c}").id for c in range(18)] for r in range(6)]
            )
            frames = [e.d.xpos.copy()]
            result, _ = score(e, 40100, lambda data, k: frames.append(data.xpos.copy()))
            positions = np.array(frames)
            alive = positions[:, tiles, 2] > 0
            # Verify transitions on the actual rendered bodies and proximity of the ball.
            events = result["end"]["impacts"]
            self.assertTrue(result["pass_trial"])
            self.assertEqual(len(events), 108)
            self.assertEqual(result["end"]["score"], 432)
            self.assertEqual(len({(h["row"], h["col"]) for h in events}), 108)
            self.assertGreater(min(result["end"]["planned_left_right"]), 0)
            self.assertEqual(result["end"]["bricks_remaining"], 108 - len(events))
            self.assertEqual(result["end"]["bricks_cleared"], len(events))
            self.assertFalse((~alive[:-1] & alive[1:]).any())
            self.assertEqual(
                np.argwhere(alive[:-1] & ~alive[1:]).tolist(),
                [[hit["frame"] - 1, hit["row"], hit["col"]] for hit in events],
            )
            for hit in events:
                k = hit["frame"]
                tile = tiles[hit["row"], hit["col"]]
                ball = positions[k - 1 : k + 1, e.m.body("ball").id, :2]
                distance = np.linalg.norm(ball - positions[k - 1, tile, :2], axis=1)
                self.assertGreater(positions[k, e.m.body("ball").id, 2], 0)
                self.assertLess(distance.min(), 0.016)
                if k + 2 < len(positions):
                    self.assertGreater(positions[k + 2, e.m.body("spark_0").id, 2], 0)
                else:
                    # Collision 108 stops ALE immediately. Only the visual effect continues.
                    from studio.runner import finish_impact
                    from trinkle.tasks.gym.control import TILES

                    poses = [e.d.qpos.copy() for _ in range(90)]
                    finish_impact(poses, result, 2, 90)
                    self.assertGreater(poses[1][TILES.stop + 2], 0)
                    self.assertTrue((poses[-1][TILES.stop + 2 : -2 : 3] < 0).all())
                    for pose in poses:
                        np.testing.assert_array_equal(
                            pose[: TILES.stop], e.d.qpos[: TILES.stop]
                        )
                        np.testing.assert_array_equal(pose[-2:], e.d.qpos[-2:])

    def test_seat_only_acts_inside_socket(self):
        factory, score = components("airpods")
        with factory("airpods", 40100) as e:
            self.assertIsNone(e.seat_force())
            pose = e.d.joint("bud_free").qpos
            pose[3:] = e.d.body("case").xquat
            for offset in ((0, 0, 0.016), (0.006, 0, 0), (0, 0.006, 0)):
                pose[:3] = e.d.site("socket").xpos + offset
                mj.mj_forward(e.m, e.d)
                self.assertIsNone(e.seat_force())
            result, _ = score(e, 40100)
            self.assertTrue(result["pass_trial"], result)
            self.assertTrue(result["end"]["aligned_open"])
            worst = result["end"]["max_seated_error"]
            self.assertLess(worst["rotation_deg"], 1)
            self.assertLess(max(worst["height_mm"], worst["lateral_mm"]), 0.25)
            self.assertFalse(e.d.xfrc_applied.any())
            # Reproduce the original tilted drop. The loose upstream check accepted it.
            with patch.object(e, "seat_force", return_value=None):
                tilted, _ = score(e, 40100)
            self.assertTrue(tilted["seated"])
            self.assertFalse(tilted["pass_trial"])

    def test_mirrored_pockets_clear_both_heads_and_stems(self):
        import trimesh as tm

        from studio.geometry import BUD_HEAD, ball, pod_shell

        head = tm.convex.convex_hull(
            np.vstack([ball(radii).vertices + p for p, radii, *_ in BUD_HEAD])
        )
        base = pod_shell(False).apply_translation([0, 0, 0.0097])
        lid = (
            pod_shell(True)
            .apply_scale([1, -1, -1])
            .apply_translation([0, -0.014, 0.0146])
        )
        for side in (-1, 1):
            bud = (
                head.copy()
                .apply_scale([side, 1, 1])
                .apply_translation([side * 0.014, 0, 0.0355])
            )
            stem = tm.creation.cylinder(0.00325, 0.0205).apply_translation(
                [side * 0.011, 0, 0.0245]
            )
            self.assertTrue(
                tm.boolean.intersection([stem, base], engine="manifold").is_empty
            )
            self.assertTrue(
                tm.boolean.intersection([bud, base], engine="manifold").is_empty
            )
            for angle in np.linspace(-1.82, 0.01, 18):
                turn = tm.transformations.rotation_matrix(angle, [1, 0, 0])
                top = (
                    lid.copy()
                    .apply_transform(turn)
                    .apply_translation([0, 0.014, 0.0335])
                )
                self.assertTrue(
                    tm.boolean.intersection([bud, top], engine="manifold").is_empty
                )

    def test_pen_needs_moving_fingers(self):
        with Spin("penspin", 40100) as e:
            self.assertEqual(e.m.body("pen").jntnum[0], 1)
            joint = e.m.body("pen").jntadr[0]
            self.assertEqual(e.m.jnt_type[joint], mj.mjtJoint.mjJNT_FREE)
            with patch("trinkle.tasks.pen.hand.joints", return_value=joints(0.0)):
                result, _ = evaluate_spin(e, 40100)
            self.assertFalse(result["pass_trial"])
            self.assertLess(abs(result["end"]["pen_deg"]), 1.0)

    def test_all_five_fingers_contact_and_move(self):
        with Spin("penspin", 2026) as e:
            self.assertEqual(e.m.nu, 21)
            self.assertEqual(e.m.neq, 0)
            self.assertTrue((e.m.actuator_trnid[:, 0] < e.m.joint("pen_free").id).all())
            poses = []

            def trace(d, step):
                self.assertFalse(d.xfrc_applied.any())
                self.assertFalse(d.qfrc_applied.any())
                poses.append(d.qpos[:-7].copy())

            trial, _ = evaluate_spin(e, 2026, trace)
            self.assertTrue(trial["pass_trial"], trial)
            for i, finger in enumerate(("index", "middle", "ring", "little", "thumb")):
                self.assertGreater(trial["end"]["contact_samples"][finger], 0)
                excursion = np.ptp(np.array(poses)[:, 4 * i : 4 * i + 4], axis=0)
                self.assertGreater(excursion.max(), 0.2)
            self.assertGreater(trial["end"]["thumb_lift_mm"], 3.5)
            self.assertGreater(trial["end"]["thumb_mcp_deg"], 9)
            self.assertGreater(trial["end"]["free_spin_deg"], 180)
            self.assertGreater(trial["end"]["four_finger_hold_fraction"], 0.90)

    def test_spin_without_catch_is_rejected(self):
        with (
            Spin("penspin", 40100) as e,
            patch(
                "trinkle.tasks.pen.hand.joints",
                side_effect=lambda t: joints(min(t, 0.60)),
            ),
        ):
            trial, _ = evaluate_spin(e, 40100)
        self.assertGreater(trial["end"]["pen_deg"], 360)
        self.assertEqual(trial["end"]["four_finger_hold_fraction"], 0)
        self.assertFalse(trial["pass_trial"])

    def test_aim_depends_on_remaining_bricks(self):
        from trinkle.tasks.gym.brick_policy import plan

        tiles = np.zeros((6, 18), bool)
        tiles[5, 3] = True
        self.assertLess(plan(79.5, 0.5, tiles, 1, 0), 0)
        self.assertGreater(plan(79.5, 0.5, tiles[:, ::-1], 1, 0), 0)

    def test_partial_wall_fails(self):
        with patch("trinkle.tasks.gym.control.MAX_FRAMES", 1800):
            factory, score = components("atari")
            with factory("atari", 40100) as scene:
                result, _ = score(scene, 40100)
                self.assertGreater(result["end"]["bricks_cleared"], 0)
                self.assertFalse(result["pass_trial"])

    def test_english_captions_and_code_sizes(self):
        from validation.evidence import source_manifest
        from validation.policy_sizes import sizes

        code = sizes()
        self.assertEqual(
            code, json.loads((ROOT / "validation/policy-sizes.json").read_text())
        )
        self.assertEqual(code["unique"], source_manifest()["bytes"])
        self.assertLess(code["unique"], sum(code["by_task"].values()))
        for task in TASKS:
            number, name = title(task)
            self.assertTrue(name.isascii())
            fields = caption(task, 4)
            self.assertEqual(fields[:3], [number, name, "Playback  4×"])
            if task in GROUPS["all"]:
                self.assertEqual(
                    fields[3], f"Policy code   {code['by_task'][task] / 1024:.2f} KiB"
                )
                self.assertEqual(len(fields), 6 if task == "atari" else 4)
        self.assertEqual(caption("atari", 4)[5], f"{code['unique'] / 1024:.2f} KiB")

    def test_aim_comparison_uses_the_same_episodes(self):
        from validation.compare_aim import compare
        from validation.evidence import REPORT

        report = json.loads(REPORT.read_text())
        active = [r for r in report["runs"] if r["group"] == "atari"]
        record = json.loads((REPORT.parent / "aim-comparison.json").read_text())
        center = record["center_runs"]
        self.assertEqual(record, compare(active, center))
        with self.assertRaises(ValueError):
            compare(active, center[::-1])

    def test_frozen_trials_and_stale_labels(self):
        from validation.evidence import (
            REPORT,
            archived,
            fingerprints,
            matches_report,
            published,
            source_manifest,
        )
        from validation.validate import schedule, summarize

        report = json.loads(REPORT.read_text())
        runs = report["runs"]
        self.assertTrue(matches_report(report))
        self.assertEqual(source_manifest(), report["source"])
        current = fingerprints()
        self.assertEqual(current, published())
        for legacy, path in RELOCATED.items():
            self.assertEqual(current[path], archived()[legacy])
        self.assertEqual(report["summary"], summarize(runs))
        self.assertEqual([(r["group"], r["seed"]) for r in runs], list(schedule()))
        self.assertEqual(len(runs), len({r["seed"] for r in runs}))
        self.assertTrue(all(r["seed"] >= 1_000_000 for r in runs))
        self.assertEqual(clear_rate(), "99%  (99/100)")
        with patch("studio.titles.matches_report", return_value=False):
            self.assertFalse(clear_rate())
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "incomplete.json"
            del runs[0]
            dest.write_text(json.dumps(report))
            self.assertFalse(clear_rate(dest))

    def test_counted_branches_reproduce_the_same_commands(self):
        import runpy

        from validation.evidence import digest
        from validation.policy_sizes import PIN, SPANS

        raw = (ROOT / "sim/policy.py").read_bytes()
        self.assertEqual(digest(raw), PIN)
        lines = raw.decode().splitlines(keepends=True)
        for task, spans in SPANS.items():
            source = "".join(line for a, b in spans for line in lines[a - 1 : b])
            # Only compile the checked, pinned upstream source selected by the counter.
            with TemporaryDirectory() as directory:
                script = Path(directory) / "branch.py"
                script.write_text(source)
                scope = runpy.run_path(str(script))
            with self.subTest(task=task), Scene(task, 40100) as scene:
                image = scene.rgb(["head"])["head"]
                original = []
                selected = []
                policy.run(task, lambda im=image: im, original.append)
                scope["run"](task, lambda im=image: im, selected.append)
                np.testing.assert_array_equal(original, selected)

    def test_blue_letter_must_move_then_settle(self):
        still = np.zeros((240, 320, 3), dtype=np.uint8)
        still[100:112, 120:132, 2] = 240
        moved = np.roll(still, 30, axis=1)
        detector = SettledLetter()
        for _ in range(40):
            self.assertFalse(detector.update(still))
        for _ in range(3):
            self.assertFalse(detector.update(moved))
        self.assertFalse(detector.update(np.zeros_like(still)))
        for _ in range(4):
            self.assertFalse(detector.update(moved))
        self.assertTrue(detector.update(moved))

    def test_four_visual_recoveries(self):
        with Scene("tracking", 2026) as scene:
            result, _ = evaluate_reactive(scene, 2026)
        self.assertTrue(result["pass_trial"], result)
        self.assertEqual(len(result["trigger_s"]), 4)
        self.assertTrue(set(result["trigger_s"]) <= set(result["rgb_times"]))
        self.assertEqual(len(result["cycles"]), 4)

    def test_metal_4k(self):
        with TemporaryDirectory() as folder, Spin("penspin", 40100) as e:
            before = e.d.qpos.copy()
            record = [(0, before)]
            result, _ = evaluate_spin(
                e, 40100, lambda d, k: record.append((d.time, d.qpos.copy()))
            )
            positions = resample(e.m, record, 1, 60)
            np.testing.assert_array_equal(positions[0], before)
            np.testing.assert_array_equal(positions[-1], e.d.qpos)
            self.assertTrue(
                np.allclose(np.linalg.norm(np.array(positions)[:, -4:], axis=1), 1)
            )
            clip = Path(folder) / "sample.mp4"
            self.assertTrue(result["pass_trial"])
            export(
                e.m, "penspin", positions[21:27], clip, caption=caption("penspin", 1)
            )
            info = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_streams",
                        "-of",
                        "json",
                        str(clip),
                    ]
                )
            )["streams"][0]
            self.assertEqual((info["width"], info["height"]), (3840, 2160))
            self.assertEqual(info["avg_frame_rate"], "60/1")
            self.assertEqual(info["codec_name"], "hevc")
            self.assertEqual(int(info["nb_frames"]), 6)
            # Exercise stream copy and the chapter time base using short clips.
            for task in GROUPS["all"]:
                (Path(folder) / (task + ".mp4")).hardlink_to(clip)
            assemble(Path(folder), GROUPS["all"])
            chapters = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-of",
                        "json",
                        "-show_chapters",
                        Path(folder) / "simulation.mp4",
                    ]
                )
            )["chapters"]
            self.assertEqual(
                [c["tags"]["title"] for c in chapters],
                [" ".join(title(t)) for t in GROUPS["all"]],
            )
            self.assertAlmostEqual(float(chapters[-1]["end_time"]), 0.7, places=3)
