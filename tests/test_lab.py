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

from lab import GROUPS, ROOT, TASKS, Scene, assemble, components, resample
from penspin import Spin, evaluate_spin, joints
from studio.render import export
from titles import caption, title
from tracking import SettledLetter, evaluate_reactive


class LocalTrials(unittest.TestCase):
    def test_controller_dependencies(self):
        # A review tripwire, not a proof of algorithmic behavior. Keep the
        # precise list of non-stdlib imports in the four controllers short.
        allowed = {"numpy", "mujoco", "scipy.linalg", "gymnasium", "ale_py", "policy"}
        standard = {"time", "math", "xml.etree", "collections"}
        for path in ("sim/policy.py", "penspin.py", "tracking.py", "control.py"):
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
        self.assertEqual(title("atari"), ("07", "Atari Ball Return"))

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

    def test_pen_needs_moving_fingers(self):
        with Spin("penspin", 40100) as e:
            self.assertEqual(e.m.body("pen").jntnum[0], 1)
            joint = e.m.body("pen").jntadr[0]
            self.assertEqual(e.m.jnt_type[joint], mj.mjtJoint.mjJNT_FREE)
            with patch("penspin.joints", return_value=joints(0.0)):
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
            self.assertGreater(trial["end"]["free_spin_deg"], 180)
            self.assertGreater(trial["end"]["four_finger_hold_fraction"], 0.90)

    def test_spin_without_catch_is_rejected(self):
        with (
            Spin("penspin", 40100) as e,
            patch("penspin.joints", side_effect=lambda t: joints(min(t, 0.60))),
        ):
            trial, _ = evaluate_spin(e, 40100)
        self.assertGreater(trial["end"]["pen_deg"], 360)
        self.assertEqual(trial["end"]["four_finger_hold_fraction"], 0)
        self.assertFalse(trial["pass_trial"])

    def test_english_captions_without_results(self):
        for task in TASKS:
            number, name = title(task)
            self.assertTrue(name.isascii())
            self.assertEqual(caption(task, 4), [number, name, "Playback  4×"])
        self.assertEqual(
            caption("penspin", 0.25), ["06", "Five-Finger Pen Spin", "Playback  0.25×"]
        )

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
