"""Run a fresh closed-loop or scripted control trial on Apple Silicon."""

import argparse
import json
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sim"))
from evaluate import Scene, evaluate

from control import GYM, Control, evaluate_control
from penspin import Spin, evaluate_spin
from titles import TASK_NAMES, caption, title

TASKS = tuple(TASK_NAMES)
ROBOTS = ("jepa", "tracking", "cube", "marker", "airpods", "penspin")
GROUPS = {"all": (*ROBOTS, "atari"), "robots": ROBOTS, "control": tuple(GYM)}


def components(task):
    if task == "airpods":
        from docking import DockingScene, evaluate_docking

        return DockingScene, evaluate_docking
    if task == "penspin":
        return Spin, evaluate_spin
    if task in GYM:
        return Control, evaluate_control
    return Scene, evaluate


def frame_camera(cam, task):
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.elevation, cam.azimuth, cam.distance = {
        "cube": ((0, 0.241, 0.124), -25, 115, 0.56),
        "airpods": ((0.087, 0.225, 0.048), -48, -110, 0.54),
        "penspin": ((0, 0, 0.137), -27, 105, 0.35),
        "pendulum": ((0, 0, 0.26), -12, 90, 1.9),
        "reacher": ((0, 0, 0), -84, 90, 0.63),
        "atari": ((0, 0, 0), -88, 90, 0.35),
    }.get(task, ((0, 0.273, 0.063), -68, 90, 0.77))


def resample(m, record, speed, fps, hold=0.45):
    # MuJoCo differences use the quaternion tangent space, including rotations past 180°.
    ts = np.array([p[0] for p in record])
    poses = [p[1] for p in record]
    out = []
    for t in np.arange(0, ts[-1], speed / fps):
        j = min(np.searchsorted(ts, t, side="right"), len(record) - 1)
        p = poses[j - 1].copy()
        if ts[j] > ts[j - 1]:
            v = np.zeros(m.nv)
            mj.mj_differentiatePos(m, v, ts[j] - ts[j - 1], p, poses[j])
            mj.mj_integratePos(m, p, v, t - ts[j - 1])
        out.append(p)
    return out + [poses[-1]] * max(1, int(fps * hold))


def finish_impact(poses, result, speed, hold_frames):
    """Continue the cosmetic shards while the game stays on its last real frame."""
    from types import SimpleNamespace

    from control import TILES, display_court

    end = result["end"]
    if not end["impacts"]:
        return
    hit = end["impacts"][-1]
    if end["steps"] - hit["frame"] >= 20:
        return
    final = poses[-1]
    tiles = final[TILES].reshape(6, 18) == 0
    visual = SimpleNamespace(qpos=final.copy())
    particles = slice(TILES.stop, -2)
    for i in range(hold_frames):
        display_court(visual, 79.5, None, tiles, end["steps"] + i * speed, hit)
        pose = final.copy()
        pose[particles] = visual.qpos[particles]
        poses[-hold_frames + i] = pose


def trial(task, args, folder, log):
    number, name = title(task)
    trials = (
        args.spin_trials
        if task == "penspin" and args.spin_trials is not None
        else args.trials
    )
    factory, scorer = components(task)
    if task == "tracking" and args.reactive:
        from tracking import evaluate_reactive

        scorer = evaluate_reactive
    with ExitStack() as stack:
        scene = stack.enter_context(factory(task, args.seed))
        window = None
        if args.show:
            from mujoco import viewer

            window = stack.enter_context(
                viewer.launch_passive(
                    scene.m, scene.d, show_left_ui=False, show_right_ui=False
                )
            )
            with window.lock():
                frame_camera(window.cam, task)
            window.set_texts(
                (
                    mj.mjtFont.mjFONT_SHADOW,
                    mj.mjtGridPos.mjGRID_TOPLEFT,
                    f"{number}   {name}\nNo neural networks / No gradient descent",
                    None,
                )
            )
            window.sync()
        record = [(0.0, scene.d.qpos.copy())]
        start = time.monotonic()

        def display(data, step):
            if window:
                if not window.is_running():
                    raise SystemExit("Viewer closed")
                window.sync()
                time.sleep(
                    max(0, start + data.time / (args.speed or 1) - time.monotonic())
                )
            if args.video or args.studio:
                record.append((data.time, data.qpos.copy()))

        result, _ = scorer(scene, args.seed, save=display)
        result.update(number=number, name=name)
        print(
            number,
            name,
            "PASS" if result["pass_trial"] else "FAIL",
            {k: v for k, v in result["end"].items() if k != "impacts"},
            flush=True,
        )
        print(json.dumps(result, ensure_ascii=False), file=log, flush=True)
        passed = int(result["pass_trial"])
        for seed in range(args.seed + 1, args.seed + trials):
            with factory(task, seed) as other:
                row, _ = scorer(other, seed)
            row.update(number=number, name=name)
            print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            passed += int(row["pass_trial"])
        result.update(passed=passed, trials=trials)
        if trials > 1:
            print(f"{number} {name}  trials passed {passed}/{trials}", flush=True)
        if window:
            time.sleep(0.65)
        if args.video or args.studio:
            from studio.render import export

            default_speed = {"penspin": 0.25, "reacher": 0.5}.get(task, 4)
            speed = args.speed or (
                1 if args.studio and task != "penspin" else default_speed
            )
            result.update(playback_speed=speed)
            hold = 1.5 if task == "atari" else 0.45
            poses = resample(scene.m, record, speed, 60, hold=hold)
            if task == "atari":
                finish_impact(poses, result, speed, int(hold * 60))
            dest = folder / (task + ".mp4") if args.video else None
            export(
                scene.m,
                task,
                poses,
                dest,
                detail=args.thumb_view and task == "penspin",
                caption=caption(
                    task, speed, reactive=args.reactive or args.task == "atari"
                ),
                width=1920 if args.studio or args.hd else 3840,
            )
        return result


def assemble(folder, tasks):
    """Keep the original video samples and mark each task on the 60 Hz timeline."""
    if len(tasks) == 1:
        (folder / "simulation.mp4").hardlink_to(folder / (tasks[0] + ".mp4"))
        return
    cursor = 0
    chapters = [";FFMETADATA1"]
    for task in tasks:
        number, name = title(task)
        count = int(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "csv=p=0",
                    folder / (task + ".mp4"),
                ]
            )
        )
        chapters.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/60",
                f"START={cursor}",
                f"END={cursor + count}",
                f"title={number} {name}",
            ]
        )
        cursor += count
    (folder / "chapters.txt").write_text("\n".join(chapters) + "\n", encoding="utf-8")
    (folder / "playlist.txt").write_text(
        "".join(f"file '{task}.mp4'\n" for task in tasks)
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "concat",
            "-i",
            "playlist.txt",
            "-f",
            "ffmetadata",
            "-i",
            "chapters.txt",
            "-map",
            "0:v:0",
            "-map_chapters",
            "1",
            "-c",
            "copy",
            "-tag:v",
            "hvc1",
            "-movflags",
            "+faststart",
            "simulation.mp4",
        ],
        cwd=folder,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run local physics and control experiments without neural networks."
    )
    parser.add_argument("task", choices=[*TASKS, *GROUPS], default="jepa", nargs="?")
    parser.add_argument("--seed", type=int, default=40100)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show", action="store_true", help="Open the live MuJoCo viewer")
    mode.add_argument(
        "--studio", action="store_true", help="Open the interactive Metal replay"
    )
    mode.add_argument("--video", action="store_true", help="Export 4K HEVC at 60 fps")
    parser.add_argument("--hd", action="store_true", help="Export at 1080p and 60 fps")
    parser.add_argument(
        "--thumb-view",
        action="store_true",
        help="Use a fixed close-up of the thumb in the pen spin replay",
    )
    parser.add_argument(
        "--speed", type=float, choices=[0.25, 0.5, 1, 2, 4], help="Set playback speed"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Run consecutive seeds and display the first trial",
    )
    parser.add_argument(
        "--reactive",
        action="store_true",
        help="Trigger regrasping on detected RGB motion and settling",
    )
    parser.add_argument(
        "--spin-trials", type=int, help="Override the trial count for pen spinning"
    )
    args = parser.parse_args()
    tasks = GROUPS.get(args.task, [args.task])
    if args.thumb_view and ("penspin" not in tasks or not (args.video or args.studio)):
        parser.error("--thumb-view requires a pen spin replay with --video or --studio")
    if args.spin_trials is not None and (
        args.spin_trials < 1 or "penspin" not in tasks
    ):
        parser.error(
            "--spin-trials must be positive and requires penspin in the task list"
        )
    if args.trials < 1 or args.seed < 0:
        parser.error("Choose a nonnegative seed and a positive trial count")
    if args.show and max(args.trials, args.spin_trials or 0) > 1:
        parser.error("For multiple trials use --studio, --video or headless mode")
    if args.reactive and args.task not in ("all", "robots", "tracking"):
        parser.error("--reactive requires tracking, robots or all")
    folder = ROOT / "output" / f"{args.task}-{args.seed}-{time.time_ns()}"
    folder.mkdir(parents=True)
    results = []
    print(folder, flush=True)
    with (
        (folder / "results.jsonl").open("w") as log,
        (folder / "trials.jsonl").open("w") as raw,
    ):
        for task in tasks:
            result = trial(task, args, folder, raw)
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), file=log, flush=True)
    if args.video:
        assemble(folder, tasks)
    return 0 if all(row["passed"] == row["trials"] for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
