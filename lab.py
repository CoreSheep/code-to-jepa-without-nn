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

TASKS = ("jepa", "tracking", "cube", "marker", "airpods", "penspin", *GYM)
GROUPS = {"all": TASKS, "robots": TASKS[:6], "control": tuple(GYM)}


def components(task):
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
        "penspin": ((0, 0, 0.196), -9, -90, 0.35),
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


def trial(task, args, folder):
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
            window.sync()
        record = [(0.0, scene.d.qpos.copy())]
        start = time.monotonic()

        def display(data, step):
            if window:
                if not window.is_running():
                    raise SystemExit("窗口已关闭")
                window.sync()
                time.sleep(
                    max(0, start + data.time / (args.speed or 1) - time.monotonic())
                )
            if args.video or args.studio:
                record.append((data.time, data.qpos.copy()))

        result, _ = scorer(scene, args.seed, save=display)
        print(
            task, "PASS" if result["pass_trial"] else "FAIL", result["end"], flush=True
        )
        if window:
            time.sleep(0.65)
        if args.video or args.studio:
            from studio.render import export

            speed = args.speed or (
                1 if args.studio or task in ("reacher", "penspin") else 4
            )
            result.update(playback_speed=speed)
            poses = resample(scene.m, record, speed, 60)
            dest = folder / (task + ".mp4") if args.video else None
            export(
                scene.m,
                task,
                poses,
                dest,
                width=1920 if args.studio or args.hd else 3840,
            )
        return result


def main():
    parser = argparse.ArgumentParser(
        description="在本机运行无神经网络的物理仿真与控制实验"
    )
    parser.add_argument("task", choices=[*TASKS, *GROUPS], default="jepa", nargs="?")
    parser.add_argument("--seed", type=int, default=40100)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show", action="store_true", help="普通 MuJoCo 实时物理窗口")
    mode.add_argument("--studio", action="store_true", help="Metal 高清交互回放")
    mode.add_argument("--video", action="store_true", help="导出 4K 60 fps HEVC")
    parser.add_argument("--hd", action="store_true", help="导出 1080p 60 fps")
    parser.add_argument("--speed", type=int, choices=[1, 2, 4], help="指定播放倍速")
    parser.add_argument(
        "--reactive",
        action="store_true",
        help="用 RGB 位移和静止检测触发 tracking 抓取",
    )
    args = parser.parse_args()
    if args.reactive and args.task not in ("all", "robots", "tracking"):
        parser.error("--reactive 仅用于 tracking、robots 或 all")
    folder = ROOT / "output" / f"{args.task}-{args.seed}-{time.time_ns()}"
    folder.mkdir(parents=True)
    tasks = GROUPS.get(args.task, [args.task])
    results = []
    print(folder, flush=True)
    with (folder / "results.jsonl").open("w") as log:
        for task in tasks:
            result = trial(task, args, folder)
            results.append(result)
            print(json.dumps(result), file=log, flush=True)
    if args.video:
        if len(tasks) > 1:
            (folder / "playlist.txt").write_text(
                "".join(f"file '{name}.mp4'\n" for name in tasks)
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-i",
                    "playlist.txt",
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
        else:
            (folder / "simulation.mp4").hardlink_to(folder / (tasks[0] + ".mp4"))
    return 0 if all(row["pass_trial"] for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
