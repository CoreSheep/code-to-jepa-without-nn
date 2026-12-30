"""Frame the actual trajectory. Leave camera calibration, dynamics and scoring unchanged."""

import json
import struct
import subprocess
import tempfile
from math import radians, tan
from pathlib import Path

import mujoco as mj
import numpy as np

from .geometry import Geometry, unit

HERE = Path(__file__).parent


def camera(task, t, detail=False):
    # world-space camera position, point of interest, vertical field of view
    if task in ("jepa", "tracking"):
        # Tilt towards the table as the grippers clear the final letter.
        u = float(np.clip((t - 0.68) / 0.29, 0, 1)) if task == "jepa" else 0
        u = u * u * (3 - 2 * u)
        return (
            (0.046 - 0.066 * t, -0.249 - 0.197 * u, 0.739 - 0.317 * u),
            (0, 0.235 - 0.025 * u, 0.025),
            35 - 5 * u,
        )
    if task == "cube":
        return (0.188 - 0.050 * t, -0.19, 0.347), (0.0, 0.246, 0.12), 36
    if task == "marker":
        return (-0.09 + 0.18 * t, 0.025, 0.80), (0, 0.292, 0.05), 31
    if task == "airpods":
        if detail or t > 0.512:
            return (
                (-0.014 + 0.184 * np.sin(0.135), 0.264 - 0.184 * np.cos(0.135), 0.162),
                (-0.014, 0.264, 0.034),
                23 if detail else 27,
            )
        if t < 0.226:
            return (0.195, 0.025, 0.189), (0.204, 0.215, 0.035), 31
        if t < 0.324:
            return (0.080, 0.587, 0.33), (0.098, 0.246, 0.068), 33
        return (-0.197, 0.358, 0.163), (-0.006, 0.264, 0.063), 31
    if task == "penspin":
        if detail:
            # Keep the thumb on the near side and its lift visible against the desk.
            return (-0.162, -0.206, 0.201), (-0.006, -0.007, 0.158), 27
        u = np.clip((t - 0.05) / 0.64, 0, 1)
        rise = np.sin(np.pi * u) ** 2
        return (
            (0.135 - 0.216 * t, -0.322 + 0.045 * rise, 0.298 + 0.098 * rise),
            (0, 0, 0.138 + 0.024 * rise),
            32 - 2 * rise,
        )
    if task == "atari":
        return (0, -0.12, 0.64), (0, 0, 0), 27
    if task == "reacher":
        return (0.02, -0.24, 0.75), (0, 0, 0), 37
    return (0.43, -2.14, 0.91), (0, 0, 0.26), 31


def view(eye, to):
    z = unit(np.subtract(eye, to))
    x = unit(np.cross([0, 0, 1.0], z))
    y = np.cross(z, x)
    v = np.eye(4)
    v[:3, :3] = np.array([x, y, z])
    v[:3, 3] = -v[:3, :3] @ eye
    return v


def mats(task, t, detail, labelled=False):
    eye, to, fov = camera(task, t, detail)
    near, far = 0.02, 7.0
    y = 1 / tan(radians(fov / 2))
    vp = np.array(
        [
            [y * 9 / 16, 0, 0, 0],
            [0, y, 0, 0],
            [0, 0, far / (near - far), far * near / (near - far)],
            [0, 0, -1.0, 0],
        ]
    ) @ view(eye, to)
    focus = {
        "airpods": (0.086, 0.24, 0.046),
        "penspin": (0, 0, 0.13),
        "pendulum": (0, 0, 0.3),
        "reacher": (0, 0, 0),
    }.get(task, (0, 0.268, 0.11))
    scale = {"airpods": 0.332, "penspin": 0.24, "pendulum": 1.23, "reacher": 0.46}.get(
        task, 0.61
    )
    ortho = np.diag([1 / scale, 1 / scale, -1 / 3.0, 1.0])
    shadow = ortho @ view(np.add(focus, [-0.57, -0.39, 1]), focus)
    params = np.zeros((4, 4))
    params[:, 0] = [*eye, near]
    params[:, 1] = [y / 2, 0, 0, far]
    params[:, 2] = [*to, 1.0]
    params[:, 3] = [
        float(labelled),
        t,
        0.0
        if task in ("atari", "reacher")
        else 0.46
        if task in ("jepa", "tracking", "marker", "cube")
        else 1.0,
        0.0,
    ]
    return np.stack((vp, shadow, params))


def export(m, task, poses, path, fps=60, width=3840, detail=False, caption=None):
    path = Path(path).resolve() if path else "WINDOW"
    exe = HERE / "lab-render"
    if not exe.exists() or exe.stat().st_mtime < max(
        (HERE / f).stat().st_mtime
        for f in ("metal.mm", "window.h", "overlay.h", "build.sh")
    ):
        subprocess.run(["zsh", str(HERE / "build.sh")], check=True)
    geo = Geometry(m, task)
    data = mj.MjData(m)
    with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
        height = width * 9 // 16
        count = len(poses)
        tmp.write(
            struct.pack(
                "8I",
                geo.n,
                sum(f.size for f in geo.f),
                m.nbody,
                count,
                width,
                height,
                fps,
                58000000 if width == 3840 else 14500000,
            )
        )
        for chunks in (geo.v, geo.f):
            for chunk in chunks:
                tmp.write(chunk.tobytes())
        matrices = np.tile(np.eye(4), (m.nbody + 3, 1, 1))
        for i, q in enumerate(poses):
            t = i / max(1, count - 1)
            data.qpos[:] = q
            mj.mj_kinematics(m, data)
            matrices[:3] = mats(task, t, detail, bool(caption))
            if task == "atari":
                from trinkle.tasks.gym.control import TILES

                matrices[2, 3, 3] = np.count_nonzero(q[TILES] < -0.0056)
            matrices[3:, :3, 3] = data.xpos
            matrices[3:, :3, :3] = data.xmat.reshape(-1, 3, 3)
            tmp.write(matrices.transpose(0, 2, 1).astype("f").tobytes())
        tmp.flush()
        subprocess.run(
            [
                str(exe),
                str(HERE / "lab.metal"),
                tmp.name,
                str(path),
                json.dumps(caption or []),
            ],
            check=True,
        )
