"""One fixed protocol for a fresh draw, kept separate from the video benchmark."""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from control import MAX_FRAMES, read_court
from evidence import REPORT, ROOT, digest, fingerprints
from lab import GROUPS, components
from tracking import evaluate_reactive

TASKS = GROUPS["all"]
PLAN = REPORT.parent / "plan.json"
OLD = json.loads(REPORT.read_text())
# The first evaluation's generator is bounded by 2,000,999,999.
UNUSED = range(2_050_000_000, 2_147_483_647)


def signature():
    current = fingerprints()
    if current != OLD["signature"] or any(
        version(k) != v for k, v in OLD["versions"].items()
    ):
        raise ValueError("Restore the frozen controllers and dependencies first")
    for name in [*(f"{task}.xml" for task in TASKS[:5]), "tracking.csv"]:
        current[f"sim/{name}"] = digest((ROOT / "sim" / name).read_bytes())
    return {
        **current,
        "lab.py": digest((ROOT / "lab.py").read_bytes()),
        "protocol": digest(Path(__file__).read_bytes()),
    }


def schedule():
    for i in range(100):
        for task in TASKS:
            yield task, "standard"
            if i < 20 or task in ("penspin", "atari"):
                yield task, "shifted"


def draw(path):
    seeds = random.SystemRandom().sample(UNUSED, len(list(schedule())))
    with path.open("x") as f:
        json.dump({"signature": signature(), "seeds": seeds}, f, indent=2)
        f.write("\n")


def jobs(path):
    plan = json.loads(path.read_text())
    seeds = plan["seeds"]
    if plan["signature"] != signature():
        raise ValueError("Files changed since the draw")
    if len(set(seeds)) != len(seeds) or not all(s in UNUSED for s in seeds):
        raise ValueError("Duplicate or out-of-range seed")
    return [(t, group, s) for (t, group), s in zip(schedule(), seeds, strict=True)]


def randomized(factory, shifted):
    from env import MOVED

    class Trial(factory):
        def reset(self, seed):
            ctrl = super().reset(seed)
            rng = np.random.default_rng(seed)
            if self.task == "penspin":
                q = self.d.joint("pen_free").qpos
                if shifted:
                    self.offset = np.sign(self.offset) * (0.001 + 3 * abs(self.offset))
                    q[0] = self.offset
                self.start = [round(float(q[0] * 1000), 6)]
            else:
                names = MOVED[self.task]
                # Sample the part of the wider square outside the nominal range.
                if shifted:
                    while True:
                        delta = rng.uniform(-0.020, 0.020, (len(names), 2))
                        if np.max(np.abs(delta)) > 0.012:
                            break
                starts = []
                for i, name in enumerate(names):
                    j = self.d.joint(name + "_free")
                    addr = self.m.joint(name + "_free").qposadr[0]
                    home = self.m.key_qpos[0, addr : addr + 2]
                    if shifted:
                        j.qpos[:2] = home + delta[i]
                    starts.extend((j.qpos[:2] - home) * 1000)
                self.start = np.round(starts, 6).tolist()
            if shifted:
                mj.mj_forward(self.m, self.d)
            return ctrl

    return Trial


def play(scene, scorer, seed, shifted):
    # Move the paddle before FIRE using only legal actions. Charge those frames
    # to the episode budget. The wall, lives and score must still be intact.
    prefix = []
    if shifted:
        move = random.Random(seed).choice([*range(-16, 0), *range(1, 9)])
        prefix = [2 if move > 0 else 3] * abs(move) + [0] * 4
    for action in prefix:
        scene.obs, reward, done, truncated, info = scene.env.step(action)
        if reward or done or truncated or info["lives"] != 5:
            raise ValueError("Unexpected transition before serve")
    x, ball, tiles = read_court(scene.obs)
    if ball is not None or not tiles.all():
        raise ValueError("Invalid opening")
    with patch("control.MAX_FRAMES", MAX_FRAMES - len(prefix)):
        row = scorer(scene, seed)[0]
    end = row["end"]
    return {
        "start": [x],
        "pre_serve_frames": len(prefix),
        "frames": end["steps"] + len(prefix),
        "bricks": end["bricks_cleared"],
        "score": end["score"],
        "passed": row["pass_trial"],
    }


def run(job):
    task, group, seed = job
    shifted = group == "shifted"
    factory, score = components(task)
    if task == "atari":
        with factory(task, seed) as scene:
            result = play(scene, score, seed, shifted)
    else:
        if task == "tracking":
            score = evaluate_reactive
        with randomized(factory, shifted)(task, seed) as scene:
            row = score(scene, seed)[0]
            result = {"start": scene.start, "passed": row["pass_trial"]}
            if not row["pass_trial"]:
                result.update(end=row["end"], error=row.get("error", ""))
    return dict(task=task, group=group, seed=seed, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--workers", type=int, default=6)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--draw", action="store_true")
    action.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.draw:
        draw(args.plan)
        return
    work = jobs(args.plan)
    with args.out.open("x") as log, ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(run, work), 1):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if i % 50 == 0:
                print(i, "of", len(work), flush=True)
    if work != jobs(args.plan):
        raise ValueError("Inputs changed during evaluation")


if __name__ == "__main__":
    main()
