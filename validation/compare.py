"""Run our two standalone controllers on Weng's public seeds. No model downloads."""

import csv
import sys
from statistics import mean

import gymnasium as gym
import numpy as np
from envpool.mujoco.gym import heuristic

from trinkle.tasks.gym.control import GYM, reach, stabilizer

# Trinkle23897/beating-neural-nets, env/mujoco_eval.py and results/mujoco11.csv
SEEDS = range(60_040_000, 60_040_256)
PUBLISHED_SAC = {"InvertedPendulum-v5": 1000, "Reacher-v5": -3.297}


def evaluate(task, act):
    def batch(obs, step):
        return np.stack([act(row) for row in obs])

    episodes = task.evaluate(SEEDS, policy=batch)
    if [ep.seed for ep in episodes] != list(SEEDS):
        raise ValueError(f"Unexpected seed order for {task.task}")
    scores = [ep.score for ep in episodes]
    print(
        f"{task.task}   mean return {mean(scores):.3f}   "
        f"published SAC {PUBLISHED_SAC[task.task]:.3f}",
        file=sys.stderr,
    )
    return scores


if __name__ == "__main__":
    with gym.make(GYM["pendulum"]) as env:
        balance = stabilizer(env.unwrapped.model)
    pendulum = evaluate(heuristic.InvertedPendulum(), balance)
    reacher = evaluate(heuristic.Reacher(), reach)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", GYM["pendulum"], GYM["reacher"]])
    writer.writerows(zip(SEEDS, pendulum, reacher, strict=True))
