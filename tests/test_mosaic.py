"""Independent checks for the falling-mosaic simulator and replay stream."""

import unittest
from collections import Counter

from trinkle import evaluate
from trinkle.games.mosaic import (
    CANDIDATES,
    DROPS,
    HEIGHT,
    MOTIFS,
    TARGET,
    WIDTH,
    play,
    task,
)
from trinkle.policy import checked, rules


def replay(seed, policy):
    frames = []
    result = play(checked(task, rules(task, policy)), seed, frames.append)
    return result, frames


class Mosaic(unittest.TestCase):
    def test_trace_recovers_every_score_collision_and_clear(self):
        seed = 100000
        policy = CANDIDATES["balanced"]
        result, frames = replay(seed, policy)
        self.assertEqual(result, evaluate(task, [seed], policy).trials[0])
        self.assertEqual(result.metrics["moves"], DROPS)
        self.assertEqual(len(frames), DROPS + 1)
        self.assertEqual(frames[0]["piece"], ())
        self.assertEqual(frames[0]["board"], ((0,) * WIDTH,) * HEIGHT)
        score = lines = 0
        for move, frame in enumerate(frames[1:], 1):
            old = frames[move - 1]["board"]
            grid = [list(row) for row in old]
            piece = frame["piece"]
            color = frame["color"]
            expected = sum(row.count("#") for row in MOTIFS[color - 1])
            self.assertEqual(len(set(piece)), expected)
            self.assertTrue(any(y == HEIGHT - 1 or old[y + 1][x] for x, y in piece))
            for x, y in piece:
                self.assertTrue(0 <= x < WIDTH and 0 <= y < HEIGHT)
                self.assertFalse(any(row[x] for row in old[: y + 1]))
                grid[y][x] = color
            full = tuple(y for y, row in enumerate(grid) if all(row))
            self.assertEqual(frame["cleared"], full)
            lines += len(full)
            for i, y in enumerate(full):
                score += 100 + 10 * len(set(grid[y])) + (25 if i else 0)
            for y in reversed(full):
                del grid[y]
            grid[:0] = [[0] * WIDTH] * len(full)
            self.assertEqual(frame["board"], tuple(map(tuple, grid)))
            self.assertEqual(
                (frame["score"], frame["lines"], frame["move"]), (score, lines, move)
            )
        self.assertEqual(result.score, score)
        self.assertGreaterEqual(lines, TARGET)
        self.assertTrue(result.passed)
        self.assertTrue(any(len(f["cleared"]) > 1 for f in frames))

    def test_seeded_motifs_are_varied_and_deterministic(self):
        policy = CANDIDATES["seal"]
        run = replay(100003, policy)
        self.assertEqual(run, replay(100003, policy))
        self.assertNotEqual(run, replay(100004, policy))
        colors = [f["color"] for f in run[1][1:]]
        self.assertEqual(Counter(colors), {i: 10 for i in range(1, 7)})
        self.assertEqual({len(f["piece"]) for f in run[1][1:]}, {2, 3, 5})

    def test_group_matches_two_bags_in_the_actual_replay(self):
        for seed in range(100000, 100008):
            _, frames = replay(seed, CANDIDATES["balanced"])
            group = task.case_group(seed)
            self.assertEqual(len(group), 2 * len(MOTIFS))
            self.assertEqual(group, tuple(f["color"] for f in frames[1:13]))

    def test_placement_choices_change_with_the_policy(self):
        seeds = range(100000, 100004)
        baseline = evaluate(task, seeds)
        reports = [evaluate(task, seeds, rule) for rule in CANDIDATES.values()]
        self.assertEqual(len({r.mean for r in reports}), len(reports))
        self.assertGreater(max(r.mean for r in reports), baseline.mean)
        self.assertGreater(max(r.passes for r in reports), baseline.passes)

    def test_only_placement_features_reach_the_rule(self):
        observed = set()

        def always_first(**features):
            observed.update(features)
            return {"rank": 0}

        result = play(always_first, 100005)
        self.assertEqual(
            observed, {"points", "clears", "peak", "holes", "roughness", "landing"}
        )
        self.assertLess(result.metrics["moves"], DROPS)
        self.assertFalse(result.passed)
