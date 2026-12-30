"""Orchard swipe mechanics and policy behavior on development starts only."""

import unittest
from itertools import pairwise
from random import Random

from trinkle import evaluate
from trinkle.games.orchard import (
    CANDIDATES,
    LANES,
    LIMIT,
    STONE,
    TARGET,
    _plant,
    opening,
    play,
    slide,
    task,
)
from trinkle.policy import checked, rules


def board_with(values):
    board = [0] * 25
    board[STONE] = -1
    for i, value in values.items():
        board[i] = value
    return tuple(board)


def replay(seed, policy):
    frames = []
    result = play(checked(task, rules(task, policy)), seed, frames.append)
    return result, frames


class OrchardTests(unittest.TestCase):
    def test_merge_once_from_the_leading_edge(self):
        board = board_with({0: 3, 1: 3, 2: 6, 4: 6})
        self.assertEqual(slide(board, "left"), (board_with({0: 6, 1: 12}), 18, 2))
        self.assertEqual(slide(board, "right"), (board_with({3: 6, 4: 12}), 18, 2))
        triple = board_with({0: 3, 2: 3, 3: 3})
        self.assertEqual(slide(triple, "right"), (board_with({3: 3, 4: 6}), 6, 1))

    def test_stone_splits_rows_and_columns(self):
        board = board_with({10: 3, 14: 3, 2: 6, 22: 6})
        for direction in LANES:
            after, gain, merges = slide(board, direction)
            self.assertEqual((gain, merges), (0, 0))
            self.assertEqual(after[STONE], -1)
            self.assertEqual(sum(board), sum(after))
        down, _, _ = slide(board, "down")
        self.assertEqual(down, board_with({20: 3, 24: 3, 7: 6, 22: 6}))
        self.assertEqual(slide(down, "down"), (down, 0, 0))

    def test_multiple_pairs_guarantee_a_six(self):
        for seed in range(100000, 100020):
            board = opening(seed)
            planted, (y, x) = _plant(board, Random(seed), 2)
            self.assertEqual(board[y * 5 + x], 0)
            self.assertEqual(planted[y * 5 + x], 6)

    def test_replay_preserves_every_move_score_and_spawn(self):
        policy = CANDIDATES["space"]
        trial, frames = replay(100000, policy)
        self.assertEqual((trial, frames), replay(100000, policy))
        self.assertEqual(trial, evaluate(task, [100000], policy).trials[0])
        self.assertIsNone(frames[0]["spawn"])
        self.assertEqual(frames[0]["move"], 0)
        self.assertEqual(frames[0]["score"], 0)
        self.assertEqual(sum(frames[0]["board"], ()), opening(100000))
        for before, after in pairwise(frames):
            board = sum(before["board"], ())
            moved, gain, merges = slide(board, after["direction"])
            self.assertNotEqual(board, moved)
            self.assertEqual(after["move"], before["move"] + 1)
            self.assertEqual(after["score"], before["score"] + gain)
            y, x = after["spawn"]
            spot = 5 * y + x
            planted = sum(after["board"], ())
            self.assertEqual(moved[spot], 0)
            self.assertIn(planted[spot], (6,) if merges >= 2 else (3, 6))
            self.assertEqual(moved, planted[:spot] + (0,) + planted[spot + 1 :])
        self.assertEqual(trial.score, frames[-1]["score"])
        self.assertEqual(trial.metrics["moves"], len(frames) - 1)
        self.assertLessEqual(len(frames) - 1, LIMIT)
        self.assertEqual(trial.passed, frames[-1]["peak"] >= TARGET)

    def test_distinct_starts_and_policies_change_play(self):
        seeds = range(100000, 100008)
        self.assertGreater(len({opening(seed) for seed in seeds}), 1)
        reports = [
            evaluate(task, seeds, policy)
            for policy in (task.baseline(), *CANDIDATES.values())
        ]
        outcomes = {tuple(t.score for t in report.trials) for report in reports}
        self.assertEqual(len(outcomes), len(reports))
        self.assertLess(min(r.passes for r in reports), max(r.passes for r in reports))
