"""Rendering follows the same observations and scoring as the saved policies."""

import hashlib
import itertools
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from trinkle.games import orchard
from trinkle.policy import checked, rules

if find_spec("PIL"):
    from studio import game_replays as replay


@unittest.skipUnless(find_spec("PIL"), "Game videos need Pillow")
class GameVideo(unittest.TestCase):
    def test_slide_paths_reconstruct_the_actual_board_before_each_spawn(self):
        states = []
        act = checked(orchard.task, rules(orchard.task, orchard.CANDIDATES["space"]))
        orchard.play(act, 40100, states.append)
        for before, after in itertools.pairwise(states):
            board = sum(before["board"], ())
            result = [0] * len(board)
            result[orchard.STONE] = -1
            for src, dst in replay.motions(board, after["direction"]):
                result[dst] += board[src]
            row, col = after["spawn"]
            self.assertEqual(result[row * orchard.SIZE + col], 0)
            result[row * orchard.SIZE + col] = after["board"][row][col]
            self.assertEqual(tuple(result), sum(after["board"], ()))

    def test_all_three_video_streams_start_from_recorded_games(self):
        for game in replay.GAMES.values():
            with self.subTest(game=game.task.name):
                states = []
                act = checked(game.task, rules(game.task, game.task.baseline()))
                result = game.play(act, 40100, states.append)
                self.assertEqual(result, game.play(act, 40100))
                frames = replay.frames(game, states)
                first = next(frames)
                self.assertEqual(first.size, (1920, 1080))
                self.assertEqual(first.mode, "RGB")
                self.assertNotEqual(first.tobytes(), next(frames).tobytes())

    def test_export_rejects_an_edited_policy_before_calling_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "summary.json").write_text('{"orchard":{"sha256":"changed"}}')
            game = root / "orchard"
            game.mkdir()
            sha = hashlib.sha256(Path(orchard.__file__).read_bytes()).hexdigest()
            (game / "freeze.json").write_text(json.dumps({"game_sha256": sha}))
            (game / "best.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "policy differs"):
                replay.export(root, root / "media", 40100)
