"""Small synthetic archives catch damaged evidence even after rehashing."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests import source_env
from trinkle.games import mosaic
from trinkle.games.experiment import PILOT, run
from trinkle.splits import AUDIT
from validation.game_replay import verify, verify_published


class GameReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.fixture = base / "fixture"
        with patch("trinkle.splits.random.SystemRandom", return_value=Random(27)):
            run(cls.fixture, train_size=2, validation_size=1, test_size=2, seed=72)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "upgrade"
        shutil.copytree(self.fixture, self.root)

    def edit(self, relative, mutate):
        path = self.root / relative
        obj = json.loads(path.read_bytes())
        mutate(obj)
        path.write_text(json.dumps(obj))
        manifest = self.root / "checksums.json"
        hashes = json.loads(manifest.read_bytes())
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(hashes))

    def test_cli_replays_without_changing_evidence(self):
        before = (self.root / "checksums.json").read_bytes()
        result = subprocess.run(
            [sys.executable, "-S", "-m", "validation.game_replay", self.root],
            env=source_env(),
            capture_output=True,
            check=True,
        )
        self.assertEqual(result.stdout.count(b"replay matched"), 3)
        self.assertEqual(before, (self.root / "checksums.json").read_bytes())

    def test_published_archive_runs_the_same_verifier(self):
        archive = shutil.make_archive(
            str(self.root.parent / "games"), "zip", self.root.parent, "upgrade"
        )
        data = Path(archive).read_bytes()
        with (
            patch("validation.game_replay.urlopen", return_value=io.BytesIO(data)),
            patch(
                "validation.game_replay.ARCHIVE_SHA256",
                hashlib.sha256(data).hexdigest(),
            ),
        ):
            self.assertEqual(verify_published(), verify(self.fixture))

    def test_published_download_rejects_bad_bytes_before_unpacking(self):
        with (
            patch("validation.game_replay.urlopen", return_value=io.BytesIO(b"bad")),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            verify_published()

    def test_missing_checksum_rejected(self):
        (self.root / "checksums.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Checksums"):
            verify(self.root)

    def test_altered_game_source_digest_rejected(self):
        self.edit("mosaic/freeze.json", lambda f: f.update(game_sha256="changed"))
        with self.assertRaisesRegex(ValueError, "source"):
            verify(self.root)

    def test_same_opening_with_new_seed_rejected(self):
        pilot = set(map(mosaic.opening, PILOT))
        duplicate = next(s for s in AUDIT if mosaic.opening(s) in pilot)
        self.edit(
            "mosaic/test-seeds.json", lambda seeds: seeds.__setitem__(0, duplicate)
        )
        with self.assertRaisesRegex(ValueError, "repeated case or group"):
            verify(self.root)

    def test_altered_winner_rejected(self):
        self.edit("mosaic/freeze.json", lambda f: f.update(winner="other"))
        with self.assertRaisesRegex(ValueError, "winner"):
            verify(self.root)

    def test_altered_metrics_rejected_even_when_passes_and_scores_match(self):
        def change(report):
            report["selected"]["trials"][0]["metrics"]["moves"] = -1

        self.edit("mosaic/test.json", change)
        with self.assertRaisesRegex(ValueError, "test replay"):
            verify(self.root)
