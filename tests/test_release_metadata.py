"""Keep the package, release link and software citations on the same version."""

import json
import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReleaseMetadata(unittest.TestCase):
    def test_public_versions_match_the_package(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        version = project["version"]
        url = project["urls"]["Repository"]
        readme = (ROOT / "README.md").read_text()
        bib = (ROOT / "docs/citation.bib").read_text().strip()
        csl = json.loads((ROOT / "docs/citation.json").read_text())[0]
        cff = (ROOT / "CITATION.cff").read_text().splitlines()

        self.assertEqual(csl["version"], version)
        self.assertIn(f'version: "{version}"', cff)
        self.assertRegex(bib, rf"version\s*=\s*\{{{re.escape(version)}\}}")
        self.assertIn(bib, readme)
        self.assertIn(f"(Version {version})", readme)
        self.assertIn(f"[v{version}]({url}/releases/tag/v{version})", readme)
