"""system.version: the app's version is pyproject.toml's (the diagnostics name it); a package's build_info.json read."""
import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from system.version import APP_VERSION, read_build_info, version_text

ROOT = Path(__file__).resolve().parents[3]
COMMIT = "0123456789abcdef0123456789abcdef01234567"


class VersionTests(unittest.TestCase):
    def test_pyprojects(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertEqual(APP_VERSION, project["version"])

    def test_source_names_no_commit(self):
        self.assertEqual(version_text(), f"{APP_VERSION} (source)")


class BuildInfoTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "build_info.json"

    def tearDown(self):
        self._dir.cleanup()

    def read(self, content) -> str | None:
        self.path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return read_build_info(self.path)

    def test_commit(self):
        self.assertEqual(self.read({"commit": COMMIT, "modified": False}), "0123456789ab")
        self.assertEqual(self.read({"commit": COMMIT, "modified": True}), "0123456789ab modified")

    def test_not_one(self):
        self.assertIsNone(read_build_info(self.path))       # missing
        for content in ("{", "[]", {"modified": True}, {"commit": "abc"}, {"commit": COMMIT.upper()},
                        {"commit": COMMIT + "\n"}, {"commit": 12}):
            with self.subTest(content=content):
                self.assertIsNone(self.read(content))


if __name__ == "__main__":
    unittest.main()
