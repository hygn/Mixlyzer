"""system.resource_paths.app_folder: the project root from source, the exe's folder in a package, and in macOS' app
bundle Application Support's folder (made when missing), never the bundle itself."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from system import os_support, resource_paths


class AppFolderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.data = self.tmp / "Application Support" / "Mixlyzer"

    def tearDown(self):
        self._tmp.cleanup()

    def folder(self, exe: Path, *, macos: bool) -> Path:
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.touch()
        with mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(sys, "executable", str(exe)), \
                mock.patch.object(os_support, "IS_MACOS", macos), \
                mock.patch.object(resource_paths, "MACOS_DATA", self.data):
            return resource_paths.app_folder()

    def test_from_source_the_project_root(self):
        self.assertEqual(resource_paths.app_folder(), resource_paths.project_root())

    def test_a_package_its_exe_folder(self):
        exe = self.tmp / "Mixlyzer" / "Mixlyzer"
        self.assertEqual(self.folder(exe, macos=False), exe.parent.resolve())
        self.assertEqual(self.folder(exe, macos=True), exe.parent.resolve())    # macOS without a bundle
        self.assertFalse(self.data.exists())

    def test_the_macos_bundle_application_support(self):
        exe = self.tmp / "Mixlyzer.app" / "Contents" / "MacOS" / "Mixlyzer"
        self.assertEqual(self.folder(exe, macos=True), self.data)
        self.assertTrue(self.data.is_dir())


if __name__ == "__main__":
    unittest.main()
