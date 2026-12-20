"""The third-party notices (assets/notices/THIRD_PARTY_NOTICES.txt, build/notices.py) name what the package carries:
every dependency the project declares, the native engine's VOLK and crates, the fonts, the data; and the spec ships
the file. A dependency added without running build/notices.py again fails here."""
import re
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTICES = ROOT / "assets" / "notices" / "THIRD_PARTY_NOTICES.txt"


def entries() -> set[str]:
    """The notices' entries, by their names lower-cased (--- name version)."""
    text = NOTICES.read_text(encoding="utf-8")
    return {m.group(1).lower() for m in re.finditer(r"^--- (\S+)", text, re.M)}


class NoticesTests(unittest.TestCase):
    def test_every_declared_dependency_is_named(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        names = {re.split(r"[<>=!~ ;\[]", d, maxsplit=1)[0].lower() for d in project["dependencies"]}
        named = {n.replace("_", "-") for n in entries()}
        self.assertEqual({n for n in names if n.replace("_", "-") not in named}, set())

    def test_the_bundled_works_and_their_texts(self):
        text = NOTICES.read_text(encoding="utf-8")
        for name in ("Python", "Qt", "libsndfile", "PyInstaller", "VOLK", "cpu_features", "The Rust standard library", "Noto Sans",
                     "Unicode Character Database", "CMU Pronouncing Dictionary", "Hong Kong Cantonese Corpus",
                     "rime-cantonese",
                     "The GNU General Public License v3"):
            self.assertIn(f"--- {name}", text, name)
        self.assertIn("GNU LESSER GENERAL PUBLIC LICENSE", text)
        self.assertIn("SIL OPEN FONT LICENSE", text.upper())
        # the engine's crates (Cargo.lock), each named
        lock = (ROOT / "audioengine" / "native" / "Cargo.lock").read_text(encoding="utf-8")
        crates = set(re.findall(r'^name = "([^"]+)"', lock, re.M)) - {"mixlyzer-engine", "mixlyzer_engine"}
        for crate in ("cpal", "volk", "midir"):
            if crate in crates:
                self.assertIn(crate, entries(), crate)

    def test_the_spec_ships_them_and_no_cantonese_corpus(self):
        spec = (ROOT / "build" / "mixlyzer.spec").read_text(encoding="utf-8")
        self.assertIn("shipped('assets/notices')", spec)
        # the package holds the packages the app runs on alone, which the notices name: every other installed one
        # (a development group's) is left out
        self.assertIn("set(development_modules())", spec)
        # and its binaries are the repository's and Python's own, none found on the build computer's search path;
        # Qt Multimedia's media backends (Qt's FFmpeg libraries, which the notices do not name) left out
        self.assertIn("a.binaries = no_media_backends(own_binaries(a.binaries))", spec)
        project =tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        declared = {re.split(r"[<>=!~ ;\[]", d, maxsplit=1)[0].lower() for d in project["dependencies"]}
        self.assertEqual(declared & {"pyinstaller", "setuptools", "pillow", "matplotlib", "torch", "babel"}, set())
        # the Cantonese readings are the tables written out (build/cantonese.py) with their data's licences; none of
        # pycantonese's corpora (CantoMap: GPL-3.0) is shipped
        self.assertNotIn("pycantonese", spec)
        for name in ("cantonese_words.tsv", "cantonese_chars.tsv", "HKCANCOR-LICENSE.txt",
                     "RIME-CANTONESE-LICENSE.txt"):
            self.assertTrue((ROOT / "assets" / "readings" / name).is_file(), name)
        # FFmpeg checked by the notices' own build before it is shipped
        self.assertIn("+ ffmpeg()", spec)
        self.assertIn("notices.ffmpeg_build(", spec)


class OpenSourceWindowTests(unittest.TestCase):
    """The Open Source window (ui/windows/oss_support.py) lists what the package carries: every package the app
    runs on, and none of a development group's."""
    PARTS = {"pyside6-addons": "pyside6", "pyside6-essentials": "pyside6", "sudachidict-core": "sudachidict"}

    @staticmethod
    def key(name: str) -> str:
        return re.sub(r"[-_. ]", "", name.lower())

    def setUp(self):
        sys.path.insert(0, str(ROOT / "build"))
        import notices
        from ui.windows.oss_support import DEPENDENCIES
        self.notices = notices
        self.listed = " | ".join(self.key(name) for name, _url in DEPENDENCIES)

    def tearDown(self):
        sys.path.remove(str(ROOT / "build"))

    def test_every_package_the_app_runs_on_is_listed(self):
        missing = [name for name in self.notices.runtime_packages()
                   if self.key(self.PARTS.get(name.lower(), name)) not in self.listed]
        self.assertEqual(missing, [])

    def test_no_development_package_is_listed(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        runtime = {self.key(name) for name in self.notices.runtime_packages()}
        development = {self.key(re.split(r"[<>=!~ ;\[]", d, maxsplit=1)[0]) for group in project["dependency-groups"].values()
                       for d in group} - runtime
        # named for what the package holds of them: the Cantonese tables' data, the bootloader
        development -= {"pycantonese", "pyinstaller"}
        self.assertEqual(sorted(name for name in development if name in self.listed), [])


class FFmpegBuildTests(unittest.TestCase):
    """An FFmpeg is shipped only as FFmpeg's own code under the LGPL (build/notices.py's ffmpeg_build, which the spec
    runs too): no GPL or nonfree build, no library of another project linked into it."""

    OWN = ("--disable-everything", "--disable-autodetect", "--extra-version=mixlyzer", "--enable-decoder=aac",
           "--enable-demuxer=mov", "--enable-filter=aresample")

    def version_text(self, *options: str) -> str:
        return ("ffmpeg version n7.1.3-19-gdac2a1116d-mixlyzer Copyright (c) 2000-2025 the FFmpeg developers\n"
                "built with clang version 21.1.2\n"
                f"configuration: {' '.join(options)}\n"
                "libavutil      59. 39.100 / 59. 39.100\n")

    def setUp(self):
        sys.path.insert(0, str(ROOT / "build"))
        import notices
        self.notices = notices

    def tearDown(self):
        sys.path.remove(str(ROOT / "build"))

    def test_its_own_build_is_read(self):
        version, compiler, options = self.notices.ffmpeg_build(self.version_text(*self.OWN, "--enable-small"))
        self.assertEqual(version, "n7.1.3-19-gdac2a1116d-mixlyzer")
        self.assertEqual(compiler, "clang version 21.1.2")
        self.assertIn("--enable-decoder=aac", options)

    def test_a_gpl_or_nonfree_build_is_refused(self):
        for option in ("--enable-gpl", "--enable-nonfree"):
            with self.assertRaises(SystemExit, msg=option):
                self.notices.ffmpeg_build(self.version_text(*self.OWN, option))

    def test_another_projects_library_is_refused(self):
        # an "LGPL" build may link a GPL library inside another (BtbN's chromaprint, built on FFTW)
        for option in ("--enable-chromaprint", "--enable-libopus", "--enable-zlib", "--enable-schannel"):
            with self.assertRaises(SystemExit, msg=option):
                self.notices.ffmpeg_build(self.version_text(*self.OWN, option))
        with self.assertRaises(SystemExit):     # the libraries it would find by itself
            self.notices.ffmpeg_build(self.version_text("--disable-everything", "--enable-decoder=aac"))

    def test_the_notices_name_the_root_ffmpeg(self):
        if not self.notices.FFMPEG.is_file():
            self.skipTest("no FFmpeg at the repository's root")
        version, _compiler, _options = self.notices.ffmpeg_build(self.notices.ffmpeg_version_text())
        self.assertIn(f"--- FFmpeg {version}\n", NOTICES.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
