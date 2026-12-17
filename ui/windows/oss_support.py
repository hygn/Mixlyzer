from PySide6 import QtCore, QtGui, QtWidgets
from core.playback.player import native_engine_built
from system import os_support
from system.i18n import tr

# What the package carries, each with where to support or find it (product names: not translated): every Python
# package the app runs on (build/notices.py's runtime_packages; tests/test_notices.py holds the two together: a
# package only the build or the developers' scripts need is not here) with the library inside it, then the works
# bundled beside them. The native engine's parts and the BLAS found are added where it is shown; the licences are
# Help > About's notices.
DEPENDENCIES = (
    ("Python", "https://www.python.org/psf/donations/"),
    # in the Python runtime: TLS, hashes
    ("OpenSSL", "https://www.openssl-library.org/"),
    ("SQLite", "https://sqlite.org/consortium.html"),
    # Qt itself is in the PySide6 packages (Essentials, Addons)
    ("Qt / PySide6 / Shiboken6", "https://doc.qt.io/qtforpython-6/"),
    ("pyqtgraph", "https://pyqtgraph.org/"),
    ("numpy", "https://numfocus.org/donate-to-numpy"),
    ("scipy", "https://numfocus.org/donate-to-scipy"),
    ("scikit-learn", "https://numfocus.org/donate-to-scikit-learn"),
    ("joblib", "https://joblib.readthedocs.io/"),
    ("threadpoolctl", "https://github.com/joblib/threadpoolctl"),
    ("numba", "https://github.com/numba/numba"),
    ("llvmlite (LLVM)", "https://github.com/numba/llvmlite"),
    ("librosa", "https://github.com/librosa/librosa"),
    ("audioread", "https://github.com/beetbox/audioread"),
    ("audioop-lts", "https://pypi.org/project/audioop-lts/"),
    ("standard-aifc / standard-chunk / standard-sunau", "https://github.com/youknowone/python-deadlib"),
    ("decorator", "https://github.com/micheles/decorator"),
    ("lazy_loader", "https://github.com/scientific-python/lazy_loader"),
    ("msgpack", "https://msgpack.org/"),
    ("packaging", "https://github.com/pypa/packaging"),
    ("platformdirs", "https://github.com/platformdirs/platformdirs"),
    ("pooch", "https://github.com/fatiando/pooch"),
    ("requests", "https://requests.readthedocs.io/"),
    ("certifi", "https://github.com/certifi/python-certifi"),
    ("charset-normalizer", "https://github.com/Ousret/charset_normalizer"),
    ("idna", "https://github.com/kjd/idna"),
    ("urllib3", "https://github.com/urllib3/urllib3"),
    ("typing_extensions", "https://github.com/python/typing_extensions"),
    # the rendered WAV is written by it; FFmpeg alone reads audio files
    ("soundfile (libsndfile)", "https://github.com/bastibe/python-soundfile"),
    ("cffi", "https://github.com/python-cffi/cffi/"),
    ("pycparser", "https://github.com/eliben/pycparser"),
    ("soxr (libsoxr)", "https://github.com/dofuuz/python-soxr"),
    ("psutil", "https://github.com/giampaolo/psutil"),
    # rekordbox's library, read for the Sync tab's phrases
    ("pyrekordbox", "https://github.com/dylanljones/pyrekordbox"),
    ("bidict", "https://github.com/jab/bidict"),
    ("construct", "https://github.com/construct/construct"),
    ("SQLAlchemy", "https://www.sqlalchemy.org/"),
    ("python-dateutil", "https://github.com/dateutil/dateutil"),
    ("six", "https://github.com/benjaminp/six"),
    ("sqlcipher3-wheels (SQLCipher)", "https://github.com/laggykiller/sqlcipher3"),
    ("SudachiPy", "https://github.com/WorksApplications/sudachi.rs"),
    # the dictionary includes UniDic (NINJAL; GPL / LGPL / BSD, used under BSD) and part of NEologd
    ("SudachiDict (UniDic, NEologd)", "https://github.com/WorksApplications/SudachiDict"),
    ("anyascii", "https://github.com/anyascii/anyascii"),
    ("pypinyin", "https://github.com/mozillazg/python-pinyin"),
    ("RapidFuzz", "https://github.com/rapidfuzz/RapidFuzz"),
    # the Cantonese readings' tables (assets/readings/cantonese_*.tsv) are made with it from rime-cantonese and
    # HKCanCor, both CC BY 4.0; the package holds the tables, not PyCantonese
    ("PyCantonese (rime-cantonese, HKCanCor)", "https://pycantonese.org"),
    # assets/readings/unihan_taiwan_mandarin.tsv: Unicode License V3
    ("Unicode Unihan Database", "https://www.unicode.org/charts/unihan.html"),
    ("CMU Pronouncing Dictionary", "http://www.speech.cs.cmu.edu/cgi-bin/cmudict"),
    # the tie-ups' theme song table and the tie-up reader's model (assets/tieups/NOTICE.txt): made from its articles
    ("Wikipedia (Wikimedia Foundation)", "https://donate.wikimedia.org/"),
    # the tie-up reader's model was pretrained on its records
    ("Media Arts Database (メディア芸術データベース)", "https://mediag.bunka.go.jp/madb_lab/"),
    ("Noto Sans (JP, KR, SC, TC)", "https://fonts.google.com/noto"),
    ("FFmpeg", "https://ffmpeg.org/donations.html"),
    # the package's bootloader and run-time hooks
    ("PyInstaller", "https://pyinstaller.org/"),
)


RUST_FOUNDATION = "https://rustfoundation.org/get-involved/"


class SupportDialog(QtWidgets.QDialog):
    """Dialog encouraging donations to Python and key dependencies."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Support Python & Open Source"))
        self.setModal(False)
        self.resize(560, 520)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        intro = QtWidgets.QLabel(
            tr("This app is built on the shoulders of open-source projects.\nIf you'd like to support the ecosystem, here are some ways.")
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        # Quick actions: where to donate (the organisations' names: not translated)
        quick = QtWidgets.QHBoxLayout()
        btn_psf = QtWidgets.QPushButton("Python (PSF)")
        btn_psf.clicked.connect(lambda: self._open_url("https://www.python.org/psf/donations/"))
        btn_numfocus = QtWidgets.QPushButton("NumFOCUS")
        btn_numfocus.clicked.connect(lambda: self._open_url("https://numfocus.org/donate"))
        quick.addWidget(btn_psf)
        quick.addWidget(btn_numfocus)
        btn_ffmpeg = QtWidgets.QPushButton("FFmpeg")       # every audio file is read through it
        btn_ffmpeg.clicked.connect(lambda: self._open_url("https://ffmpeg.org/donations.html"))
        quick.addWidget(btn_ffmpeg)
        if native_engine_built():       # the native audio engine is written in Rust
            btn_rust = QtWidgets.QPushButton("Rust Foundation")
            btn_rust.clicked.connect(lambda: self._open_url(RUST_FOUNDATION))
            quick.addWidget(btn_rust)
        root.addLayout(quick)

        # Dependencies list with links
        deps = self._curated_dependencies()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(inner)
        form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        form.setFormAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)

        for name, url in deps:
            roww = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(roww)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(6)
            lbl = QtWidgets.QLabel(name)
            btn = QtWidgets.QPushButton(tr("Open Link"))
            btn.clicked.connect(lambda _=False, u=url: self._open_url(u))
            hl.addWidget(lbl)
            hl.addStretch(1)
            hl.addWidget(btn)
            form.addRow(roww)

        scroll.setWidget(inner)
        root.addWidget(scroll, 1)

        # Close button
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        btns.accepted.connect(self.accept)
        # Map Close button to reject for non-modal behavior
        close_btn = btns.button(QtWidgets.QDialogButtonBox.Close)
        if close_btn is not None:
            close_btn.clicked.connect(self.reject)
        root.addWidget(btns)

    def _open_url(self, url: str):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))

    def _curated_dependencies(self):
        filtered = list(DEPENDENCIES)    # listed as they are: none is imported to be listed
        # Add detected open-source BLAS backend if present (exclude MKL/Accelerate/Unknown)
        blas = self._detect_blas_backend()
        if blas is not None:
            filtered.append(blas)
        if native_engine_built():
            filtered += self._native_engine_dependencies()
        return filtered

    @staticmethod
    def _native_engine_dependencies():
        """What the native audio engine (audioengine/native) is built from: its library beside it (VOLK) and
        the crates compiled in (the whole list with licences: cargo metadata; LGPL volk-rs, the rest MIT /
        Apache-2.0 / Zlib / BSD / Unlicense), with the C runtime parts linked in. Each links to where its maintainer
        takes sponsorship (GitHub Sponsors; the Rust project's own: the Rust Foundation), else to its repository
        (checked 2026-12-17)."""
        per_system = []
        if os_support.IS_WINDOWS:
            # the WASAPI output of its own, the threads' priority
            per_system.append(("windows-rs", "https://github.com/microsoft/windows-rs"))
        if not os_support.IS_WINDOWS:
            per_system.append(("libc (Rust)", RUST_FOUNDATION))
        if os_support.IS_LINUX:
            # rtkit's D-Bus calls (the threads' priority)
            per_system.append(("zbus", "https://github.com/sponsors/zeenix"))
        if os_support.IS_MACOS:
            # CoreAudio through cpal, the power activity (NSProcessInfo)
            per_system.append(("objc2", "https://github.com/madsmtm/objc2"))
        return [
            ("Rust", RUST_FOUNDATION),
            # beside the engine as libvolk (LGPL-3.0-or-later), with Google's cpu_features (Apache-2.0) inside
            ("VOLK (cpu_features)", "https://github.com/gnuradio/volk"),
            ("volk-rs", "https://github.com/sponsors/ThomasHabets"),
            ("cpal", "https://github.com/RustAudio/cpal"),
            ("RustFFT", "https://github.com/ejmahler/RustFFT"),
            ("RealFFT", "https://github.com/sponsors/HEnquist"),
            ("num-complex", "https://github.com/rust-num/num-complex"),
            ("crc32fast", "https://github.com/srijs/rust-crc32fast"),
            # a MIDI controller (WinMM, ALSA, CoreMIDI)
            ("midir", "https://github.com/Boddlnagg/midir"),
        ] + per_system

    def _detect_blas_backend(self):
        """Detect the BLAS backend via NumPy and return only open-source ones.

        Returns:
            Optional[tuple[str, str]]: (display_name, url) for OpenBLAS/BLIS/ATLAS,
            otherwise None for MKL/Accelerate/Unknown.
        """
        try:
            from numpy import __config__ as _npconf

            keys = [
                'blas_opt_info', 'openblas_info', 'blis_info',
                'atlas_3_10_blas_threads_info', 'atlas_blas_info',
                'lapack_opt_info',
            ]
            infos = {}
            for k in keys:
                try:
                    d = _npconf.get_info(k)
                except Exception:
                    d = {}
                if d:
                    infos[k] = d

            libs = set()
            for d in infos.values():
                for lib in (d.get('libraries') or []):
                    try:
                        libs.add(str(lib).lower())
                    except Exception:
                        pass
                for arg in (d.get('extra_link_args') or []):
                    s = str(arg).lower()
                    if 'openblas' in s:
                        libs.add('openblas')
                    if 'atlas' in s:
                        libs.add('atlas')
                    if 'blis' in s:
                        libs.add('blis')

            # Fallback: parse __config__.show output
            try:
                import io, contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    _npconf.show()
                txt = buf.getvalue().lower()
                if 'openblas' in txt:
                    libs.add('openblas')
                if 'atlas' in txt:
                    libs.add('atlas')
                if 'blis' in txt:
                    libs.add('blis')
            except Exception:
                pass

            # Return only open-source ones
            if 'openblas' in libs or 'openblas_info' in infos:
                return ("OpenBLAS", "http://www.openmathlib.org/OpenBLAS/docs/about/")
            if 'blis' in libs or 'blis_info' in infos:
                return ("BLIS", "https://github.com/flame/blis")
            if 'atlas' in libs or any(k.startswith('atlas') for k in infos):
                return ("ATLAS", "http://math-atlas.sourceforge.net/")

            # Non-OSS or unknown: skip
            return None
        except Exception:
            return None
