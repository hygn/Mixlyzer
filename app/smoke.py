"""The built package's smoke test (build/smoke_test.py, the manual workflow's step after the build):
`Mixlyzer --smoke-test REPORT AUDIO` (absolute paths: the app works in its own folder) starts as a user starts it, analyses AUDIO once the window is up (not stored in
the library), writes REPORT (JSON) and quits, its exit code 0 when the analysis gave beats. It checks what only a
package can get wrong: the frozen worker processes, the bundled FFmpeg, models and native engine. A box shown
meanwhile (nobody is there to answer it) is closed, its text kept in the report. Without the argument nothing here
runs. The report's words are English, as the logs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

from PySide6 import QtCore, QtWidgets

ARG = "--smoke-test"
TIMEOUT_SEC = 900       # the analysis given up after this: a frozen worker that never answers


class SmokeTest(QtCore.QObject):
    def __init__(self, app: QtWidgets.QApplication, report: Path, audio: Path) -> None:
        super().__init__(app)
        self._app = app
        self._report_path = report
        self._audio = audio
        self._started = time.monotonic()
        self._window = None
        self._analysis_id: Optional[str] = None
        self._report: dict = {"dialogs": []}
        self._done = False
        # a box shown at the start or later is closed (its text kept): no one answers it here
        self._boxes = QtCore.QTimer(self)
        self._boxes.setInterval(500)
        self._boxes.timeout.connect(self._close_boxes)
        self._boxes.start()
        QtCore.QTimer.singleShot(TIMEOUT_SEC * 1000, lambda: self._finish(error="timed out"))

    def _close_boxes(self) -> None:
        box = self._app.activeModalWidget()
        if box is None:
            return
        text = box.text() if isinstance(box, QtWidgets.QMessageBox) else ""
        self._report["dialogs"].append(f"{box.windowTitle()}: {text}".strip())
        box.close()

    def window_shown(self, window) -> None:
        """The window is up: the analysis asked for."""
        from system import os_support
        from system.version import APP_VERSION, build_commit
        self._window = window
        self._report.update(version=APP_VERSION, commit=build_commit(), os=os_support.os_name(),
                            native_engine=bool(getattr(window.player, "native", False)),
                            startup_sec=round(time.monotonic() - self._started, 1))
        workflow = window.analysis_workflow
        workflow.ended.connect(self._ended)
        self._analysis_id = workflow.request(str(self._audio), store=False)
        if self._analysis_id is None:
            self._finish(error="the analysis was not started")

    def _ended(self, analysis_id: str, result, error: str) -> None:
        if analysis_id != self._analysis_id:
            return
        analysis = (result or {}).get("analysis") if not error else None
        if analysis is None:
            self._finish(error=error or "no analysis")
            return
        self._report.update(duration_sec=round(float(analysis.duration_sec), 2),
                            main_tempo=round(float(analysis.main_tempo), 2), beats=int(len(analysis.beats)),
                            phrases=len(analysis.phrases), keys=int(len(analysis.key_segments)))
        self._finish(error="" if len(analysis.beats) else "no beats")

    def _finish(self, *, error: str) -> None:
        if self._done:
            return
        self._done = True
        self._report.update(ok=not error, error=error, total_sec=round(time.monotonic() - self._started, 1))
        try:
            self._report_path.write_text(json.dumps(self._report, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"[Smoke] report not written: {exc}")
        code = 0 if not error else 1
        if self._window is not None:
            self._window.close()
        self._app.exit(code)


def install(app: QtWidgets.QApplication) -> Optional[SmokeTest]:
    """The smoke test when the command line asks for it (``--smoke-test REPORT AUDIO``), else None."""
    argv = sys.argv
    if ARG not in argv:
        return None
    at = argv.index(ARG)
    if at + 2 >= len(argv):
        print(f"[Smoke] {ARG} REPORT AUDIO")
        return None
    return SmokeTest(app, Path(argv[at + 1]).resolve(), Path(argv[at + 2]).resolve())
