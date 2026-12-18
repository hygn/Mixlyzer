from PySide6 import QtCore, QtWidgets, QtGui
import numpy as np
import pyqtgraph as pg
from core.workflows.event_bus import EventBus
from core.marks.colors import get_cue_point_color, jump_cue_colors
from core.marks.phrases import (
    abbreviate_phrase_labels,
    phrase_strip_segments,
    phrase_tint_spans,
)
from views.render.color import key_label_text_color
from views.render.keystrip import (
    key_segment_label, key_segment_rows, key_strip_segments, scaled_tempo_segments, transposed,
)
from views.background import PHRASE_EDIT_SETTLE_MS, ImageAnswer, draw_on_thread
from views.render.wave import band_ranges, render_wave_overview
from views.base import EDIT_PAGES, edit_emphasis, emphasis_opacity, emphasis_size, emphasis_width, shown_played
from views.change_flash import BLINK_MS, BLINKS, HOLD_MS, Blinker, LitBands, band_rect, phrase_lit_segments
from views.held_drag import HeldDrag
from views.segment_strip import SegmentStrip
from core.track.changes import BEATGRID, CUE, JUMPCUE, PHRASE
from core.settings.store import current as current_settings
from analyzer.music.tempo_rows import segment_end_bpm


# Pixel rows of the overview waveform image.
OVERVIEW_WAVE_HEIGHT = 64
PHRASE_OPACITY = 0.5        # the phrase band over the waveform
CUE_POINT_SIZE = 7          # px
JUMP_CUE_SIZE = 10.0        # px
BPM_LINE = ((245, 245, 245, 230), 1.2)    # the BPM strip's line: colour, width
BOUNDARY = ((255, 255, 255, 220), 1.0)    # key / phrase segment boundaries
OVERVIEW_MIN_PX = 6         # the least width of a change here (a 0.5 s move is 2 pixels of a whole track)
BPM_LIT = (120, 120, 120)   # the BPM strip's stretch while lit (views.change_flash)


def _screen_pixel_width() -> int:
    """Device pixels across the widest screen: the overview image is drawn at
    this many columns (one per pixel when the overview spans that screen)."""
    screens = QtGui.QGuiApplication.screens()
    return max((int(round(screen.geometry().width() * screen.devicePixelRatio())) for screen in screens), default=4096)


def _down_triangle_path() -> QtGui.QPainterPath:
    path = QtGui.QPainterPath()
    path.moveTo(-0.5, -0.6)
    path.lineTo(0.5, -0.6)
    path.lineTo(0.0, 0.6)
    path.closeSubpath()
    return path


class SeekOnlyViewBox(HeldDrag, pg.ViewBox):
    """Seek-only view box used for scrub interactions. The button lost elsewhere (a box opened, the app left) ends
    the scrub where it was last read (HeldDrag)."""
    def __init__(self, bus, get_duration, get_time=lambda: 0.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bus = bus              # def seek_cb(t: float) -> None
        self._get_duration = get_duration    # def get_duration() -> float
        self._get_time = get_time            # the playhead now: where a scrub with no place read ends
        self._scrub_t: float | None = None   # the scrub's last place read
        self._scrubbing = False              # pressed, not let go
        self.setMouseEnabled(x=False, y=False)
        self.setDefaultPadding(0.0)
        if hasattr(self, 'setWheelEnabled'):
            self.setWheelEnabled(False)
        self._watch_focus()

    def _held(self) -> bool:
        return self._scrubbing

    def _let_go(self) -> None:
        self._scrubbing = False
        t = self._scrub_t if self._scrub_t is not None else float(self._get_time())
        self._scrub_t = None
        self.bus.sig_scrub_end.emit(t)

    def wheelEvent(self, ev):
        ev.ignore()

    def mousePressEvent(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            self._scrub_t = None
            self._scrubbing = True
            self.bus.sig_scrub_begin.emit()
            t = self._map_scene_x_to_time(ev.scenePos().x())
            if t is not None:
                self._scrub_t = t
                self.bus.sig_scrub_update.emit(t)
        ev.accept()

    def mouseMoveEvent(self, ev):
        if ev.buttons() & QtCore.Qt.LeftButton:
            t = self._map_scene_x_to_time(ev.scenePos().x())
            if t is not None:
                self._scrub_t = t
                self.bus.sig_scrub_update.emit(t)
        ev.accept()

    def mouseReleaseEvent(self, ev):
        if ev.button() == QtCore.Qt.LeftButton:
            # a begun scrub always ends (its listeners hold their state until it does): where the release is read,
            # else where it was last read, else where the playhead is
            t = self._map_scene_x_to_time(ev.scenePos().x())
            if t is None:
                t = self._scrub_t if self._scrub_t is not None else float(self._get_time())
            self._scrub_t = None
            self._scrubbing = False
            self.bus.sig_scrub_end.emit(t)
        ev.accept()

    def _map_scene_x_to_time(self, scene_x):
        x = self.mapSceneToView(QtCore.QPointF(scene_x, 0)).x()
        if not np.isfinite(x):
            return None
        dur = float(self._get_duration() or 0.0)
        return float(np.clip(x, 0.0, max(0.0, dur)))


class _LitMarks:
    """What blinks in the overview: the key strip darkened, the phrase strip at its full colour, the BPM strip filled
    under its line and labels (black: nothing to darken), a white CUE marker, a white JumpCUE square under its letter."""

    def __init__(self, plot: pg.PlotItem):
        self.strips = LitBands()
        self.strips.setZValue(6.5)      # over the strips; under their boundaries and labels
        self.phrases = SegmentStrip()
        self.phrases.setZValue(6.5)
        self.phrases.setVisible(False)
        self.bpm = LitBands(solid=BPM_LIT)
        self.bpm.setZValue(4.5)         # over the BPM strip's black and the played part's shade; under its line and labels
        self.marker = pg.ScatterPlotItem(size=CUE_POINT_SIZE + 3, pen=pg.mkPen((0, 0, 0), width=1),
                                         brush=pg.mkBrush(255, 255, 255), pxMode=True, symbol=_down_triangle_path())
        self.marker.setZValue(27)       # over the CUE markers, under the playhead
        self.marker.setVisible(False)
        self.jump_cue = pg.ScatterPlotItem(symbol="s", size=JUMP_CUE_SIZE, pen=pg.mkPen((0, 0, 0), width=1),
                                           brush=pg.mkBrush(255, 255, 255), pxMode=True)
        self.jump_cue.setZValue(19.5)   # over a JumpCUE's square (19), under its letter (20)
        self.jump_cue.setVisible(False)
        for item in (self.strips, self.phrases, self.bpm, self.marker, self.jump_cue):
            plot.addItem(item, ignoreBounds=True)

    def draw(self, strips, phrases, phrase_lane: tuple[float, float], bpm, cues, cue_y: float, jump_cues,
             jump_y: float) -> None:
        self.strips.set_rects(strips)
        self.phrases.set_segments(phrases, *phrase_lane)
        self.bpm.set_rects(bpm)
        self.marker.setData(cues, [cue_y] * len(cues))
        self.jump_cue.setData(jump_cues, [jump_y] * len(jump_cues))

    def set_lit(self, lit: bool) -> None:
        self.strips.set_lit(lit)
        self.bpm.set_lit(lit)
        self.phrases.setVisible(lit)
        self.marker.setVisible(lit)
        self.jump_cue.setVisible(lit)


class OverviewWidget(QtWidgets.QWidget):
    def __init__(self, bus: EventBus, *, tl=None, model):
        super().__init__()
        self.bus = bus
        self.tl = tl
        self.model = model

        self.canvas = pg.GraphicsLayoutWidget(show=True)
        try:
            self.canvas.ci.layout.setContentsMargins(8, 8, 8, 8)
            self.canvas.ci.layout.setSpacing(0)
        except Exception:
            pass
        self.vb = SeekOnlyViewBox(
            bus= bus,
            get_duration=lambda: self.duration,
            get_time=lambda: float(self.tl.current_time) if self.tl is not None else 0.0,
        )

        self.p = self.canvas.addPlot(row=0, col=0, viewBox=self.vb)
        self.p.setMenuEnabled(False)
        self.p.hideButtons()
        self.p.hideAxis("left")
        self.p.hideAxis("bottom")
        try:
            self.p.layout.setContentsMargins(0, 0, 0, 0)
            self.p.layout.setSpacing(0)
        except Exception:
            pass

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 6)
        layout.setSpacing(4)
        layout.addWidget(self.canvas, 1)

        self._current_time = 0.0
        # Device-pixel column of the playhead last drawn; the overview is
        # redrawn only when the playhead moves to another pixel column.
        self._now_px: int | None = None

        self.img_wave = pg.ImageItem(); self.p.addItem(self.img_wave)
        if hasattr(self.img_wave, "setAutoDownsample"):
            self.img_wave.setAutoDownsample(True)
        try:
            self.img_wave.setCacheMode(QtWidgets.QGraphicsItem.DeviceCoordinateCache)
        except Exception:
            pass
        self.img_wave.setOpts(interpolation='nearest')
        self._wave_source = None    # what the waveform shown was drawn from (None: none shown); its id(wave) first
        self._wave_wanted = None    # what the waveform being drawn is drawn from (None: none asked)
        self._wave_held = ()        # the waves of the two, held: no other one takes their address meanwhile
        self._wave_answer = ImageAnswer()
        self._wave_answer.drawn.connect(self._on_waveform_drawn)
        self._phrase_settle = QtCore.QTimer(self)      # RGB Phrase: the waveform drawn again once the edits pause
        self._phrase_settle.setSingleShot(True)
        self._phrase_settle.setInterval(PHRASE_EDIT_SETTLE_MS)
        self._phrase_settle.timeout.connect(self.refresh_waveform)
        self.played_overlay = QtWidgets.QGraphicsRectItem()
        self.played_overlay.setPen(pg.mkPen(None))
        self.played_overlay.setBrush(pg.mkBrush(0, 0, 0, 140))
        self.played_overlay.setZValue(4)
        self.p.addItem(self.played_overlay)
        self.bpm_strip_items: list[tuple[pg.TextItem, float, float, str]] = []
        self.bpm_strip_bg = QtWidgets.QGraphicsRectItem()
        self.bpm_strip_bg.setPen(pg.mkPen(None))
        self.bpm_strip_bg.setBrush(pg.mkBrush(0, 0, 0, 235))
        self.bpm_strip_bg.setZValue(3)
        self.p.addItem(self.bpm_strip_bg)
        self.bpm_strip_boundaries = QtWidgets.QGraphicsPathItem(); self.p.addItem(self.bpm_strip_boundaries)
        self.bpm_strip_boundaries.setPen(pg.mkPen(BPM_LINE[0], width=BPM_LINE[1], cosmetic=True))
        self.bpm_strip_boundaries.setZValue(8)
        self.jump_items: list[tuple[pg.ScatterPlotItem, pg.TextItem]] = []
        self.img_key = SegmentStrip(); self.p.addItem(self.img_key)
        # key segment boundaries and labels (labels only where the segment is wide enough)
        self.key_boundaries = QtWidgets.QGraphicsPathItem(); self.p.addItem(self.key_boundaries)
        self.key_boundaries.setPen(pg.mkPen(BOUNDARY[0], width=BOUNDARY[1], cosmetic=True))
        self.key_boundaries.setZValue(7)
        self.key_labels: list[pg.TextItem] = []
        self._key_rows: list[tuple[int, float, float]] = []

        # Phrase overlay: translucent label band over the lower waveform, on a
        # dark backing so the band reads over the waveform.
        self.phrase_bg = QtWidgets.QGraphicsRectItem()
        self.phrase_bg.setPen(pg.mkPen(None))
        self.phrase_bg.setBrush(pg.mkBrush(0, 0, 0, 140))
        self.phrase_bg.setZValue(5)
        self.phrase_bg.setVisible(False)
        self.p.addItem(self.phrase_bg)
        self.img_phrase = SegmentStrip(); self.p.addItem(self.img_phrase)
        self.img_phrase.setOpacity(PHRASE_OPACITY)
        self.img_phrase.setZValue(6)
        self.phrase_boundaries = QtWidgets.QGraphicsPathItem(); self.p.addItem(self.phrase_boundaries)
        self.phrase_boundaries.setPen(pg.mkPen(BOUNDARY[0], width=BOUNDARY[1], cosmetic=True))
        self.phrase_boundaries.setZValue(7)
        self.phrase_labels: list[pg.TextItem] = []
        self._phrase_visible = True
        self._phrase_band_h = 0.208
        self._phrase_font = QtGui.QFont()
        self._phrase_font.setPointSizeF(7.0)
        self._phrase_font.setBold(True)
        self._bpm_font = QtGui.QFont()
        self._bpm_font.setPointSizeF(8.0)
        self._bpm_font.setBold(True)
        self.cue_point_markers = pg.ScatterPlotItem(
            size=CUE_POINT_SIZE,
            pen=pg.mkPen((255, 40, 40), width=1.0),
            brush=pg.mkBrush(255, 40, 40, 240),
            pxMode=True,
            symbol=_down_triangle_path(),
        )
        self.cue_point_markers.setZValue(25)
        self.p.addItem(self.cue_point_markers)


        self.line_now = pg.InfiniteLine(angle=90, pen=pg.mkPen((255,200,50), width=2)); self.p.addItem(self.line_now)
        self.line_now.setZValue(30)
        # where the marks just changed, blinking over its stretch in its own strip (views.change_flash): all of it, where
        # the main view shows a part or none
        self.change_flash = _LitMarks(self.p)
        self._change_blinker = Blinker(self, self.change_flash.set_lit, BLINK_MS, HOLD_MS)
        self.model.sig_change_made.connect(self._on_change_made)
        self.model.sig_loaded.connect(self._change_blinker.stop)

        self.duration = 0.0
        self.SEGMENT_H = 0.10
        self.BPM_H = 0.55
        self.KEY_H = 0.25
        self.WAVE_H = 1.15
        self.CUE_H = 0.1
        self._wave_levels = (0, 255)
        self._wave_top = self.KEY_H + self.WAVE_H
        self._tempo_segments = None
        self._segment_bottom = -(self.SEGMENT_H + self.BPM_H)
        self._bpm_bottom = -self.BPM_H
        self._key_bottom = 0.0
        self._cue_label_y = 0.95
        self._cue_block_bottom = 0.9
        self._cue_block_height = 0.1
        self._cue_marker_size = JUMP_CUE_SIZE
        self._cue_font = QtGui.QFont()
        self._cue_font.setPointSizeF(8.0)
        self._cue_font.setBold(True)
        self._jump_cues: list[tuple] = []     # (JumpCue, its colour), by point
        self._wave_bottom = self.KEY_H

        self.bus.sig_time_changed.connect(self._on_time)
        self.bus.sig_duration_changed.connect(self._on_duration)
        self.model.sig_beatgrid_changed.connect(self._on_beatgrid_updated)
        self.model.sig_jump_cues_changed.connect(self._on_jumpcue_updated)
        self.model.sig_phrases_changed.connect(self._on_phrases_updated)
        self.bus.sig_phrase_labels_changed.connect(self._on_phrases_updated)
        self.model.sig_cue_points_changed.connect(self._render_cue_points)
        # the edit pages' emphasis (views.base: edit focus)
        self._emphasis = {page: "normal" for page in EDIT_PAGES}
        self.bus.sig_edit_focus_changed.connect(self.apply_edit_focus)
        # the track as heard (bus.sig_played_changed): its BPM and keys shown so where Settings > View says
        self._played = (1.0, 0)
        self.bus.sig_played_changed.connect(self._on_played)

    def _on_change_made(self) -> None:
        """Each change in its own strip: the keys', the phrases', the BPM strip for the beatgrid; a CUE point's or
        JumpCUE's a marker of its own shape at each end."""
        if not current_settings().viewconfig.highlight_changes:
            return
        min_width = OVERVIEW_MIN_PX * max(0.1, self.duration) / max(1, self.canvas.width())
        strips, phrases, bpm, cues, jump_cues = [], [], [], [], []
        for change in self.model.last_changes:
            if change.kind == CUE:
                cues += sorted({change.start, change.end})
            elif change.kind == JUMPCUE:
                jump_cues += sorted({change.start, change.end})
            elif change.kind == BEATGRID:
                bpm.append(band_rect(change.start, change.end, self._segment_bottom, 0.0, min_width))
            elif change.kind == PHRASE:
                phrases += phrase_lit_segments(self.model.phrases, change.start, change.end, min_width)
            else:
                strips.append(band_rect(change.start, change.end, self._key_bottom, self._key_bottom + self.KEY_H, min_width))
        self.change_flash.draw(strips, phrases, (self._wave_bottom, self._phrase_band_h), bpm, cues, self._wave_top - 0.05,
                               jump_cues, self._cue_label_y)
        self._change_blinker.run(BLINKS)

    def _on_played(self, speed: float, semitones: int) -> None:
        self._played = (float(speed), int(semitones))
        self.update_key_strip()
        self._render_tempo_strips(self._tempo_segments)

    def apply_edit_focus(self, focus) -> None:
        states = {page: edit_emphasis(page, focus) for page in EDIT_PAGES}
        if states != self._emphasis:
            self._emphasis = states
            self._apply_emphasis()

    def _apply_emphasis(self) -> None:
        """Each page's visualization as its emphasis says: the BPM strip (beatgrid; not its dark
        backing), the key strip, the phrase band (not its backing), the JumpCUEs and CUE points."""
        e = self._emphasis
        self.bpm_strip_boundaries.setPen(
            pg.mkPen(BPM_LINE[0], width=emphasis_width(e["beatgrid"], BPM_LINE[1]), cosmetic=True))
        for item in (self.bpm_strip_boundaries, *(label for label, *_rest in self.bpm_strip_items)):
            item.setOpacity(emphasis_opacity(e["beatgrid"]))
        self.key_boundaries.setPen(pg.mkPen(BOUNDARY[0], width=emphasis_width(e["key"], BOUNDARY[1]), cosmetic=True))
        for item in (self.img_key, self.key_boundaries, *self.key_labels):
            item.setOpacity(emphasis_opacity(e["key"]))
        self.img_phrase.setOpacity(emphasis_opacity(e["phrase"], PHRASE_OPACITY))
        self.phrase_boundaries.setPen(
            pg.mkPen(BOUNDARY[0], width=emphasis_width(e["phrase"], BOUNDARY[1]), cosmetic=True))
        for item in (self.phrase_boundaries, *self.phrase_labels):
            item.setOpacity(emphasis_opacity(e["phrase"]))
        self.cue_point_markers.setSize(emphasis_size(e["cue"], CUE_POINT_SIZE))
        self.cue_point_markers.setOpacity(emphasis_opacity(e["cue"]))
        for marker, text in self.jump_items:
            marker.setSize(emphasis_size(e["cue"], self._cue_marker_size))
            for item in (marker, text):
                item.setOpacity(emphasis_opacity(e["cue"]))

    def set_data(self) -> None:
        """Initialize overview visuals from the shared model."""
        self.duration = float(self.model.duration_sec or 0.0)
        self._current_time = 0.0
        self._now_px = None
        strip_height = self.SEGMENT_H + self.BPM_H
        total_height = max(1.0, self.KEY_H + self.WAVE_H)
        self.p.setYRange(-strip_height, total_height, padding=0.0)
        self.p.setXRange(0.0, max(0.1, self.duration), padding=0.0)

        self._segment_bottom = -strip_height
        self._bpm_bottom = -self.BPM_H
        self._key_bottom = 0.0
        self.bpm_strip_bg.setRect(QtCore.QRectF(0.0, self._segment_bottom, self.duration, strip_height))
        wave_bottom = self.KEY_H
        wave_top = wave_bottom + self.WAVE_H
        self._wave_bottom = wave_bottom
        self._wave_top = wave_top
        self._cue_block_height = 0.1
        self._cue_block_bottom = wave_top - self._cue_block_height
        self._cue_label_y = self._cue_block_bottom

        self.refresh_waveform()

        self.update_key_strip()
        self._on_jumpcue_updated()
        self._on_beatgrid_updated()
        self._render_phrases()
        self._render_cue_points()
        self._update_played_overlay()

    def refresh_waveform(self) -> None:
        """Draw the overview waveform from the stored overview in the configured style and band ranges (the
        bands are summed from the stored ones: a change of the ranges redraws here, cheaply)."""
        analysis = self.model.analysis
        wave = analysis.wave
        if wave is None or self.duration <= 0:
            self.img_wave.clear()
            self._wave_source = self._wave_wanted = None
            self._wave_held = ()
            return
        cfg = current_settings()
        style = cfg.viewconfig.waveform_style
        ranges, duration, columns = band_ranges(cfg.viewconfig), analysis.duration_sec, _screen_pixel_width()
        phrases = phrase_tint_spans(self.model.phrases) if style == "rgb_phrase" else ()
        source = (id(wave), ranges, style, duration, columns, phrases)
        if self._wave_source is not None and self._wave_source[0] != id(wave):
            self.img_wave.clear()       # another track's: none until this one's is drawn
            self._wave_source = None
        if self._wave_source == source or self._wave_wanted == source:
            self._place_waveform()
            return
        # drawn on a thread (some 20 - 50 ms): this track's waveform before stays until it comes (an edit's colours)
        self._wave_wanted = source
        self._wave_held = (*self._wave_held[:1], wave)
        draw_on_thread(self._wave_answer, source, lambda: render_wave_overview(
            wave, ranges, style, OVERVIEW_WAVE_HEIGHT, duration_sec=duration, columns=columns, phrases=phrases))

    def _on_waveform_drawn(self, source: tuple, image) -> None:
        """A waveform drawn: shown if it is the one asked for last (one for a source before is dropped)."""
        if source != self._wave_wanted:
            return
        self._wave_wanted = None
        if image is None:
            return
        self.img_wave.setImage(image, autoLevels=False, levels=self._wave_levels)
        self._wave_source = source
        self._wave_held = self._wave_held[-1:]
        self._place_waveform()

    def _place_waveform(self) -> None:
        if self._wave_source is not None and self.img_wave.image is not None:
            self.img_wave.setRect(QtCore.QRectF(0.0, self._wave_bottom, self.duration,
                                                self._wave_top - self._wave_bottom))

    def _render_cue_points(self) -> None:
        points = self.model.cue_points
        if not points:
            self.cue_point_markers.setData([], [])
            return
        times = [float(point.time_sec) for point in points]
        colors = [get_cue_point_color(int(point.color_idx or 0)) for point in points]
        y = self._wave_top - 0.05
        self.cue_point_markers.setData(
            times, [y] * len(times),
            brush=[pg.mkBrush(*c, 240) for c in colors],
            pen=[pg.mkPen(c, width=1.0) for c in colors],
            size=emphasis_size(self._emphasis["cue"], CUE_POINT_SIZE),
        )
    
    def _on_jumpcue_updated(self) -> None:
        self._jump_cues = jump_cue_colors(self.model.jump_cues)
        self._render_jump_cues(self._jump_cues)

    def update_key_strip(self) -> None:
        """Draw the key strip from the current key segments (rendered just in time)."""
        key_segments = (transposed(self.model.key_segments, shown_played(self._played)[1])
                        if self.duration > 0 else None)
        self.img_key.set_segments(key_strip_segments(key_segments), self._key_bottom, self.KEY_H)
        self._key_rows = key_segment_rows(key_segments)
        edges = [t for _idx, start, end in self._key_rows for t in (start, end)]
        self.key_boundaries.setPath(
            self._phrase_boundary_path(edges, self._key_bottom, self._key_bottom + self.KEY_H)
        )
        while len(self.key_labels) < len(self._key_rows):
            lbl = pg.TextItem("", anchor=(0.5, 0.5))
            lbl.setFont(self._phrase_font)
            lbl.setZValue(17)
            self.p.addItem(lbl)
            self.key_labels.append(lbl)
        label_y = self._key_bottom + self.KEY_H * 0.5
        for i, lbl in enumerate(self.key_labels):
            if i < len(self._key_rows):
                idx, start, end = self._key_rows[i]
                lbl.setText(key_segment_label(idx))
                lbl.setColor(key_label_text_color(idx))
                lbl.setPos((start + end) * 0.5, label_y)
            else:
                lbl.setText("")
        self._refresh_key_label_visibility()
        self._apply_emphasis()

    def _refresh_key_label_visibility(self) -> None:
        """Overview only: a key label shows when its segment is wider than the label."""
        duration = max(float(self.duration), 1e-6)
        view_w = max(float(self.canvas.width()), 1.0)
        for i, lbl in enumerate(self.key_labels):
            if i >= len(self._key_rows):
                lbl.setVisible(False)
                continue
            _idx, start, end = self._key_rows[i]
            seg_px = (end - start) / duration * view_w
            lbl.setVisible(seg_px >= lbl.boundingRect().width() + 8.0)

    # events
    def _on_time(self, t: float):
        self._current_time = float(np.clip(t, 0.0, max(self.duration, 0.0)))
        # The whole track spans the widget, so the playhead moves about one pixel
        # per duration / width seconds; skip frames where it stays on its pixel.
        now_px = self._time_to_device_px(self._current_time)
        if now_px is not None and now_px == self._now_px:
            return
        self._now_px = now_px
        self.line_now.setPos(self._current_time)
        self._update_played_overlay()

    def _time_to_device_px(self, t: float) -> int | None:
        vb = self.p.getViewBox()
        if vb is None or self.duration <= 0.0:
            return None
        point = vb.mapViewToDevice(QtCore.QPointF(t, 0.0))
        if point is None:
            return None
        return int(round(point.x() * float(self.devicePixelRatioF())))

    def _on_duration(self, d: float):
        self.duration = float(d)
        self._now_px = None
        self.p.setXRange(0.0, max(0.1, self.duration), padding=0.0)
        self.bpm_strip_bg.setRect(
            QtCore.QRectF(0.0, self._segment_bottom, self.duration, self.SEGMENT_H + self.BPM_H)
        )
        self._update_played_overlay()

    def _render_jump_cues(self, cues: list[tuple]):
        # Cull to cues intersecting current view
        try:
            view_min, view_max = self.p.viewRange()[0]
        except Exception:
            view_min, view_max = -float("inf"), float("inf")

        # the jump point only (the start/end range is not shown)
        data: list[tuple[float, tuple[int, int, int], str]] = []
        for cue, color in cues:
            label = str(cue.label).strip()
            if not label:
                continue
            j_pnt = float(cue.point)
            if j_pnt < view_min - 0.1 or j_pnt > view_max + 0.1:
                continue
            data.append((j_pnt, color, label))

        if not data:
            for marker, text in self.jump_items:
                marker.setVisible(False)
                text.setVisible(False)
            return

        while len(self.jump_items) < len(data):
            marker = pg.ScatterPlotItem(symbol="s", size=0.0)
            text = pg.TextItem("", color="k", anchor=(0.5, 0.5))
            text.setFont(self._cue_font)
            marker.setZValue(19)
            text.setZValue(20)
            self.p.addItem(marker)
            self.p.addItem(text)
            self.jump_items.append((marker, text))

        for idx, (x_point, color, label) in enumerate(data):
            marker, text = self.jump_items[idx]
            marker.setData([x_point], [self._cue_label_y])
            marker.setBrush(pg.mkBrush(color[0], color[1], color[2], 255))
            marker.setPen(pg.mkPen(color=(color[0], color[1], color[2], 100), width=0.6))
            marker.setSize(self._cue_marker_size)

            text.setText(label)
            text.setPos(x_point, self._cue_label_y)
            text.setFont(self._cue_font)

            marker.setVisible(True)
            text.setVisible(True)

        for idx in range(len(data), len(self.jump_items)):
            marker, text = self.jump_items[idx]
            marker.setVisible(False)
            text.setVisible(False)
        self._apply_emphasis()

    def _on_beatgrid_updated(self) -> None:
        self._tempo_segments = self.model.tempo_segments
        self._render_tempo_strips(self._tempo_segments)

    def _render_tempo_strips(self, tempo_segments) -> None:
        self._clear_tempo_strip_items()
        arr = self._normalize_tempo_segments(scaled_tempo_segments(tempo_segments, shown_played(self._played)[0]))
        self.bpm_strip_bg.setRect(
            QtCore.QRectF(0.0, self._segment_bottom, self.duration, self.SEGMENT_H + self.BPM_H)
        )
        if arr.size == 0:
            return

        total = max(self.duration, 0.0)
        if total <= 0.0:
            return

        clipped = []
        for seg in arr:
            start = float(seg[0])
            end = float(seg[1])
            bpm = float(seg[2])
            if not (np.isfinite(start) and np.isfinite(end) and np.isfinite(bpm)):
                continue
            start = float(np.clip(start, 0.0, total))
            end = float(np.clip(end, 0.0, total))
            if end - start <= 1e-3:
                continue
            clipped.append((start, end, self._segment_label(bpm, float(seg[3]))))
        if not clipped:
            return

        self._render_combined_tempo_strip(
            clipped,
            self._merge_bpm_display_segments(clipped),
        )

    def _clear_tempo_strip_items(self) -> None:
        for label, _start, _end, _text in self.bpm_strip_items:
            try:
                self.p.removeItem(label)
            except Exception:
                pass
        self.bpm_strip_items.clear()
        self.bpm_strip_boundaries.setPath(QtGui.QPainterPath())

    @staticmethod
    def _normalize_tempo_segments(tempo_segments) -> np.ndarray:
        """(N, 4) rows [start, end, bpm, bpm_end] (bpm_end = bpm for a steady segment)."""
        if tempo_segments is None:
            return np.empty((0, 4), dtype=float)
        try:
            arr = np.asarray(tempo_segments, dtype=float)
        except Exception:
            return np.empty((0, 4), dtype=float)
        if arr.ndim == 1:
            cols = 6 if arr.size % 6 == 0 else 5 if arr.size % 5 == 0 else 4 if arr.size % 4 == 0 else 3 if arr.size % 3 == 0 else 0
            if cols == 0:
                return np.empty((0, 4), dtype=float)
            arr = arr.reshape((-1, cols))
        if arr.ndim != 2 or arr.shape[1] < 3:
            return np.empty((0, 4), dtype=float)
        out = np.empty((arr.shape[0], 4), dtype=float)
        out[:, :3] = arr[:, :3]
        out[:, 3] = [segment_end_bpm(row) for row in arr] if arr.shape[1] > 5 else arr[:, 2]
        return out

    @staticmethod
    def _format_bpm_label(bpm: float) -> str:
        rounded = round(float(bpm))
        if abs(float(bpm) - rounded) <= 0.05:
            return str(int(rounded))
        return f"{float(bpm):.1f}"

    @classmethod
    def _segment_label(cls, bpm: float, end_bpm: float) -> str:
        """The BPM, or ``start→end`` for a tempo ramp."""
        start_text = cls._format_bpm_label(bpm)
        if not np.isfinite(end_bpm) or abs(float(end_bpm) - float(bpm)) <= 1e-6:
            return start_text
        end_text = cls._format_bpm_label(end_bpm)
        return start_text if end_text == start_text else f"{start_text}\u2192{end_text}"

    def _merge_bpm_display_segments(self, segments: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
        merged: list[tuple[float, float, str]] = []
        for start, end, label in segments:
            if merged and merged[-1][2] == label and abs(start - merged[-1][1]) <= 1e-3:
                prev_start, _prev_end, prev_label = merged[-1]
                merged[-1] = (prev_start, end, prev_label)
            else:
                merged.append((start, end, label))
        return merged

    def _render_combined_tempo_strip(
        self,
        segments: list[tuple[float, float, str]],
        bpm_segments: list[tuple[float, float, str]],
    ) -> None:
        strip_h = self.SEGMENT_H + self.BPM_H
        line_y = self._segment_bottom + strip_h * 0.34
        tick_top = self._segment_bottom + strip_h * 0.98
        tick_bottom = self._segment_bottom + strip_h * 0.02
        label_y = self._segment_bottom + strip_h * 0.73

        self.bpm_strip_boundaries.setPath(
            self._combined_tempo_line_path(segments, line_y, tick_top, tick_bottom)
        )

        label_pad = max(float(self.duration), 1.0) * 0.003
        for start, end, label_text in bpm_segments:
            label_x = min(end, start + label_pad)
            label = pg.TextItem(label_text, color=(245, 245, 245), anchor=(0.0, 0.5))
            label.setFont(self._bpm_font)
            label.setZValue(10)
            label.setPos(label_x, label_y)
            label.setVisible(self._strip_label_fits(start, end, label_text))
            self.p.addItem(label)
            self.bpm_strip_items.append((label, start, end, label_text))
        self._apply_emphasis()

    def _combined_tempo_line_path(
        self,
        segments: list[tuple[float, float, str]],
        y: float,
        tick_top: float,
        tick_bottom: float,
    ) -> QtGui.QPainterPath:
        path = QtGui.QPainterPath()
        if not segments:
            return path

        for start, end, _label in segments:
            if end <= start:
                continue
            path.moveTo(float(start), float(y))
            path.lineTo(float(end), float(y))

        first_start = float(segments[0][0])
        last_end = float(segments[-1][1])
        self._add_tempo_tick(path, first_start, tick_top, tick_bottom)
        for idx in range(1, len(segments)):
            prev_start, prev_end, prev_label = segments[idx - 1]
            start, end, label = segments[idx]
            if abs(float(start) - float(prev_end)) > 1e-3:
                self._add_tempo_tick(path, float(prev_end), tick_top, tick_bottom)
                self._add_tempo_tick(path, float(start), tick_top, tick_bottom)
                continue
            if prev_label == label:
                self._add_tempo_tick(path, float(start), y, tick_bottom)
            else:
                self._add_tempo_tick(path, float(start), tick_top, tick_bottom)
        self._add_tempo_tick(path, last_end, tick_top, tick_bottom)
        return path

    @staticmethod
    def _add_tempo_tick(path: QtGui.QPainterPath, x: float, y0: float, y1: float) -> None:
        path.moveTo(float(x), float(y0))
        path.lineTo(float(x), float(y1))

    def _strip_label_fits(self, start: float, end: float, label: str) -> bool:
        duration = max(float(self.duration), 1e-6)
        view_w = max(float(self.canvas.width()), 1.0)
        px_w = (float(end) - float(start)) / duration * view_w
        return px_w >= max(28.0, 8.0 * len(label))

    def set_phrase_visible(self, visible: bool) -> None:
        self._phrase_visible = bool(visible)
        self._render_phrases()

    def _on_phrases_updated(self) -> None:
        if current_settings().viewconfig.waveform_style == "rgb_phrase":
            self._phrase_settle.start()   # the phrases are its colours' hue ranges
        self._render_phrases()
        self._render_cue_points()

    def _render_phrases(self) -> None:
        phrases = self.model.phrases if self._phrase_visible else []
        numbered = abbreviate_phrase_labels(phrases)
        band_bottom = self._wave_bottom
        band_h = self._phrase_band_h
        segments = phrase_strip_segments(phrases) if (self._phrase_visible and self.duration > 0) else []
        self.img_phrase.set_segments(segments, band_bottom, band_h)
        if not segments:
            self.phrase_bg.setVisible(False)
        else:
            self.phrase_bg.setRect(QtCore.QRectF(0.0, band_bottom, self.duration, band_h))
            self.phrase_bg.setVisible(True)

        # Thin boundary lines at every segment edge, within the band only.
        edges: list[float] = []
        for seg in phrases:
            edges.append(float(seg.start))
            edges.append(float(seg.end))
        self.phrase_boundaries.setPath(self._phrase_boundary_path(edges, band_bottom, band_bottom + band_h))

        while len(self.phrase_labels) < len(phrases):
            lbl = pg.TextItem("", color=(255, 255, 255), anchor=(0.5, 0.5))
            lbl.setFont(self._phrase_font)
            lbl.setZValue(17)
            self.p.addItem(lbl)
            self.phrase_labels.append(lbl)
        label_y = band_bottom + band_h * 0.5
        for idx, lbl in enumerate(self.phrase_labels):
            if idx < len(phrases):
                seg = phrases[idx]
                center = (float(seg.start) + float(seg.end)) * 0.5
                lbl.setText(numbered[idx] if idx < len(numbered) else "")
                lbl.setPos(center, label_y)
                lbl.setVisible(True)
            else:
                lbl.setVisible(False)
        self._apply_emphasis()

    @staticmethod
    def _phrase_boundary_path(xs, y0: float, y1: float) -> QtGui.QPainterPath:
        xs = np.asarray(sorted(set(float(x) for x in xs)), dtype=float)
        if xs.size == 0:
            return QtGui.QPainterPath()
        x = np.repeat(xs, 3)
        y = np.empty(xs.size * 3, dtype=float)
        y[0::3] = y0
        y[1::3] = y1
        y[2::3] = np.nan
        x[2::3] = np.nan
        return pg.arrayToQPath(x, y, connect="finite")

    def _update_played_overlay(self) -> None:
        if self.played_overlay is None:
            return
        width = float(np.clip(self._current_time, 0.0, max(self.duration, 0.0)))
        bottom = self._segment_bottom
        top = max(bottom, self._wave_top)
        height = top - bottom
        self.played_overlay.setRect(QtCore.QRectF(0.0, bottom, width, height))
        self.played_overlay.setVisible(width > 0.0 and height > 0.0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._now_px = None
        QtCore.QTimer.singleShot(0, self._refresh_bpm_label_visibility)
        QtCore.QTimer.singleShot(0, self._refresh_key_label_visibility)

    def _refresh_bpm_label_visibility(self) -> None:
        for label, start, end, label_text in self.bpm_strip_items:
            if not label_text:
                label.setVisible(False)
                continue
            label.setVisible(self._strip_label_fits(start, end, label_text))

    # seeking by click/drag