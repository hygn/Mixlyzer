import dataclasses
import os
import subprocess
import sys
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from core.workflows.event_bus import EventBus  # noqa: E402
from core.track.model import DataModel  # noqa: E402
from views.timeline import TimelineCoordinator  # noqa: E402
from views import waveform  # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
STYLE = waveform._WaveStyle(bands=((20.0, 200.0), (200.0, 2000.0), (2000.0, 20000.0)), filter_order=4,
                            frame_ms=2.0, waveform_style="rgb", band_ref=None)


class _Pool:
    """Records the chunks started instead of rendering them."""

    def __init__(self, started=None):
        self.started = [] if started is None else started

    def start(self, job):
        self.started.append(job.chunk_index)

    def clear(self):
        pass


def specs(chunks, generation=0):
    return [waveform._ChunkSpec(chunk_index=i, pcm=None, sample_rate=1, loudness_lufs=None, peak=None, style=STYLE,
                                height=16, generation=generation)
            for i in chunks]


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.worker = waveform._WaveformRenderWorker()
        self.worker.pool = _Pool()
        self.worker.extra_pool = _Pool()
        self.both = _Pool(self.worker.pool.started)   # the extra pool's starts also in the order of all
        self.worker.extra_pool.start = lambda job: (self.both.start(job), self.extra.append(job.chunk_index))
        self.extra = []

    def spawn(self, times):
        for _ in range(times):
            self.worker._spawn_next()
        return self.worker.pool.started

    def finish(self, chunk):
        self.worker._on_job_finished(0, waveform._WaveRenderResult(image=None, chunk_index=chunk, start_sec=0.0,
                                                                   end_sec=1.0, style=STYLE))

    def test_the_playhead_first_then_ahead_before_behind(self):
        self.worker.enqueue(specs(range(21)), 10)
        self.assertEqual(self.spawn(4), [10, 11, 9, 12])

    def test_a_request_at_the_playhead_overtakes_older_ones(self):
        self.worker.enqueue(specs(range(10)), 2)
        self.spawn(1)
        self.worker.enqueue(specs(range(50, 60)), 55)                # a seek: the old requests still pending
        self.assertEqual(self.spawn(2), [2, 55, 56])
        self.worker.set_playhead(5)                                  # the playhead alone moving reorders them
        self.assertEqual(self.spawn(1)[-1], 5)

    def test_slots_bound_the_jobs_running_and_refill_at_once(self):
        self.worker.enqueue(specs(range(10)), 0)
        self.assertEqual(len(self.spawn(6)), waveform.RENDER_BATCH_SIZE)
        self.finish(0)
        self.assertEqual(self.spawn(1)[-1], 4)                       # no wait for the whole batch

    def test_rendered_and_forgotten(self):
        self.worker.enqueue(specs([3]), 3)
        self.spawn(1)
        self.finish(3)
        self.worker.enqueue(specs([3, 4]), 3)                        # rendered: not again
        self.worker.forget([(STYLE, 4)])                             # dropped while pending
        self.assertEqual(self.spawn(3), [3])
        self.worker.forget([(STYLE, 3)])                             # the image dropped: asked again, rendered
        self.worker.enqueue(specs([3]), 3)
        self.assertEqual(self.spawn(1), [3, 3])


    def test_resuming_starts_its_chunk_at_once_and_drops_the_scrub_requests(self):
        self.worker.enqueue(specs(range(20)), 5)                     # requests made while scrubbing
        self.spawn(4)                                                # every slot busy
        self.worker.resume(specs(range(100, 110)), 104)              # let go at chunk 104
        self.assertEqual(self.extra, [104])                          # started now, on a thread of its own
        self.assertEqual(self.spawn(1)[-1], 104)                     # the slots still full: nothing more
        self.finish(5)
        self.assertEqual(self.spawn(1)[-1], 104)                     # the extra thread counts: 4 still run
        self.finish(104)
        self.assertEqual(self.spawn(1)[-1], 105)                     # then the view there, not the scrub's
        self.assertFalse({k[1] for k in self.worker._pending} & set(range(20)))

    def test_resuming_with_a_free_slot_uses_it(self):
        self.worker.resume(specs(range(100, 110)), 104)
        self.assertEqual((self.worker.pool.started, self.extra), ([104], []))

    def test_a_job_of_the_audio_before_leaves_its_chunk_to_the_new_audio(self):
        """A job still running when other audio comes (another track of the same style: neither analyzed yet) ends
        unheard: its chunk neither shown nor taken as rendered, so the new audio's is rendered."""
        shown = []
        self.worker.chunk_ready.connect(lambda chunk, _payload: shown.append(chunk))
        self.worker.enqueue(specs([3]), 3)
        self.spawn(1)                                                # running
        self.worker.new_audio(1)                                     # other audio
        self.finish(3)                                               # the job ends: the audio before's
        self.worker.enqueue(specs([3], generation=1), 3)
        self.assertEqual((self.spawn(1), shown), ([3, 3], []))


class BandFilterTests(unittest.TestCase):
    def test_the_cached_design_filters(self):
        # a filter failure is swallowed (the audio returned as it is): every band alike, the waveform white
        from scipy.signal import butter, sosfiltfilt
        y = np.random.default_rng(0).standard_normal(48000)
        for _ in range(2):   # designed, then from the cache
            got = waveform._band_filter(y, 48000, 20.0, 200.0, 4)
            np.testing.assert_allclose(got, sosfiltfilt(butter(4, [20 / 24000, 200 / 24000], btype="band",
                                                               output="sos"), y))


class EnvelopeHeightTests(unittest.TestCase):
    """The RGB detail waveform's heights times the energy envelope over the peaks' mean (shape_by_envelope)."""

    def test_an_onset_stands_over_a_steady_level(self):
        # a loud steady wave whose envelope is low, then a hit whose envelope is high: the hit drawn higher than the
        # steady part, though their raw peaks are alike
        from views.render.wave import shape_by_envelope
        peaks = np.full(200, 0.8)
        env = np.where(np.arange(200) < 100, 0.2, 0.9)
        mins, maxs = shape_by_envelope(-peaks, peaks, env, window=13)
        self.assertLess(maxs[50], 0.3)
        self.assertGreater(maxs[150], 0.7)
        np.testing.assert_allclose(mins, -maxs)

    def test_a_frame_keeps_its_shape_within_the_window(self):
        # within the window the frames keep their own peaks' differences and each its asymmetry
        from views.render.wave import shape_by_envelope
        maxs = np.array([0.2, 0.6, 0.2, 0.6, 0.2])
        mins = -0.5 * maxs
        lo, hi = shape_by_envelope(mins, maxs, np.full(5, 0.4), window=5)
        self.assertGreater(hi[1], hi[0])
        np.testing.assert_allclose(lo, -0.5 * hi)

    def test_heights_pressed_softly_never_past_the_edge(self):
        from views.render.wave import RGB_DETAIL_KNEE, shape_by_envelope
        peaks = np.full(50, 0.5)
        _, maxs = shape_by_envelope(-peaks, peaks, np.linspace(0.1, 3.0, 50), window=1)
        self.assertTrue((maxs < 1.0).all())
        self.assertTrue((np.diff(maxs) > 0).all())    # pressed, never cut flat
        _, low = shape_by_envelope(np.array([-0.5]), np.array([0.5]), np.array([0.5]), window=1)
        self.assertAlmostEqual(float(low[0]), 0.5)    # under the knee as it is
        self.assertLess(0.5, RGB_DETAIL_KNEE)


class DetailScaleTests(unittest.TestCase):
    """The detail waveform's scale from the overview and the envelope as heard."""

    def test_envelope_through_smoothstep(self):
        # below the middle as it is, above it steeper (the envelope at most 1)
        from views.render.wave import RGB_DETAIL_HIT_SLOPE, detail_envelope
        got = detail_envelope(np.array([0.2, 0.5, 0.8, 1.0, 1.5]))
        top = 0.5 + RGB_DETAIL_HIT_SLOPE * 0.5
        np.testing.assert_allclose(got, [0.2, 0.5, 0.5 + RGB_DETAIL_HIT_SLOPE * 0.3, top, top])

    def test_band_ref_from_the_overview_with_the_ranges_as_set(self):
        from analyzer.audio.wave_overview import WaveOverview
        from views.render.wave import DETAIL_BAND_REF_SCALE, _band_rms, detail_band_ref
        bands = np.zeros((64, 12), np.uint8)
        bands[10, 1] = 255            # one loud low column (band 1: about 35 - 63 Hz)
        wave = WaveOverview(np.zeros((0, 2), np.int8), np.ones(1, np.float32), bands, np.full(12, 4.0, np.float32))
        low = ((20.0, 200.0), (200.0, 2000.0), (2000.0, 20000.0))
        self.assertAlmostEqual(detail_band_ref(wave, low), float(_band_rms(wave, low).max()) * DETAIL_BAND_REF_SCALE)
        # the low range moved off that band: its sound out of every range, no scale (taken at once, no reanalysis)
        self.assertIsNone(detail_band_ref(wave, ((100.0, 200.0), (200.0, 2000.0), (2000.0, 20000.0))))
        self.assertIsNone(detail_band_ref(None, low))


class LoudnessScaleTests(unittest.TestCase):
    def test_size_by_loudness_with_a_floor(self):
        # full at the reference and louder, half every 10 dB under it as heard, never under the floor; none: full
        from views.render.wave import LOUDNESS_SCALE_FLOOR, LOUDNESS_SCALE_REF_LUFS, loudness_scale
        self.assertEqual(loudness_scale(LOUDNESS_SCALE_REF_LUFS + 3.0), 1.0)
        self.assertAlmostEqual(loudness_scale(LOUDNESS_SCALE_REF_LUFS - 10.0), max(0.5, LOUDNESS_SCALE_FLOOR))
        self.assertGreater(loudness_scale(-7.0), loudness_scale(-9.0))
        self.assertEqual(loudness_scale(-40.0), LOUDNESS_SCALE_FLOOR)
        self.assertEqual(loudness_scale(None), 1.0)
        self.assertEqual(loudness_scale(float("nan")), 1.0)

    def test_the_setting_off_draws_every_track_alike(self):
        # a quiet track's RGB waveform lower with the heights following its loudness; off, as high as a loud one's
        t = np.arange(48000) / 48000.0
        pcm = (0.5 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)

        def lit_rows(lufs, follow):
            style = dataclasses.replace(STYLE, band_ref=0.2, loudness_height=follow)
            image = waveform.render_columns(pcm, 48000, 0, 200, lufs, None, style, height=waveform.RENDER_HEIGHT)
            return int((image.max(axis=2) > 40).any(axis=0).sum())

        self.assertLess(lit_rows(-25.0, True), lit_rows(-5.0, True))
        self.assertEqual(lit_rows(-25.0, False), lit_rows(-5.0, True))


class CenterLineTests(unittest.TestCase):
    """The centre line by the audio's loudness: white under silence, none in loud audio even where a close view's
    fine frames leave the centre row dark (between a wave's crests) or a frame within one pixel off the centre."""

    def center_row(self, pcm, frame_ms=0.5):
        style = dataclasses.replace(STYLE, frame_ms=frame_ms)
        hop = waveform.FRAMES_PER_COLUMN * style.frame_hop(48000)
        image = waveform.render_columns(pcm, 48000, 10, 10 + 48000 // hop // 2, None, None, style,
                                        height=waveform.RENDER_HEIGHT)
        return image[:, waveform.RENDER_HEIGHT // 2, :].astype(int)

    def test_none_in_loud_audio(self):
        t = np.arange(48000) / 48000.0
        for hz in (60.0, 110.0):
            row = self.center_row((0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32))
            white = (row.min(axis=1) > 200)
            self.assertFalse(white.any(), f"{hz} Hz: {white.sum()} white pixels on the centre row")

    def test_white_under_silence(self):
        row = self.center_row(np.zeros(48000, np.float32))
        self.assertTrue((row.min(axis=1) > 200).all())


class EvictionTests(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()
        self.model = DataModel()
        self.model.set_decoded_duration(300.0)
        self.tl = TimelineCoordinator(self.bus)
        self.view = waveform.WaveformView(self.bus, self.model, self.tl)
        self.view.duration = 300.0
        self.view.attach(pg.PlotItem())
        with mock.patch.object(waveform._WaveStyle, "from_config", return_value=STYLE):
            self.view._allocate_canvas(force=True)
        self.layer = self.view._layer
        self.forgotten = []
        self.view._sig_forget.connect(self.forgotten.extend)

    def tearDown(self):
        self.view.detach()

    def render(self, chunks, shown):
        for i in chunks:
            self.layer.items[i] = self.view._make_chunk_item()
            self.layer.spans[i] = (float(i), float(i + 1))
            self.layer.shown[i] = shown

    def test_far_chunks_dropped_but_the_recently_shown(self):
        self.render(range(0, 10), shown=1)       # shown long ago
        self.render(range(10, 20), shown=5)      # shown a moment ago
        self.render(range(20, 30), shown=0)      # rendered, never shown
        self.render(range(190, 211), shown=3)    # around the playhead
        self.layer.submitted.update({40, 41})    # requested, not rendered yet
        # the long views' frame (2 ms): widest 24 s, so 15 chunks kept near and 15 far shown recently
        with mock.patch.object(waveform, "RENDER_KEEP_VIEWS", 15.0 / 24.0):
            self.view._evict_far_chunks(200)
        kept = {i for i, item in enumerate(self.layer.items) if item is not None}
        self.assertTrue(set(range(190, 211)) <= kept)
        self.assertTrue(set(range(10, 20)) <= kept)
        self.assertEqual(len(kept & set(range(0, 10))), 5)           # the cap: 15 chunks of the far ones
        self.assertFalse(kept & set(range(20, 30)))                  # never shown: not recently used
        self.assertFalse(self.layer.submitted & {40, 41})
        self.assertEqual({i for _, i in self.forgotten}, (set(range(30)) - kept) | {40, 41})

    def layer_of(self, style):
        n = len(self.layer.items)
        return self.view._layers.setdefault(
            style, waveform._ChunkLayer(style=style, items=[None] * n, spans=[None] * n, shown=[0] * n))

    def test_the_close_views_layer_kept_shorter(self):
        # the close views' frame (0.5 ms by default): widest 3 s, 7.5 s kept near (8 chunks), as many far
        close = dataclasses.replace(STYLE, frame_ms=0.5)
        layer = self.layer_of(close)
        for i in (*range(150, 251), *range(0, 20)):
            layer.items[i] = self.view._make_chunk_item()
            layer.shown[i] = 10 if i < 20 else 1        # 0 - 20 s shown a moment ago, the rest long ago
        self.render(range(140, 261), shown=3)                         # the long layer: 60 s each side kept
        self.view._evict_far_chunks(200)
        kept = {i for i, item in enumerate(layer.items) if item is not None}
        self.assertEqual(kept & set(range(150, 251)), set(range(192, 209)))
        self.assertEqual(len(kept & set(range(0, 20))), 8)           # far, the most recently shown
        self.assertTrue(all(self.layer.items[i] is not None for i in range(140, 261)))
        # a frame no view width draws any more: only what is near the playhead
        stale = dataclasses.replace(STYLE, frame_ms=7.0)
        old = self.layer_of(stale)
        for i in (198, 200, 230):
            old.items[i] = self.view._make_chunk_item()
            old.shown[i] = 9
        self.view._evict_far_chunks(200)
        self.assertEqual({i for i, item in enumerate(old.items) if item is not None}, {200})

    def test_shown_chunks_are_stamped(self):
        self.render(range(0, 300), shown=0)
        self.view._set_rect(force=True)
        self.assertGreater(self.layer.shown[0], 0)                   # in the view at the start
        self.assertEqual(self.layer.shown[250], 0)

    def test_scrub_end_resumes_there(self):
        self.model.predecoded_pcm, self.model.predecoded_rate = np.zeros((300 * 100, 1), np.float32), 100
        self.render(range(0, 20), shown=4)
        self.layer.submitted.update({30, 31})                        # asked for while scrubbing
        sent = []
        self.view._sig_resume.connect(lambda specs_, chunk: sent.append(([s.chunk_index for s in specs_], chunk)))
        with mock.patch.object(waveform._WaveStyle, "from_config", return_value=STYLE):
            self.bus.sig_scrub_end.emit(150.5)
        chunks, chunk = sent[-1]
        self.assertEqual(chunk, 150)
        self.assertIn(150, chunks)                                   # the view at 150 s, its chunk with it
        self.assertFalse(self.layer.submitted & {30, 31})            # the worker drops them: asked again later
        self.assertTrue(all(self.layer.items[i] is not None for i in range(20)))   # kept: shown recently

    def test_a_chunk_of_the_audio_before_is_not_drawn_over_the_new(self):
        """Other audio of the same style (two tracks not analyzed yet): a chunk rendered from the audio before, sent
        before the worker heard of the new, is dropped, and the new audio's is asked for."""
        self.model.predecoded_pcm, self.model.predecoded_rate = np.zeros((300 * 100, 1), np.float32), 100
        sent = []
        self.view._sig_enqueue.connect(lambda specs_, _chunk: sent.extend(specs_))
        with mock.patch.object(waveform._WaveStyle, "from_config", return_value=STYLE):
            self.view._evaluate_render_targets()
            before = next(s for s in sent if s.chunk_index == 0)
            self.model.predecoded_pcm = np.ones((300 * 100, 1), np.float32)    # the next track's audio
            self.view._on_model_updated()
        image = np.zeros((10, waveform.RENDER_HEIGHT, 3), np.uint8)
        self.view._on_chunk_ready(0, waveform._WaveRenderResult(
            image=image, chunk_index=0, start_sec=0.0, end_sec=1.0, style=STYLE, generation=before.generation))
        self.assertIsNone(self.view._layer.items[0])
        self.assertTrue(any(s.chunk_index == 0 and s.pcm is self.model.predecoded_pcm for s in sent))

    def test_a_jump_of_the_playhead_resumes_there(self):
        """The playhead jumped (a seek, a CALL, a JumpCUE: past the next chunk) is played on from as a scrub let go;
        playing on into the next chunk, or dragged, only followed."""
        self.model.predecoded_pcm, self.model.predecoded_rate = np.zeros((300 * 100, 1), np.float32), 100
        resumed, followed = [], []
        self.view._sig_resume.connect(lambda _specs, chunk: resumed.append(chunk))
        self.view._sig_playhead.connect(followed.append)

        def at(t):
            self.tl.current_time = t
            with mock.patch.object(waveform._WaveStyle, "from_config", return_value=STYLE):
                self.view._follow_playhead()
        at(10.2)
        at(11.1)                       # played on into the next chunk
        self.assertEqual((resumed, followed), ([], [10, 11]))
        at(150.5)                      # jumped
        self.assertEqual(resumed, [150])
        at(151.2)
        self.assertEqual(followed[-1], 151)
        self.bus.sig_scrub_begin.emit()
        at(40.0)                       # dragged there: followed, resumed when let go
        self.assertEqual((resumed, followed[-1]), ([150], 40))
        with mock.patch.object(waveform._WaveStyle, "from_config", return_value=STYLE):
            self.bus.sig_scrub_end.emit(40.0)
        self.assertEqual(resumed, [150, 40])

    def test_a_drag_or_a_travel_of_the_playhead_resumes_where_it_stops(self):
        """The main plot dragged is a scrub as the overview's; the playhead jumping frame after frame (a controller's
        jog search) is rendered once where it stops, not at every frame."""
        self.model.predecoded_pcm, self.model.predecoded_rate = np.zeros((300 * 100, 1), np.float32), 100
        resumed = []
        self.view._sig_resume.connect(lambda _specs, chunk: resumed.append(chunk))

        def at(t):
            self.tl.current_time = t
            with mock.patch.object(waveform._WaveStyle, "from_config", return_value=STYLE):
                self.view._follow_playhead()
        at(10.2)
        self.bus.sig_scratch_begin.emit(0.01)
        for t in (20.0, 35.0, 50.0):    # flicked: seconds a frame
            at(t)
        self.assertEqual(resumed, [])
        with mock.patch.object(waveform._WaveStyle, "from_config", return_value=STYLE):
            self.bus.sig_scratch_end.emit(50.0)
        self.assertEqual(resumed, [50])
        for t in (60.0, 70.0, 80.0, 90.0):   # searched
            at(t)
        self.assertEqual(resumed, [50, 60])     # its first jump, as a seek's
        at(90.4)                                # stopped there
        self.assertEqual(resumed, [50, 60, 90])
        at(91.1)
        self.assertEqual(resumed, [50, 60, 90])


class PhraseColourTests(unittest.TestCase):
    """RGB Phrase: the phrases are the colours' hue ranges, drawn again once the edits pause; a chunk an edit changed
    stays shown as it was until its own image comes (no hole in the view)."""

    def setUp(self):
        from core.settings.config import default_cfg
        from core.marks.phrases import phrase_tint_spans
        self.bus = EventBus()
        self.model = DataModel()
        self.model.set_decoded_duration(300.0)
        self.model.predecoded_pcm, self.model.predecoded_rate = np.zeros((300 * 100, 1), np.float32), 100
        self.tl = TimelineCoordinator(self.bus)
        cfg = default_cfg()
        cfg.viewconfig.waveform_style = "rgb_phrase"
        for patcher in (mock.patch.object(waveform, "current_settings", return_value=cfg),
                        mock.patch.object(waveform._WaveStyle, "from_config", side_effect=lambda _w, _s, phrases=(): (
                            dataclasses.replace(STYLE, waveform_style="rgb_phrase",
                                                phrases=phrase_tint_spans(phrases))))):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.view = waveform.WaveformView(self.bus, self.model, self.tl)
        self.view.duration = 300.0
        self.view.attach(pg.PlotItem())
        self.addCleanup(self.view.detach)
        self.view._allocate_canvas(force=True)

    def phrases(self, boundary):
        from analyzer.music.marks import Phrase
        self.model.set_phrases([Phrase(0.0, boundary, "INTRO"), Phrase(boundary, 300.0, "VERSE")])

    def test_an_edited_chunk_stays_shown_until_its_own_comes(self):
        self.phrases(100.0)
        self.view._draw_phrase_colours()
        layer = self.view._layer
        for i in (99, 100, 150):
            layer.items[i] = self.view._make_chunk_item()
            layer.spans[i] = (float(i), float(i + 1))
        items = list(layer.items)
        self.phrases(101.0)                            # chunk 100 (100 - 101 s) turns from VERSE to INTRO
        self.view._draw_phrase_colours()
        new = self.view._layer
        self.assertIsNot(new, layer)
        self.assertTrue(all(new.items[i] is items[i] for i in (99, 100, 150)))   # all still shown
        self.assertEqual(new.stale, {100})
        asked = [s.chunk_index for s in self.view._build_chunk_specs(
            self.model.predecoded_pcm, 100, 300.0, None, None, at=100.5)]
        self.assertIn(100, asked)
        self.assertNotIn(99, asked)
        image = np.zeros((10, waveform.RENDER_HEIGHT, 3), np.uint8)
        self.view._on_chunk_ready(100, waveform._WaveRenderResult(
            image=image, chunk_index=100, start_sec=100.0, end_sec=101.0, style=new.style,
            generation=self.view._generation))
        self.assertEqual(new.stale, set())
        self.assertIs(new.items[100], items[100])      # its image replaced in place

    def test_edits_in_a_row_draw_the_last_once(self):
        self.phrases(100.0)
        self.view._draw_phrase_colours()
        first = self.view._layer
        drawn = []
        self.view._phrase_settle.timeout.connect(lambda: drawn.append(self.view._layer.style.phrases))
        for boundary in (101.0, 102.0, 103.0):         # a nudge's key held
            self.phrases(boundary)
        self.assertIs(self.view._layer, first)        # nothing drawn while the edits go on
        deadline = time.perf_counter() + 2.0
        while not drawn and time.perf_counter() < deadline:
            app.processEvents(QtCore.QEventLoop.AllEvents, 20)
        self.assertEqual(len(drawn), 1)
        self.assertEqual(self.view._layer.style.phrases[0][1], 103.0)


class OverviewScrubTests(unittest.TestCase):
    """A scrub begun on the overview always ends (the waveform holds its scrubbing state until it does): where the
    release is read, else where the drag was last read, else at the playhead."""

    def test_a_release_read_nowhere_still_ends_the_scrub(self):
        from views.overview import SeekOnlyViewBox
        bus = EventBus()
        ended = []
        bus.sig_scrub_end.connect(ended.append)
        vb = SeekOnlyViewBox(bus=bus, get_duration=lambda: 300.0, get_time=lambda: 42.0)

        def event():
            ev = mock.Mock()
            ev.button.return_value = QtCore.Qt.LeftButton
            ev.buttons.return_value = QtCore.Qt.LeftButton
            return ev
        places = iter([None, None])                # the view not mapped (a zero width): no place read at all
        with mock.patch.object(vb, "_map_scene_x_to_time", side_effect=lambda _x: next(places)):
            vb.mousePressEvent(event())
            vb.mouseReleaseEvent(event())
        places = iter([10.0, 20.0, None])          # read while dragged, not at the release
        with mock.patch.object(vb, "_map_scene_x_to_time", side_effect=lambda _x: next(places)):
            vb.mousePressEvent(event())
            vb.mouseMoveEvent(event())
            vb.mouseReleaseEvent(event())
        self.assertEqual(ended, [42.0, 20.0])


# The app's exit: the views held by the window's pane, freed when main()'s frame unwinds after app.exec()
# (the window, its pane and their list of views with it), the render thread still running unless stopped.
QUIT_SCRIPT = """
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets


def main():
    app = QtWidgets.QApplication([])
    from core.workflows.event_bus import EventBus
    from core.track.model import DataModel
    from views.timeline import TimelineCoordinator
    from views.waveform import WaveformView
    window = QtWidgets.QMainWindow()
    pane = QtWidgets.QWidget(window)
    bus = EventBus()
    pane.plugins = [WaveformView(bus, DataModel(), TimelineCoordinator(bus))]
    pane.plugins[0].attach(pg.PlotItem())
    QtCore.QTimer.singleShot(0, app.quit)
    sys.exit(app.exec())


main()
"""


class QuitTests(unittest.TestCase):
    def test_quitting_stops_the_render_thread(self):
        env = dict(os.environ, QT_FORCE_STDERR_LOGGING="1")   # Qt's messages on stderr (Windows: not by default)
        run = subprocess.run([sys.executable, "-c", QUIT_SCRIPT], capture_output=True, text=True, timeout=120,
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env=env)
        self.assertNotIn("QThread: Destroyed", run.stderr)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
