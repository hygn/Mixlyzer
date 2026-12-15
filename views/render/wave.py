import numpy as np

from analyzer.audio.wave_overview import WAVE_BAND_COUNT, WAVE_BAND_EDGES, WaveOverview
from core.marks.phrases import PHRASE_LABELS, phrase_color
from views.render.color import oklab_in_srgb, oklab_to_srgb, srgb_to_oklab


# The overview waveform is measured by the analysis (analyzer.audio.wave_overview.WaveOverview: what it holds and
# how it is measured) and drawn here, at WAVE_OVERVIEW_RENDER_COLUMNS columns.
WAVE_OVERVIEW_RENDER_COLUMNS = 4096
# The detail (scrolling) waveform is drawn from the audio, its three bands on one scale: the loudest band's track
# maximum, read from the overview's band columns with the ranges as set now (detail_band_ref).

WAVEFORM_STYLES = ("rgb", "rgb_phrase", "3band")
# RGB Phrase: the RGB colours, their hue moved into a range around the phrase's own colour (phrase_tinted). The band
# balance the RGB hue shows (low red, mid green, high blue) is the offset in that range: the low band leading at its
# one end, the high band at the other, the mids (or all three alike) at the phrase's hue; the lightness and chroma
# the RGB colour's, the chroma times the phrase colour's own up to PHRASE_TINT_FULL_CHROMA (a grey phrase draws a
# grey waveform), then reduced into sRGB at its hue (not clipped: a clipped channel moves the hue). Where no phrase
# is (UNASSIGNED), the RGB colours as they are.
PHRASE_TINT_HUE_SPAN = 30.0         # OKLab degrees to each side of the phrase's hue, at most (phrase_hue_spans)
PHRASE_TINT_FULL_CHROMA = 0.10      # a phrase colour of this OKLab chroma or more tints at the RGB chroma
# Phrases told apart: each one's range at most half the hue distance to the nearest other phrase colour (the
# palette's, so CHORUS and BREAK_CHORUS, 18 degrees apart, never share a hue), a dull RGB colour raised to this chroma
# (the phrase's hue shown where the bands are even), and the lightness moved this far towards the phrase colour's own
PHRASE_TINT_GREY_CHROMA = 0.03      # a phrase colour under this OKLab chroma is grey: no hue of its own to keep apart
PHRASE_TINT_MIN_CHROMA = 0.08
PHRASE_TINT_LIGHTNESS_MIX = 0.3
# RGB overview colours (overview_colors), each column's own first: each band over the track's own usual level
# (its median where the track is audible: the colour shows how a section differs from the track as a whole, so
# its phrases come out in different colours), raised to the contrast power (the band clearly above its usual
# level leads the colour, rather than a mix of all three), red / green / blue for low / mid / high over the
# strongest (as Mixxx's and rekordbox's RGB waveforms), in OKLab (one lightness: no glaring yellows or white next
# to dark blues), moved by the brightness: the spectral centroid of the 12 stored bands (log frequency, each band
# over its usual level, smoothed over the colour time) against the track's usual one, its 5 / 95 % reach as 1 (at
# most 1.5): a darker section (a closed filter, a bass intro) towards the low band's red, a brighter one (an open
# filter, hats and leads) towards the high band's blue, by the shift per reach (the 12 bands tell a filter sweep
# inside one range, which the three levels do not). Then smoothed in hue over this time (about a beat: the colour
# follows the instrumentation, not each hit, so it does not flicker; the bars keep their own detail): the hue the
# direction of the columns' mean colour, the chroma their mean chroma. Within a beat the kick and the hats take
# turns leading; their levels averaged are the track's usual balance, grey, though no column is: the direction and
# the strength averaged apart keep the leading hue and how strong the colours are. The chroma times the gain (the
# saturation), at least the floor: the most chroma every hue holds in sRGB at the lightness (cyan's limit), so the
# usual balance is never grey and a floor colour never clipped. Silence stays neutral.
RGB_OVERVIEW_COLOR_SEC = 0.5
RGB_OVERVIEW_AUDIBLE = 0.2          # a column audible: its bar at least this high
RGB_OVERVIEW_CONTRAST = 3.0
RGB_OVERVIEW_LIGHTNESS = 0.72
RGB_OVERVIEW_CHROMA_GAIN = 0.85
RGB_OVERVIEW_BRIGHTNESS_SHIFT = 0.08
RGB_OVERVIEW_DARK_HUE = 30.0        # OKLab hue (degrees) of the low band's red
RGB_OVERVIEW_BRIGHT_HUE = 265.0     # OKLab hue of the high band's blue
RGB_OVERVIEW_CHROMA_FLOOR = 0.12    # as drawn (after the gain)
# Three-band colors and band weights of rekordbox / CDJ-3000 (after Deep
# Symmetry's beat-link): the preview stacks the bands from the bottom (low,
# low + mid, low + mid + high); the scrolling waveform draws them mirrored, each
# to its own height, with the low / mid overlap in brown and the highs on top.
THREE_BAND_LOW = (32, 83, 217)
THREE_BAND_LOW_AND_MID = (169, 107, 39)
THREE_BAND_MID = (242, 170, 60)
THREE_BAND_HIGH = (255, 255, 255)
THREE_BAND_PREVIEW_WEIGHTS = (0.49, 0.32, 0.25)
THREE_BAND_DETAIL_WEIGHTS = (0.4, 0.3, 0.06)
# The three bands share one scale (the loudest band's track maximum), so a
# band's height shows how loud it is against the others.
# RMS window of the scrolling three-band waveform: a CDJ frame (1/75 s), long
# enough for the low band's periods.
THREE_BAND_DETAIL_RMS_SEC = 1.0 / 75.0
# The chunks' band RMS track maximum (THREE_BAND_DETAIL_RMS_SEC windows, their Butterworth band filters) over the
# overview's loudest band column (STFT bins summed into the ranges): the two filter banks differ, so the overview's
# maximum is converted by this (detail_band_ref). Measured on 40 library tracks with the ranges and filter order as
# set: median 0.851, 5 - 95 % 0.755 - 0.958 (cv 7 %), hardly by the track's length (corr 0.2).
DETAIL_BAND_REF_SCALE = 0.85
# ... and for the three bands' energy summed (detail_band_ref ``total``): median 0.813 of 20 tracks (5 - 95 %
# 0.754 - 0.868, cv 5 %)
DETAIL_ENERGY_REF_SCALE = 0.81
# The preview's envelope (the overview's band columns' energy) divided by this draws the chunks' heights
# (render_wave_detail_preview): the envelopes alone differ by 1.48 at every quantile (12 library tracks, 10 - 90 %
# 1.52 - 1.43); the bars as drawn (the preview's min / max columns are longer than the chunks' frames) agree at 1.35
# (10 other tracks: the preview's median height over the chunks' 1.000, spread 0.06; the 90th percentile's 1.02).
PREVIEW_ENVELOPE_RATIO = 1.35
# RGB detail waveform colors: the band levels smoothed over this time (so the
# color changes gradually), and a lower saturation floor than the overview's.
RGB_DETAIL_COLOR_SMOOTH_SEC = 0.05
RGB_DETAIL_SAT_FLOOR = 0.6
# RGB detail waveform heights: a height (of the half height) past this is pressed softly towards the lane's edge
# (tanh), never cut flat there (shape_by_envelope).
RGB_DETAIL_KNEE = 0.75
# RGB detail waveform heights: the envelope's slope above the middle (detail_envelope)
RGB_DETAIL_HIT_SLOPE = 2.0
# The RGB detail waveform's size by the track's loudness (loudness_scale), so tracks' volumes compare: as heard, half
# as high every 10 dB under the reference (loudness doubles every 10 dB), the reference full (about the library's
# loudest masters: its 5th percentile -4.9 LUFS), never under the floor.
LOUDNESS_SCALE_REF_LUFS = -5.0
LOUDNESS_SCALE_FLOOR = 0.5


def loudness_scale(lufs) -> float:
    """The RGB detail waveform's size for a track of integrated loudness ``lufs`` (None or NaN: not measured or
    silent, full size)."""
    if lufs is None or not np.isfinite(lufs):
        return 1.0
    return float(min(1.0, max(LOUDNESS_SCALE_FLOOR, 2.0 ** ((float(lufs) - LOUDNESS_SCALE_REF_LUFS) / 10.0))))
# The detail waveform's centre line, in this colour, where the audio is quiet: by its loudness (the main view's
# chunks: each column's RMS over WAVE_CENTER_LINE_RMS_SEC, full under silence and gone from WAVE_CENTER_LINE_QUIET
# on; a fine frame's waveform leaves the centre row dark in loud audio too, between a wave's crests), else (the
# preview, drawn from the stored overview) where the waveform leaves the centre row dark, fading out as its own
# pixel there brightens up to WAVE_CENTER_LINE_FADE (its brightest channel).
WAVE_CENTER_LINE_RGB = (255, 255, 255)
WAVE_CENTER_LINE_FADE = 64.0
WAVE_CENTER_LINE_QUIET = 0.01        # -40 dBFS
WAVE_CENTER_LINE_RMS_SEC = 0.01


def add_center_line(image: np.ndarray, loudness: np.ndarray | None = None) -> np.ndarray:
    """``image`` ``[columns, height, 3]`` (a mirrored waveform) with the centre line on its centre row, where
    ``loudness`` (each column's RMS) is quiet, or without it where the row is dark; a float copy."""
    out = np.array(image, dtype=np.float64)
    if out.ndim != 3 or out.shape[1] == 0:
        return out
    row = out[:, out.shape[1] // 2, :]
    if loudness is not None:
        quiet = 1.0 - np.asarray(loudness, dtype=np.float64)[: row.shape[0]] / WAVE_CENTER_LINE_QUIET
        alpha = np.clip(quiet, 0.0, 1.0)[:, np.newaxis]
    else:
        alpha = np.clip(1.0 - row.max(axis=1) / WAVE_CENTER_LINE_FADE, 0.0, 1.0)[:, np.newaxis]
    row += alpha * (np.asarray(WAVE_CENTER_LINE_RGB, dtype=np.float64) - row)
    return out


def frame_minmax(y: np.ndarray, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Min and max of each ``hop``-sample frame; the last frame may be shorter."""
    n = len(y)
    n_frames = int(np.ceil(n / hop))
    n_full = n // hop
    mins, maxs = np.empty(n_frames, np.float32), np.empty(n_frames, np.float32)
    frames = np.asarray(y[: n_full * hop]).reshape(n_full, hop)
    mins[:n_full] = frames.min(axis=1)
    maxs[:n_full] = frames.max(axis=1)
    if n_frames > n_full:
        mins[n_full] = np.min(y[n_full * hop:])
        maxs[n_full] = np.max(y[n_full * hop:])
    return mins, maxs


def detail_envelope(level) -> np.ndarray:
    """Each frame's height (0..1 of the half height) from its envelope ``level`` 0..1: the three bands' energy summed
    over its track maximum (detail_band_ref ``total``; the loudest band alone, or weighted as the 3band layers, missed
    a hit under a band held in a dense mix, and a track loud in the highs), above the middle RGB_DETAIL_HIT_SLOPE
    times as steep (a hit drawn higher over the level between the hits; past the lane pressed softly by
    shape_by_envelope; smoothstep there left the hits short), below it as it is (lowered, the waveform between the
    hits was too thin)."""
    e = np.clip(np.asarray(level, dtype=np.float64), 0.0, 1.0)
    return np.where(e <= 0.5, e, 0.5 + RGB_DETAIL_HIT_SLOPE * (e - 0.5))


def _soft_top(x: np.ndarray) -> np.ndarray:
    """Heights (of the half height, their signs kept) as they are up to RGB_DETAIL_KNEE, past it towards 1."""
    a = np.abs(x)
    room = 1.0 - RGB_DETAIL_KNEE
    pressed = RGB_DETAIL_KNEE + room * np.tanh((a - RGB_DETAIL_KNEE) / room)
    return np.copysign(np.where(a <= RGB_DETAIL_KNEE, a, pressed), x)


def shape_by_envelope(mins: np.ndarray, maxs: np.ndarray, envelope: np.ndarray,
                      window: int) -> tuple[np.ndarray, np.ndarray]:
    """The RGB detail waveform's heights: each frame's min and max times its gain, its energy envelope over the mean of
    the frames' peaks within ``window`` frames around it (the envelope's own window). The peaks' quick changes, finer
    than that window, are kept and their level is the envelope's (a kick stands over a pad); a frame's asymmetry is
    its own. Past RGB_DETAIL_KNEE pressed softly towards the edge."""
    mins = np.asarray(mins, dtype=np.float64)
    maxs = np.asarray(maxs, dtype=np.float64)
    n = mins.size
    if n == 0:
        return mins, maxs
    peak = np.maximum(np.abs(mins), np.abs(maxs))
    half = max(1, int(window)) // 2
    idx = np.arange(n)
    lo, hi = np.maximum(idx - half, 0), np.minimum(idx + half + 1, n)
    sums = np.concatenate(([0.0], np.cumsum(peak)))
    mean = (sums[hi] - sums[lo]) / (hi - lo)
    gain = np.asarray(envelope, dtype=np.float64) / np.maximum(mean, 1.0 / 127.0)
    return _soft_top(mins * gain), _soft_top(maxs * gain)


def wave_colors(lo, mid, hi, white_threshold=0.05, sat_floor=0.7) -> np.ndarray:
    """Per-column RGB (uint8, ``[T, 3]``) from the normalized low / mid / high band levels."""
    rgb = np.stack([lo, mid, hi], axis=1)
    magnitudes = np.linalg.norm(rgb, axis=1)
    threshold = max(0.0, float(white_threshold))
    low_mask = magnitudes < threshold
    scale = np.clip(np.max(rgb, axis=1), 1e-8, None)
    rgb_norm = np.ones_like(rgb)
    active_mask = ~low_mask
    rgb_norm[active_mask] = rgb[active_mask] / scale[active_mask, None]
    rgb_norm[low_mask] = [1.0, 1.0, 1.0]
    if np.any(active_mask):
        active_rgb = rgb_norm[active_mask]
        sat = 1.0 - np.min(active_rgb, axis=1)
        boost_mask = sat < sat_floor
        if np.any(boost_mask):
            boost_idx = np.where(boost_mask)[0]
            sat_safe = np.clip(sat[boost_idx], 1e-8, None)
            boost = sat_floor / sat_safe
            boosted = 1.0 - (1.0 - active_rgb[boost_idx]) * boost[:, None]
            active_rgb[boost_idx] = np.clip(boosted, 0.0, 1.0)
        rgb_norm[active_mask] = active_rgb
    return (np.clip(rgb_norm, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def phrase_colors_at(times, phrases) -> np.ndarray:
    """``[N, 3]`` the colour of the phrase each of ``times`` (seconds, any order) is in, NaN where none is;
    ``phrases``: ``(start, end, (r, g, b))`` of the phrases (UNASSIGNED left out), in order."""
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    out = np.full((times.size, 3), np.nan)
    if not phrases or times.size == 0:
        return out
    starts = np.array([float(p[0]) for p in phrases])
    ends = np.array([float(p[1]) for p in phrases])
    colors = np.array([p[2] for p in phrases], dtype=np.float64)
    k = np.searchsorted(starts, times, side="right") - 1
    inside = (k >= 0) & (times < ends[np.clip(k, 0, None)])
    out[inside] = colors[k[inside]]
    return out


def phrase_hue_spans(phrase_lab, palette_lab) -> np.ndarray:
    """Each of ``phrase_lab``'s rows (OKLab ``[N, 3]``) its hue span (degrees to each side): half the hue distance to
    the nearest other colour of ``palette_lab`` that is not grey, PHRASE_TINT_HUE_SPAN at most; a grey one's whole."""
    phrase_lab = np.asarray(phrase_lab, dtype=np.float64).reshape(-1, 3)
    palette_lab = np.asarray(palette_lab, dtype=np.float64).reshape(-1, 3)
    palette_lab = palette_lab[np.hypot(palette_lab[:, 1], palette_lab[:, 2]) >= PHRASE_TINT_GREY_CHROMA]
    span = np.full(phrase_lab.shape[0], PHRASE_TINT_HUE_SPAN)
    if palette_lab.shape[0] == 0:
        return span
    hue = np.degrees(np.arctan2(phrase_lab[:, 2], phrase_lab[:, 1]))
    others = np.degrees(np.arctan2(palette_lab[:, 2], palette_lab[:, 1]))
    diff = np.abs(hue[:, np.newaxis] - others[np.newaxis, :]) % 360.0
    diff = np.minimum(diff, 360.0 - diff)
    diff[diff < 1e-6] = np.inf  # itself
    coloured = np.hypot(phrase_lab[:, 1], phrase_lab[:, 2]) >= PHRASE_TINT_GREY_CHROMA
    span[coloured] = np.minimum(PHRASE_TINT_HUE_SPAN, 0.5 * diff.min(axis=1))[coloured]
    return span


def _phrase_palette() -> np.ndarray:
    """The phrase labels' colours (sRGB rows), the hue ranges kept apart against them all on every track."""
    return np.array([phrase_color(label) for label in PHRASE_LABELS], dtype=np.float64)


def phrase_tinted(colors, phrase_rgb, palette=None) -> np.ndarray:
    """``[N, 3]`` the RGB waveform ``colors`` (sRGB 0..255) with their hue in the range of each one's phrase colour
    ``phrase_rgb`` (``[N, 3]``, NaN rows: no phrase, the colour as it is; PHRASE_TINT_* above), the range narrowed so
    the colours of ``palette`` (sRGB rows; the phrase labels' by default) never share a hue; float 0..255."""
    colors = np.asarray(colors, dtype=np.float64)
    out = colors.copy()
    phrase_rgb = np.asarray(phrase_rgb, dtype=np.float64)
    tinted = ~np.isnan(phrase_rgb).any(axis=1)
    if not tinted.any():
        return out
    # each run of equal rows (a band column's frames in one phrase) tinted once: the rows are independent
    rows = np.concatenate([colors[tinted], phrase_rgb[tinted]], axis=1)
    starts = np.ones(rows.shape[0], dtype=bool)
    starts[1:] = (rows[1:] != rows[:-1]).any(axis=1)
    run = np.cumsum(starts) - 1
    out[tinted] = _tint_rows(rows[starts, :3], rows[starts, 3:], palette)[run]
    return out


def _tint_rows(rgb, phrase_rgb, palette) -> np.ndarray:
    """phrase_tinted of rows that all have a phrase colour."""
    phrase_lab = srgb_to_oklab(phrase_rgb)
    lab = srgb_to_oklab(rgb)
    # the band balance: the high band's share over the low band's, of the strongest (-1 low .. +1 high)
    top = np.maximum(rgb.max(axis=1), 1e-9)
    balance = (rgb[:, 2] - rgb[:, 0]) / top
    palette_lab = srgb_to_oklab(_phrase_palette() if palette is None else np.asarray(palette, np.float64).reshape(-1, 3))
    span = phrase_hue_spans(phrase_lab, palette_lab)
    hue = np.arctan2(phrase_lab[:, 2], phrase_lab[:, 1]) + np.radians(span) * balance
    phrase_chroma = np.hypot(phrase_lab[:, 1], phrase_lab[:, 2])
    share = np.minimum(1.0, phrase_chroma / PHRASE_TINT_FULL_CHROMA)
    chroma = np.maximum(np.hypot(lab[:, 1], lab[:, 2]), PHRASE_TINT_MIN_CHROMA) * share
    lab[:, 0] += PHRASE_TINT_LIGHTNESS_MIX * (phrase_lab[:, 0] - lab[:, 0])
    # the most chroma sRGB holds at this lightness and hue, by halving (no colour clipped off its hue)
    low, high = np.zeros_like(chroma), chroma.copy()
    fits = oklab_in_srgb(np.stack([lab[:, 0], chroma * np.cos(hue), chroma * np.sin(hue)], axis=1))
    low[fits] = high[fits]
    for _ in range(10):
        mid = 0.5 * (low + high)
        ok = oklab_in_srgb(np.stack([lab[:, 0], mid * np.cos(hue), mid * np.sin(hue)], axis=1))
        low = np.where(ok, mid, low)
        high = np.where(ok, high, mid)
    lab[:, 1], lab[:, 2] = low * np.cos(hue), low * np.sin(hue)
    return oklab_to_srgb(lab)


def band_ranges(viewconfig) -> tuple[tuple[float, float], ...]:
    """The configured low / mid / high ranges (Hz)."""
    return tuple((float(low), float(high)) for low, high in (viewconfig.env_lo, viewconfig.env_mid, viewconfig.env_hi))


def band_weights(ranges) -> np.ndarray:
    """``[3, WAVE_BAND_COUNT]``: the share of each stored band inside each range, by log-frequency overlap."""
    log_edges = np.log(WAVE_BAND_EDGES)
    weights = np.zeros((len(ranges), WAVE_BAND_COUNT))
    for r, (low, high) in enumerate(ranges):
        if high <= low or high <= 0.0:
            continue
        lo, hi = np.log(max(float(low), 1e-3)), np.log(float(high))
        overlap = np.clip(np.minimum(hi, log_edges[1:]) - np.maximum(lo, log_edges[:-1]), 0.0, None)
        weights[r] = overlap / np.diff(log_edges)
    return weights


def _band_rms(wave: WaveOverview, ranges) -> np.ndarray:
    """``[M, 3]`` low / mid / high RMS per band column in sample units, summed from the overview's bands."""
    return np.sqrt(wave.band_power() @ band_weights(ranges).T)


def _column_means(values: np.ndarray, columns: int) -> np.ndarray:
    n = values.shape[0]
    c = max(1, min(int(columns), n))
    starts = (np.arange(c, dtype=np.int64) * n) // c
    return np.add.reduceat(values, starts, axis=0) / np.diff(np.append(starts, n)).astype(np.float64)[:, np.newaxis]


def detail_band_ref(wave: WaveOverview | None, ranges, *, total: bool = False) -> float | None:
    """The detail waveform's scale (sample units): the loudest of the low / mid / high ``ranges``' RMS over
    THREE_BAND_DETAIL_RMS_SEC on the track (the 3band layers' common scale), or with ``total`` the loudest of the three
    together, their energy summed (the RGB heights' envelope); the chunks' own measure (their band filters),
    approximated from the overview's band columns (the 12 stored bands summed into the ranges as set now, so a change
    of the ranges takes effect at once) by DETAIL_BAND_REF_SCALE (``total``: DETAIL_ENERGY_REF_SCALE); the preview's
    scale too. None without an overview or sound."""
    if wave is None or np.asarray(wave.bands).size == 0:
        return None
    ranges = tuple((float(low), float(high)) for low, high in ranges)
    last = _band_ref_last[0]
    if last is not None and last[0] is wave and last[1] == ranges and last[2] == total:
        return last[3]
    rms = _band_rms(wave, ranges)
    if total:
        rms = np.sqrt(np.sum(np.square(rms), axis=1))
    loudest = float(rms.max()) * (DETAIL_ENERGY_REF_SCALE if total else DETAIL_BAND_REF_SCALE)
    ref = loudest if loudest > 0.0 else None
    _band_ref_last[0] = (wave, ranges, total, ref)
    return ref


# detail_band_ref's last answer, (wave, ranges, total, ref): the main view asks it for each style it makes (a dozen
# times a track) and the preview once, of the same track; the wave held, so it is never another one at its address
_band_ref_last: list = [None]


def paint_layers(layers, height: int, *, mirrored: bool = False) -> np.ndarray:
    """Image ``[columns, height, 3]`` (uint8) of bars painted in order over black.

    ``layers``: ``(heights [C] 0..1, color [3] or [C, 3])``. A bar rises from the
    first row (``mirrored``: spreads from the centre both ways); its top pixel is
    covered by its fractional height.
    """
    H = int(height)
    first = np.asarray(layers[0][0])
    image = np.zeros((first.size, H, 3), dtype=np.float64)
    if mirrored:
        half = 0.5 * H
        distance = np.abs(np.arange(H) + 0.5 - half) - 0.5
        extent = half
    else:
        distance = np.arange(H, dtype=np.float64)
        extent = float(H)
    for heights, color in layers:
        cover = np.clip(np.asarray(heights, dtype=np.float64)[:, np.newaxis] * extent - distance[np.newaxis, :], 0.0, 1.0)
        color = np.asarray(color, dtype=np.float64)
        color = color[np.newaxis, np.newaxis, :] if color.ndim == 1 else color[:, np.newaxis, :]
        image += cover[:, :, np.newaxis] * (color - image)
    return np.clip(image + 0.5, 0.0, 255.0).astype(np.uint8)


def three_band_detail_layers(low, mid, high) -> list:
    """Mirrored three-band layers of the scrolling waveform from band levels 0..1."""
    w_low, w_mid, w_high = (w / THREE_BAND_DETAIL_WEIGHTS[0] for w in THREE_BAND_DETAIL_WEIGHTS)
    low, mid, high = np.asarray(low) * w_low, np.asarray(mid) * w_mid, np.asarray(high) * w_high
    return [
        (low, THREE_BAND_LOW),
        (mid, THREE_BAND_MID),
        (np.minimum(low, mid), THREE_BAND_LOW_AND_MID),
        (high, THREE_BAND_HIGH),
    ]


def _smoothed(values: np.ndarray, width: int) -> np.ndarray:
    """Moving average of ``[C, K]`` over ``width`` columns (edges held)."""
    if width <= 1:
        return values
    kernel = np.ones(width) / width
    padded = np.pad(values, ((width // 2, width - 1 - width // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(values.shape[1])], axis=1)


def _brightness(bands: np.ndarray, audible: np.ndarray, width: int) -> np.ndarray:
    """``[C]`` the columns' spectral centroid against the track's usual one: 0 usual, +-1 its 5 / 95 % reach
    (at most 1.5; RGB_OVERVIEW_* above)."""
    usual = np.median(bands[audible] if audible.sum() >= 8 else bands, axis=0)
    weights = np.sqrt(bands / np.where(usual > 0.0, usual, 1.0))
    centres = 0.5 * np.log2(WAVE_BAND_EDGES[:-1] * WAVE_BAND_EDGES[1:])
    centroid = _smoothed(((weights @ centres) / np.maximum(weights.sum(axis=1), 1e-12))[:, np.newaxis], width)[:, 0]
    low, mid, high = np.percentile(centroid[audible] if audible.sum() >= 8 else centroid, [5.0, 50.0, 95.0])
    reach = np.where(centroid >= mid, max(high - mid, 1e-6), max(mid - low, 1e-6))
    return np.clip((centroid - mid) / reach, -1.5, 1.5)


def overview_colors(values: np.ndarray, bands: np.ndarray, heights: np.ndarray, duration: float) -> np.ndarray:
    """``[C, 3]`` uint8 RGB overview colours of the columns' low / mid / high levels ``values`` (``[C, 3]``) and
    stored band powers ``bands`` (``[C, WAVE_BAND_COUNT]``), their bars ``heights`` (0..1) over a track of
    ``duration`` seconds (RGB_OVERVIEW_* above)."""
    audible = heights >= RGB_OVERVIEW_AUDIBLE
    usual = np.median(values[audible] if audible.sum() >= 8 else values, axis=0)
    width = int(round(RGB_OVERVIEW_COLOR_SEC / duration * values.shape[0])) if duration > 0 else 1
    levels = (values / np.where(usual > 0.0, usual, 1.0)) ** RGB_OVERVIEW_CONTRAST
    top = levels.max(axis=1, keepdims=True)
    silent = top[:, 0] <= 0.0
    rgb = np.where(silent[:, np.newaxis], 1.0, levels / np.where(silent, 1.0, top[:, 0])[:, np.newaxis])
    ab = srgb_to_oklab(rgb * 255.0)[:, 1:]
    brightness = _brightness(np.asarray(bands, dtype=np.float64), audible, width)
    hue = np.radians(np.where(brightness >= 0.0, RGB_OVERVIEW_BRIGHT_HUE, RGB_OVERVIEW_DARK_HUE))
    side = np.stack([np.cos(hue), np.sin(hue)], axis=1)
    ab += RGB_OVERVIEW_BRIGHTNESS_SHIFT * np.abs(brightness)[:, np.newaxis] * side
    # in hue: the mean colour's direction and the mean chroma over the columns with sound
    sound = np.where(silent, 0.0, 1.0)[:, np.newaxis]
    share = _smoothed(sound, width)
    mean = _smoothed(np.concatenate([ab, np.hypot(ab[:, :1], ab[:, 1:])], axis=1) * sound, width)
    mean /= np.maximum(share, 1e-12)
    length = np.hypot(mean[:, 0], mean[:, 1])
    direction = np.where((length > 1e-6)[:, np.newaxis],
                         mean[:, :2] / np.maximum(length, 1e-12)[:, np.newaxis], side)
    chroma = np.maximum(mean[:, 2] * RGB_OVERVIEW_CHROMA_GAIN, RGB_OVERVIEW_CHROMA_FLOOR)
    lab = np.empty((ab.shape[0], 3))
    lab[:, 0] = RGB_OVERVIEW_LIGHTNESS
    lab[:, 1:] = np.where((share[:, 0] > 0.0)[:, np.newaxis], direction * chroma[:, np.newaxis], 0.0)
    return oklab_to_srgb(lab)


def render_wave_overview(
    wave: WaveOverview,
    ranges,
    style: str,
    height: int,
    *,
    duration_sec: float = 0.0,
    columns: int = WAVE_OVERVIEW_RENDER_COLUMNS,
    phrases=(),
) -> np.ndarray:
    """Overview image ``[columns, height, 3]`` of a track's overview (``duration_sec`` long), bars rising from the
    first row. In every style a bar's height is the bands' power: the low / mid / high ``ranges`` on one scale,
    stacked with the preview weights. ``style``: 'rgb', one bar coloured by the three levels against the track's
    usual balance (overview_colors); 'rgb_phrase', those colours in the hue range of each one's phrase
    (``phrases``: (start, end, colour) of each, phrase_tinted); '3band', the three stacked in their colors."""
    rms = _band_rms(wave, ranges)
    values = _column_means(rms, columns) / (float(rms.max()) or 1.0)
    w_low, w_mid, w_high = THREE_BAND_PREVIEW_WEIGHTS
    stack_low = w_low * values[:, 0]
    stack_mid = stack_low + w_mid * values[:, 1]
    stack_high = stack_mid + w_high * values[:, 2]
    scale = float(stack_high.max()) or 1.0
    if style != "3band":
        colors = overview_colors(values, _column_means(wave.band_power(), columns), stack_high / scale,
                                 float(duration_sec))
        if style == "rgb_phrase" and phrases and duration_sec > 0:
            times = (np.arange(colors.shape[0]) + 0.5) * float(duration_sec) / colors.shape[0]
            colors = phrase_tinted(colors, phrase_colors_at(times, phrases))
        return paint_layers([(stack_high / scale, colors)], height)
    return paint_layers([(stack_high / scale, THREE_BAND_HIGH), (stack_mid / scale, THREE_BAND_MID),
                         (stack_low / scale, THREE_BAND_LOW)], height)


def render_wave_detail_preview(
    wave: WaveOverview,
    ranges,
    style: str,
    height: int,
    *,
    columns: int = WAVE_OVERVIEW_RENDER_COLUMNS,
    loudness_lufs=None,
    duration_sec: float = 0.0,
    phrases=(),
) -> np.ndarray:
    """Stand-in for the main view's detail waveform until its chunks are rendered, drawn like them from the
    overview (mirrored, sample units): RGB the min / max bars colored as the chunks are (the square roots of the
    band RMS; RGB Phrase in their phrases' hue ranges, ``phrases`` over a track ``duration_sec`` long), sized by
    the track's loudness as they are (loudness_scale), 3band the layers of the scrolling waveform (bands on one
    scale)."""
    rms = _band_rms(wave, ranges)
    if style != "3band":
        minmax = np.clip(wave.samples(), -1.0, 1.0)
        n = minmax.shape[0]
        band_col = np.minimum((np.arange(n, dtype=np.int64) * rms.shape[0]) // max(n, 1), rms.shape[0] - 1)
        amp = np.sqrt(rms[band_col])
        colors = wave_colors(amp[:, 0], amp[:, 1], amp[:, 2], white_threshold=0.0,
                             sat_floor=RGB_DETAIL_SAT_FLOOR).astype(np.float64)
        if style == "rgb_phrase" and phrases and duration_sec > 0:
            colors = phrase_tinted(colors, phrase_colors_at((np.arange(n) + 0.5) * float(duration_sec) / n, phrases))
        # heights times the envelope as the chunks' (shape_by_envelope), on their scale (detail_band_ref); the peaks'
        # mean over a band column's min / max columns
        total = np.sqrt(np.sum(np.square(rms[band_col]), axis=1)) / PREVIEW_ENVELOPE_RATIO
        envelope = detail_envelope(total / (detail_band_ref(wave, ranges, total=True) or 1.0))
        window = max(1, round(n / max(rms.shape[0], 1)))
        minmax = np.stack(shape_by_envelope(minmax[:, 0], minmax[:, 1], envelope, window), axis=1)
        minmax = minmax * loudness_scale(loudness_lufs)
        column = (np.arange(n, dtype=np.int64) * max(1, min(int(columns), n))) // n
        image = wave_coverage_columns(minmax[:, 0], minmax[:, 1], colors, column, height,
                                      flat_color=WAVE_CENTER_LINE_RGB)
        return np.clip(image + 0.5, 0.0, 255.0).astype(np.uint8)
    values = _column_means(rms, columns) / (float(rms.max()) or 1.0)
    return paint_layers(three_band_detail_layers(values[:, 0], values[:, 1], values[:, 2]), height, mirrored=True)


def wave_coverage_columns(
    min_env: np.ndarray,
    max_env: np.ndarray,
    colors: np.ndarray,
    column: np.ndarray,
    height_px: int,
    flat_color: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Average of thin per-frame bars in each column: float image ``[columns, height_px, 3]``.

    Frame ``i`` is a bar from ``min_env[i]`` to ``max_env[i]`` (-1..1; row 0 is the top, a flat frame is one pixel on the centre row) colored ``colors[i]`` (RGB 0..255), and falls in ``column[i]``
    (non-decreasing, from 0). A pixel is the sum of the colors of the bars
    covering it over the column's frame count (area anti-aliasing).
    """
    H = int(height_px)
    half = H // 2
    top = np.clip(half - (np.nan_to_num(max_env) * half).astype(int), 0, H - 1)
    bottom = np.clip(half - (np.nan_to_num(min_env) * half).astype(int), 0, H - 1)
    first, last = np.minimum(top, bottom), np.maximum(top, bottom)
    if flat_color is not None:
        # a frame too quiet to span a pixel, on the centre row, is drawn in ``flat_color``, not its band colour (a
        # frame within one pixel elsewhere, a short one near a loud wave's crest, is its own colour, where it is)
        colors = np.array(colors, dtype=np.float64)
        colors[(top == bottom) & (top == min(max(0, half), H - 1))] = flat_color

    # +color where a bar starts, -color after it ends, cumulative sum down the rows.
    column = np.asarray(column, dtype=np.int64)
    n_columns = int(column[-1]) + 1 if column.size else 0
    start_index = column * (H + 1) + first
    end_index = column * (H + 1) + last + 1
    image = np.empty((n_columns, H, 3))
    for channel in range(3):
        edges = np.bincount(start_index, colors[:, channel], minlength=n_columns * (H + 1))
        edges -= np.bincount(end_index, colors[:, channel], minlength=n_columns * (H + 1))
        image[:, :, channel] = np.cumsum(edges.reshape(n_columns, H + 1), axis=1)[:, :H]
    frames_per_column = np.maximum(np.bincount(column, minlength=n_columns), 1).astype(np.float64)
    image /= frames_per_column[:, np.newaxis, np.newaxis]
    return image
