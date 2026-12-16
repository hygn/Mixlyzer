//! Small DSP pieces of the player (audioengine/python/dsp.py): fades, the outputs' clips and limiter, the varispeed
//! reader, the scratch reader and the platter under the hand.

use crate::source::SPAN_MAX;

/// Multiplies interleaved ``out`` by a raised-cosine fade (fade_gain) over ``fade`` frames (0 -> 1 when rising), held after.
pub fn fade(out: &mut [f32], ch: usize, fade: usize, rising: bool) {
    if !check!(ch > 0 && out.len() % ch == 0, "a fade's block whole frames") {
        return; // (as it is)
    }
    for (i, frame) in out.chunks_exact_mut(ch).enumerate() {
        let r = ((i as f32 + 0.5) / fade.max(1) as f32).clamp(0.0, 1.0);
        let g = if rising { fade_gain(r) } else { 1.0 - fade_gain(r) };
        for v in frame {
            *v *= g;
        }
    }
}

/// A fade's gain at ``r`` (0 .. 1) of its way: a raised cosine, no corner at either end (a linear ramp's corners
/// click on low notes); a fade in and the matching fade out sum to 1 (a crossfade keeps the level).
pub fn fade_gain(r: f32) -> f32 {
    0.5 - 0.5 * (std::f32::consts::PI * r.clamp(0.0, 1.0)).cos()
}

/// Linear up to |x| = knee, then a tanh curve to the ceiling 1.0 (continuous slope at the knee).
pub fn soft_clip(out: &mut [f32], knee: f32) {
    // (Power of 10 rule 5) a knee under the ceiling (the curve divides by what is between): else held to it
    if !check!(knee > 0.0 && knee < 1.0, "a soft clip's knee within 0 .. 1") {
        hard_clip(out);
        return;
    }
    let span = 1.0 - knee;
    for v in out.iter_mut() {
        let a = v.abs();
        if a > knee {
            *v = v.signum() * (knee + span * ((a - knee) / span).tanh());
        }
    }
}

/// Every sample held to the ceiling 1.0 (0 dBFS).
pub fn hard_clip(out: &mut [f32]) {
    for v in out.iter_mut() {
        *v = v.clamp(-1.0, 1.0);
    }
}

/// A lookahead limiter on a stereo bus, the two sides at one gain (the image kept): no sample above the ceiling
/// 1.0, the music below it untouched. The gain each frame needs (1, or the ceiling over the frame's peak) is held at
/// its least over the lookahead window, released from there exponentially, and averaged over the window: the gain
/// is down by the time a peak comes out, reached over the window as a smooth ramp, never above what any frame in
/// the window needs (each value averaged is at most that frame's need). The frames come out ``delay()`` late (the
/// window less one): the lookahead is a delay.
///
/// LOOKAHEAD_SEC 1 ms: a ramp of a 1 kHz period (a sudden gain step distorts a transient, a hard clip's way), as
/// short as that allows: the delay is heard on every frame. RELEASE_SEC 100 ms: slower than a bass note's period
/// (40 Hz: 25 ms, a gain following each cycle would distort it), faster than a beat (343 ms at 175 BPM), so the
/// level is back between kicks.
pub struct Limiter {
    window: usize,
    line: Vec<f32>, // the last delay() frames (stereo)
    line_at: usize,
    // the window's needed gains as a queue kept ascending (its front the least): (frame, gain), a ring
    queue: Vec<(u64, f32)>,
    q_head: usize,
    q_len: usize,
    frame: u64,
    env: f32,
    release: f32,
    avg: Vec<f32>, // the released gains of the window, a ring
    avg_at: usize,
    sum: f64,
}

impl Limiter {
    pub const LOOKAHEAD_SEC: f64 = 0.001;
    pub const RELEASE_SEC: f64 = 0.1;

    pub fn new(rate: f64) -> Limiter {
        let ok = check!(rate.is_finite() && rate > 0.0, "a limiter's rate above 0");
        let rate = if ok { rate } else { crate::ipc::MIN_RATE as f64 };
        let window = ((Self::LOOKAHEAD_SEC * rate).round() as usize).max(2);
        let mut l = Limiter {
            window,
            line: vec![0.0; (window - 1) * 2],
            line_at: 0,
            queue: vec![(0, 1.0); window],
            q_head: 0,
            q_len: 0,
            frame: 0,
            env: 1.0,
            release: (-1.0 / (Self::RELEASE_SEC * rate)).exp() as f32,
            avg: vec![1.0; window],
            avg_at: 0,
            sum: window as f64,
        };
        l.reset();
        l
    }

    /// Silence in the delay, the gain at 1.
    pub fn reset(&mut self) {
        self.line.iter_mut().for_each(|v| *v = 0.0);
        self.line_at = 0;
        self.q_head = 0;
        self.q_len = 0;
        self.frame = 0;
        self.env = 1.0;
        self.avg.iter_mut().for_each(|v| *v = 1.0);
        self.avg_at = 0;
        self.sum = self.window as f64;
    }

    /// The frames the output comes late.
    pub fn delay(&self) -> usize {
        self.window - 1
    }

    /// ``bus`` (stereo, interleaved) limited in place to 0 dBFS, ``delay()`` frames late.
    pub fn process(&mut self, bus: &mut [f32]) {
        self.process_at(bus, 2, 1.0);
    }

    /// ``bus`` (``ch`` interleaved: 1 or 2, the same each call) limited in place to ``ceiling`` (linear, above 0),
    /// ``delay()`` frames late. (A channel strip's: mixer.rs Strip; at 2 and 1.0 the master's, as process.)
    pub fn process_at(&mut self, bus: &mut [f32], ch: usize, ceiling: f32) {
        // (Power of 10 rule 5) else held to the ceiling, the lookahead's state as it was
        let ok = (1..=2).contains(&ch) && bus.len() % ch == 0 && ceiling.is_finite() && ceiling > 0.0;
        if !check!(ok, "a limiter's bus whole frames of one or two channels, its ceiling above 0") {
            let c = if ceiling.is_finite() && ceiling > 0.0 { ceiling } else { 1.0 };
            bus.iter_mut().for_each(|v| *v = v.clamp(-c, c));
            return;
        }
        let (w, cap) = (self.window as u64, self.queue.len());
        for f in bus.chunks_exact_mut(ch) {
            let (l, r) = (f[0], f[ch - 1]);
            let peak = l.abs().max(r.abs());
            let need = if peak > ceiling { ceiling / peak } else { 1.0 };
            // the window's least need: the ones not less than this one leave the back, the ones out of the
            // window the front
            while self.q_len > 0 && self.queue[(self.q_head + self.q_len - 1) % cap].1 >= need {
                self.q_len -= 1;
            }
            self.queue[(self.q_head + self.q_len) % cap] = (self.frame, need);
            self.q_len += 1;
            while self.queue[self.q_head].0 + w <= self.frame {
                self.q_head = (self.q_head + 1) % cap;
                self.q_len -= 1;
            }
            let held = self.queue[self.q_head].1;
            self.env = if held < self.env { held } else { held + self.release * (self.env - held) };
            self.sum += (self.env - self.avg[self.avg_at]) as f64;
            self.avg[self.avg_at] = self.env;
            self.avg_at = (self.avg_at + 1) % self.window;
            let gain = ((self.sum / w as f64) as f32).min(1.0);
            // (the line's frames ``ch`` wide: one or two of its two places)
            let at = self.line_at * ch;
            for (c, v) in f.iter_mut().enumerate() {
                let d = self.line[at + c];
                self.line[at + c] = *v;
                // the average's rounding never lets a sample over
                *v = (d * gain).clamp(-ceiling, ceiling);
            }
            self.line_at = (self.line_at + 1) % (self.window - 1);
            self.frame += 1;
        }
    }
}

/// 5-tap Lagrange varispeed: output frame k is the input at ``pos + factor * k`` (taps i0-1 .. i0+3, the
/// edges held), so consecutive calls are seamless.
/// Varispeed into ``out`` (cleared first): nothing allocated while its capacity holds the frames.
pub fn varispeed_into<'s>(out: &mut Vec<f32>, pcm: impl Into<crate::source::Src<'s>>, ch: usize, pos: f64, factor: f64,
                          max_out: usize) {
    let pcm: crate::source::Src = pcm.into();
    out.clear();
    // (Power of 10 rule 5) channels, a place and a speed (above 0) that are numbers: else no frames
    let ok = ch > 0 && pos.is_finite() && factor.is_finite() && factor > 0.0;
    if !check!(ok, "a varispeed read at a place and a speed that are numbers") {
        return;
    }
    let n = pcm.len() / ch;
    if max_out == 0 || pos >= n as f64 {
        return;
    }
    let m = max_out.min(((n as f64 - pos) / factor).ceil() as usize);
    out.resize(m * ch, 0.0);
    if factor == 1.0 && pos.fract() == 0.0 {
        // (read in pieces: source.rs SPAN_MAX)
        let i = pos as usize;
        for (p, part) in out.chunks_mut(SPAN_MAX * ch).enumerate() {
            let a = (i + p * SPAN_MAX) * ch;
            part.copy_from_slice(&pcm.read(a, a + part.len()));
        }
        return;
    }
    let top = n as i64 - 1;
    // the frames the taps reach read once a piece (SPAN_MAX frames at most: source.rs Src)
    let per = (((SPAN_MAX - 8) as f64 / factor).floor() as usize).clamp(1, m);
    let mut k0 = 0;
    while k0 < m {
        let k1 = (k0 + per).min(m);
        let lo = ((pos + factor * k0 as f64).floor() as i64 - 1).clamp(0, top);
        let hi = ((pos + factor * (k1 - 1) as f64).floor() as i64 + 3).clamp(0, top) + 1;
        let seg = pcm.read(lo as usize * ch, hi.max(lo) as usize * ch);
        lagrange_frames(&mut out[k0 * ch..k1 * ch], (lo, &seg), top, ch, (pos, factor), k0);
        k0 = k1;
    }
}

/// (varispeed_into's) its output frames from ``k0`` (``out``): the 5-tap Lagrange read at ``pos + factor * k``, the
/// taps from ``seg`` (the source's frames from ``lo``; its edges held: ``top`` its last).
fn lagrange_frames(out: &mut [f32], (lo, seg): (i64, &[f32]), top: i64, ch: usize, (pos, factor): (f64, f64),
                   k0: usize) {
    for (f, frame) in out.chunks_exact_mut(ch).enumerate() {
        let k = k0 + f;
        let idx = pos + factor * k as f64;
        let i0 = idx.floor();
        let mu = idx - i0;
        let i0 = i0 as i64;
        let c = [
            (1.0 / 24.0) * mu * (mu - 1.0) * (mu - 2.0) * (mu - 3.0),
            (-1.0 / 6.0) * (mu + 1.0) * (mu - 1.0) * (mu - 2.0) * (mu - 3.0),
            (1.0 / 4.0) * (mu + 1.0) * mu * (mu - 2.0) * (mu - 3.0),
            (-1.0 / 6.0) * (mu + 1.0) * mu * (mu - 1.0) * (mu - 3.0),
            (1.0 / 24.0) * (mu + 1.0) * mu * (mu - 1.0) * (mu - 2.0),
        ];
        for c_i in 0..ch {
            let mut acc = 0f64;
            for (t, coeff) in c.iter().enumerate() {
                let j = (i0 - 1 + t as i64).clamp(0, top) as usize;
                acc += coeff * seg[(j - lo as usize) * ch + c_i] as f64;
            }
            frame[c_i] = acc as f32;
        }
    }
}

// Scratch reader (the key shift's too): a Kaiser-windowed sinc over TAPS input frames, its cutoff CUTOFF of the
// Nyquist divided by the speed (the input frames a frame moves by, 1 at least), from tables made once: its taps for
// each of RATES speeds a quarter of an octave apart (1x - 16x) at PHASES + 1 fractions of a frame, each set summing to
// 1, a frame's taps between its two nearest fractions. From SPREAD_FROM on, the mean of SPREAD_TAPS frames whole
// frames apart over the frames it moves by (a box filter, sparse: aliases let through, the record turned that fast a
// whoosh). The same work a frame at any speed: the window ±HALF frames whatever the speed (16 / speed of
// the sinc's lobes in it). Before, the window grew with the speed and above 4x a 63-tap filter ran on the input's
// second integral over every frame passed: on the A55 at 816 MHz 4.4 us a frame at 1x, 13.5 at 8x, 29.5 at 128x (a
// frame is 22.7 us at 44.1 kHz): the jog's top spun fast took the deck's core and the device ran dry.
const HALF: usize = 16;
const TAPS: usize = 2 * HALF;
const PHASES: usize = 64;
const RATES: usize = 17;
const RATES_PER_OCTAVE: f64 = 4.0;
const BETA: f64 = 8.0;
const CUTOFF: f64 = 0.9;
const SPREAD_FROM: f64 = 16.0;
const SPREAD_TAPS: usize = 16;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..200 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) }
}

#[derive(Clone)]
pub struct ReadTables {
    /// [rate][phase][tap]: the taps of input frames ``i - HALF + 1 + tap`` for a position ``i + phase / PHASES``
    taps: Vec<f32>,
}

impl ReadTables {
    /// The tables (made once a process: ~3 ms of an x86 core each time, made for every stretcher and deck at the
    /// engine's start before; a copy of them each).
    pub fn new() -> ReadTables {
        static MADE: std::sync::OnceLock<ReadTables> = std::sync::OnceLock::new();
        MADE.get_or_init(Self::make).clone()
    }

    fn make() -> ReadTables {
        let i0b = bessel_i0(BETA);
        let kaiser = |x: f64| bessel_i0(BETA * (1.0 - x * x).max(0.0).sqrt()) / i0b;
        let mut taps = Vec::with_capacity(RATES * (PHASES + 1) * TAPS);
        for r in 0..RATES {
            let speed = 2f64.powf(r as f64 / RATES_PER_OCTAVE);
            for ph in 0..=PHASES {
                let f = ph as f64 / PHASES as f64;
                let row: Vec<f64> = (0..TAPS)
                    .map(|k| {
                        let t = (k as f64 - HALF as f64 + 1.0) - f;
                        if t.abs() >= HALF as f64 { 0.0 } else { sinc(CUTOFF * t / speed) * kaiser(t / HALF as f64) }
                    })
                    .collect();
                let sum: f64 = row.iter().sum();
                taps.extend(row.iter().map(|w| (w / sum) as f32));
            }
        }
        ReadTables { taps }
    }

    /// The taps' rows (at the phase before and after) for ``speed`` (1 at least).
    fn rows(&self, speed: f64, phase: usize) -> (&[f32], &[f32]) {
        let r = ((RATES_PER_OCTAVE * speed.log2()).round().max(0.0) as usize).min(RATES - 1);
        let at = (r * (PHASES + 1) + phase) * TAPS;
        (&self.taps[at..at + TAPS], &self.taps[at + TAPS..at + 2 * TAPS])
    }
}

/// ``pcm`` read at fractional input ``positions`` (any order, either direction), anti-aliased by the speed
/// (each frame's distance from the one before; ``previous``: the position before the first), edges held.
pub fn read_at(t: &ReadTables, pcm: &[f32], ch: usize, positions: &[f64], previous: Option<f64>) -> Vec<f32> {
    let mut out = Vec::new();
    read_at_into(&mut out, t, pcm, ch, positions, previous);
    out
}

/// Read_at into ``out`` (cleared first, a frame a position): nothing allocated while its capacity holds
/// them. The frames its reads reach read once.
pub fn read_at_into<'s>(out: &mut Vec<f32>, t: &ReadTables, pcm: impl Into<crate::source::Src<'s>>, ch: usize,
                        positions: &[f64], previous: Option<f64>) {
    let pcm: crate::source::Src = pcm.into();
    let n = if check!(ch > 0, "a read's channels at least one") { pcm.len() / ch } else { 0 };
    out.clear();
    out.resize(positions.len() * ch, 0.0);
    if n == 0 || positions.is_empty() {
        return;
    }
    let top = (n - 1) as f64;
    let clip = |x: f64| if x.is_finite() { x.clamp(0.0, top) } else { 0.0 };
    let mut before = clip(previous.unwrap_or(positions[0]));
    let mut w = [0f32; TAPS];
    let mut m0 = 0;
    while m0 < positions.len() {
        // the frames a run of positions reaches read once (SPAN_MAX frames at most: source.rs Src); a position alone
        // reaching further (a jump's spread) read a tap at a time
        let (run, lo, hi) = reach_run(n, &positions[m0..], before, clip);
        if hi - lo > SPAN_MAX {
            let pm = clip(positions[m0]);
            let speed = (pm - before).abs().max(1.0);
            spread_frame(&mut out[m0 * ch..(m0 + 1) * ch], pm, speed, n, |f, j| {
                f.iter_mut().zip(pcm.read(j * ch, (j + 1) * ch).iter()).for_each(|(v, x)| *v += x);
            });
            before = pm;
        } else {
            let seg = pcm.read(lo * ch, hi * ch);
            for m in m0..m0 + run {
                let pm = clip(positions[m]);
                let speed = (pm - before).abs().max(1.0);
                before = pm;
                let frame = &mut out[m * ch..(m + 1) * ch];
                if speed >= SPREAD_FROM {
                    spread_frame(frame, pm, speed, n, |f, j| {
                        f.iter_mut().zip(&seg[(j - lo) * ch..]).for_each(|(v, x)| *v += x);
                    });
                } else {
                    taps_frame(frame, t, (lo, &seg), ch, n, pm, speed, &mut w);
                }
            }
        }
        m0 += run;
    }
}

/// (read_at_into's) the mean of SPREAD_TAPS frames spread over the frames a position at ``pm`` moves by (``speed``;
/// whole frames apart, held at the source's ``n`` frames' edges), about its place: each tap's frame added to
/// ``frame`` in turn (``add``).
fn spread_frame(frame: &mut [f32], pm: f64, speed: f64, n: usize, mut add: impl FnMut(&mut [f32], usize)) {
    let gap = (speed / SPREAD_TAPS as f64).round().max(1.0) as i64;
    let first = (pm - 0.5 * (gap * (SPREAD_TAPS as i64 - 1)) as f64).round() as i64;
    for i in 0..SPREAD_TAPS as i64 {
        add(frame, (first + i * gap).clamp(0, n as i64 - 1) as usize);
    }
    let inv = 1.0 / SPREAD_TAPS as f32;
    frame.iter_mut().for_each(|v| *v *= inv);
}

/// (read_at_into's) the run of ``positions`` from the first whose reads reach SPAN_MAX frames at most together (one
/// at least: a position alone may reach further), and the frames [lo, hi) they reach (the spread's about each, or the
/// taps'; held at the source's ``n`` frames' edges). ``before``: the position before the first, clipped as they are
/// (``clip``).
fn reach_run(n: usize, positions: &[f64], mut before: f64, clip: impl Fn(f64) -> f64) -> (usize, usize, usize) {
    let (mut lo, mut hi) = (usize::MAX, 0usize);
    for (m, &p) in positions.iter().enumerate() {
        let pm = clip(p);
        let speed = (pm - before).abs().max(1.0);
        before = pm;
        let gap = (speed / SPREAD_TAPS as f64).round().max(1.0);
        let reach = ((0.5 * gap * (SPREAD_TAPS - 1) as f64).ceil() + 2.0).max((TAPS + 1) as f64);
        let a = ((pm.floor() - reach).max(0.0) as usize).min(n);
        let b = ((pm.ceil() + reach) as usize + 1).min(n).max(a);
        let (l, h) = (lo.min(a), hi.max(b));
        if m > 0 && h - l > SPAN_MAX {
            return (m, lo, hi);
        }
        (lo, hi) = (l, h);
    }
    (positions.len(), lo, hi)
}

/// read_at_into's frame at ``pm`` (``speed`` under SPREAD_FROM): the taps' rows at its phase for ``speed`` (``w``
/// their weights) over the ``n`` frames of the source, its frames from ``lo`` in ``pcm`` (reach_run's).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn taps_frame(frame: &mut [f32], t: &ReadTables, (lo, pcm): (usize, &[f32]), ch: usize, n: usize, pm: f64,
              speed: f64, w: &mut [f32; TAPS]) {
    let i = pm.floor();
    let x = (pm - i) * PHASES as f64;
    let phase = (x as usize).min(PHASES - 1);
    let g = (x - phase as f64) as f32;
    let (a, b) = t.rows(speed, phase);
    for k in 0..TAPS {
        w[k] = a[k] + g * (b[k] - a[k]);
    }
    let j0 = i as i64 - HALF as i64 + 1;
    if j0 >= 0 && (j0 as usize) + TAPS <= n {
        let x = &pcm[(j0 as usize - lo) * ch..(j0 as usize - lo + TAPS) * ch];
        if ch == 2 {
            // (two frames a step: the four lanes L R L R)
            let mut acc = [0f32; 4];
            for (q, xs) in x.chunks_exact(4).enumerate() {
                let (w0, w1) = (w[2 * q], w[2 * q + 1]);
                acc[0] += w0 * xs[0];
                acc[1] += w0 * xs[1];
                acc[2] += w1 * xs[2];
                acc[3] += w1 * xs[3];
            }
            frame[0] = acc[0] + acc[2];
            frame[1] = acc[1] + acc[3];
        } else {
            for (k, xs) in x.chunks_exact(ch).enumerate() {
                for c in 0..ch {
                    frame[c] += w[k] * xs[c];
                }
            }
        }
    } else {
        // at the track's edges: its first and last frames held
        for k in 0..TAPS {
            let j = (j0 + k as i64).clamp(0, n as i64 - 1) as usize;
            for c in 0..ch {
                frame[c] += w[k] * pcm[(j - lo) * ch + c];
            }
        }
    }
}

/// The record's level by its speed while scratching, as a needle's: on a record held still it is silent, and it
/// sounds at its level from FULL_SPEED on (a raised cosine between, followed over SMOOTH_SEC). Without it a record
/// held still sounds the sample under the needle, a constant: touched while stopped, or let go, the step to it and
/// back clicks. Below FULL_SPEED the music is moved under ~30 Hz (1 kHz at 3 %): little of it is heard anyway.
pub struct SpeedGain {
    gain: f32,
    pole: f32,
}

impl SpeedGain {
    pub const FULL_SPEED: f64 = 0.03; // input frames per output frame
    const SMOOTH_SEC: f64 = 0.002;

    pub fn new(rate: f64) -> SpeedGain {
        let ok = check!(rate.is_finite() && rate > 0.0, "a scratch level's rate above 0");
        let rate = if ok { rate } else { crate::ipc::MIN_RATE as f64 };
        SpeedGain { gain: 0.0, pole: (-1.0 / (Self::SMOOTH_SEC * rate)).exp() as f32 }
    }

    /// The record taken in hand: silent until it moves.
    pub fn reset(&mut self) {
        self.gain = 0.0;
    }

    pub fn level(&self) -> f32 {
        self.gain
    }

    /// ``out`` (interleaved, read at ``positions``; ``previous`` the position before the first) by the speed.
    pub fn apply(&mut self, out: &mut [f32], ch: usize, positions: &[f64], previous: f64) {
        // (Power of 10 rule 5) a frame a position, the one before a number: else the block as read, the level kept
        let ok = ch > 0 && out.len() == positions.len() * ch && previous.is_finite();
        if !check!(ok, "a scratch's level applied a frame a position") {
            return;
        }
        let mut last = previous;
        for (frame, &p) in out.chunks_exact_mut(ch).zip(positions) {
            let target = fade_gain(((p - last).abs() / Self::FULL_SPEED) as f32);
            last = p;
            self.gain = target + self.pole * (self.gain - target);
            for v in frame {
                *v *= self.gain;
            }
        }
        // (Power of 10 rule 5) a level that is a number (a position that is none would hold it so for good): else the
        // block silent, the level from silence again
        if !check!(self.gain.is_finite(), "a scratch's level a number") {
            self.gain = 0.0;
            out.fill(0.0);
        }
    }
}

/// The record under the hand while scratching (audioengine/python/dsp.py's ScratchPlatter): the hand's samples
/// followed DELAY late (a jitter buffer), carried on past the last one briefly, smoothed twice.
pub struct Platter {
    rate: f64,
    pole: f64,
    times: Vec<f64>,
    path: Vec<f64>,
    rest: Vec<bool>,
    pixel: f64,
    clock: f64,
    zi: [f64; 2],
    pub position: f64,
    /// The hand's samples followed this late (s): DELAY for the mouse; a jog wheel's steadier messages less.
    pub delay: f64,
}

impl Platter {
    pub const DELAY: f64 = 0.06;
    const EXTRAPOLATE: f64 = 0.02;
    const RATE_SEC: f64 = 0.012;
    const SMOOTH: f64 = 0.008;
    const HISTORY: f64 = 1.0;
    const CLOCK_GAIN: f64 = 0.02;
    const CLOCK_RESYNC: f64 = 0.05;
    const CUT_BATCH: usize = 256;

    /// The samples its history holds without growing: a jog's 2000 messages a second over HISTORY and a
    /// batch more (past it the vectors grow: an allocation on the deck's thread, counted by the x86 tests).
    const SAMPLES_KEPT: usize = 4096;

    pub fn new(rate: f64) -> Platter {
        let ok = check!(rate.is_finite() && rate > 0.0, "a platter's rate above 0");
        let rate = if ok { rate } else { crate::ipc::MIN_RATE as f64 };
        let mut p = Platter {
            rate,
            pole: (-1.0 / (Self::SMOOTH * rate)).exp(),
            times: Vec::with_capacity(Self::SAMPLES_KEPT),
            path: Vec::with_capacity(Self::SAMPLES_KEPT),
            rest: Vec::with_capacity(Self::SAMPLES_KEPT),
            pixel: 0.0,
            clock: 0.0,
            zi: [0.0; 2],
            position: 0.0,
            delay: Self::DELAY,
        };
        p.reset(0.0, 0.0, 0.0);
        p
    }

    pub fn reset(&mut self, pos: f64, now: f64, pixel: f64) {
        if !check!(pos.is_finite() && now.is_finite(), "a record reset to a place and a time that are numbers") {
            return; // (as it was)
        }
        self.times.clear();
        self.times.push(now);
        self.path.clear();
        self.path.push(pos);
        self.rest.clear();
        self.rest.push(true);
        self.pixel = pixel.abs();
        self.clock = now;
        self.zi = [self.pole * pos; 2];
        self.position = pos;
    }

    pub fn set_target(&mut self, pos: f64, at: f64, rest: bool) {
        // a place that is no number: none; a time far ahead of the record's clock (or none): at most
        // its history's span ahead. One far ahead held every later sample at it, never let go of (the history grew
        // with each sample) and never reached (the record still under a moving hand)
        if !pos.is_finite() {
            return;
        }
        let last = *self.times.last().unwrap();
        let at = if at.is_finite() { at.min(self.clock.max(last) + Self::HISTORY) } else { last };
        let at = at.max(last);
        if !check!(at.is_finite(), "a hand's sample at a time that is a number") {
            return; // (not taken)
        }
        self.times.push(at);
        self.path.push(pos);
        self.rest.push(rest);
        // the samples past its history let go of a batch at a time: one at a time, each of a jog's 2000
        // messages a second moved the whole second's history (three vectors) down a place
        let cut = self.times.partition_point(|&t| t < at - Self::HISTORY).min(self.times.len().saturating_sub(2));
        if cut >= Self::CUT_BATCH || (cut > 0 && cut + 2 >= self.times.len()) {
            self.times.drain(..cut);
            self.path.drain(..cut);
            self.rest.drain(..cut);
        }
    }

    fn interp(&self, x: f64) -> f64 {
        let t = &self.times;
        if x <= t[0] {
            return self.path[0];
        }
        let last = t.len() - 1;
        if x >= t[last] {
            return self.path[last];
        }
        let j = t.partition_point(|&v| v <= x); // t[j-1] <= x < t[j]
        let (t0, t1) = (t[j - 1], t[j]);
        if t1 <= t0 {
            return self.path[j];
        }
        self.path[j - 1] + (x - t0) / (t1 - t0) * (self.path[j] - self.path[j - 1])
    }

    /// Input positions of the next ``n`` output frames, the first heard at ``heard_at``.
    pub fn positions(&mut self, n: usize, heard_at: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        self.positions_into(&mut out, n, heard_at);
        out
    }

    /// Positions into ``out`` (cleared first): nothing allocated while its capacity holds ``n``.
    pub fn positions_into(&mut self, out: &mut Vec<f64>, n: usize, heard_at: f64) {
        out.clear();
        // (Power of 10 rule 5) else no correction of its clock (one that is no number would stay so)
        let heard_at = if check!(heard_at.is_finite(), "a platter heard at a time that is a number") {
            heard_at
        } else {
            self.clock
        };
        let error = heard_at - self.clock;
        if error.abs() > Self::CLOCK_RESYNC {
            self.clock = heard_at;
        } else {
            self.clock += Self::CLOCK_GAIN * error;
        }
        let start = self.clock;
        self.clock += n as f64 / self.rate;
        let t_last = *self.times.last().unwrap();
        let mut speed = None;
        if self.times.len() >= 2 && !*self.rest.last().unwrap() {
            let mut j = self.times.len() - 2;
            while j > 0 && self.times[j] > t_last - Self::RATE_SEC {
                j -= 1;
            }
            // over RATE_SEC at the least: a history shorter (the record just grabbed, or put somewhere
            // under the hand) is the record held at its first sample before it. A turn's messages read at once (a USB
            // frame's, the MIDI thread late) are microseconds apart: reckoned over them, right after the jog's top
            // was touched, the speed was 60 M frames a second and the record carried on 20 s before the track's start
            // (deck.rs a_turn_read_at_once_right_after_the_touch_carries_the_record_no_farther_than_the_hand)
            let span = (t_last - self.times[j]).max(Self::RATE_SEC);
            speed = Some((self.path[self.path.len() - 1] - self.path[j]) / span);
        }
        let b = 1.0 - self.pole;
        for k in 0..n {
            let lookup = start + k as f64 / self.rate - self.delay;
            let mut hand = self.interp(lookup);
            if lookup > t_last {
                if let Some(speed) = speed {
                    let mut ahead = speed * (lookup - t_last).min(Self::EXTRAPOLATE);
                    if self.pixel > 0.0 {
                        ahead = ahead.clamp(-self.pixel, self.pixel);
                    }
                    hand += ahead;
                }
            }
            let y0 = b * hand + self.zi[0];
            self.zi[0] = self.pole * y0;
            let y1 = b * y0 + self.zi[1];
            self.zi[1] = self.pole * y1;
            out.push(y1);
        }
        if let Some(&last) = out.last() {
            self.position = last;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sine of ``hz`` (at 44.1 kHz) read at ``speed`` from frame 10 000: its frames, and the exact sine at each place.
    fn sine_read(hz: f64, speed: f64, offset: f64) -> (Vec<f32>, Vec<f64>) {
        let t = ReadTables::new();
        let w = 2.0 * std::f64::consts::PI * hz / 44100.0;
        let pcm: Vec<f32> = (0..400_000).flat_map(|i| { let v = (w * i as f64).sin() as f32; [v, -v] }).collect();
        let pos: Vec<f64> = (0..4000).map(|k| 10_000.0 + offset + speed * k as f64).collect();
        let out = read_at(&t, &pcm, 2, &pos, Some(10_000.0 + offset - speed));
        let exact = pos.iter().map(|p| (w * p).sin()).collect();
        (out, exact)
    }

    fn rms(v: impl Iterator<Item = f64>) -> f64 {
        let (s, n) = v.fold((0.0, 0usize), |(s, n), x| (s + x * x, n + 1));
        (s / n.max(1) as f64).sqrt()
    }

    #[test]
    fn the_reader_keeps_the_music_at_any_speed_its_aliases_out() {
        // a level held: as it is at every speed (each set of taps sums to 1, the spread's mean too)
        let t = ReadTables::new();
        let pcm = vec![0.5f32; 2 * 200_000];
        for speed in [0.3, 1.0, 1.7, 3.0, 9.0, 15.9, 16.0, 40.0, 1000.0, 1e6] {
            let pos: Vec<f64> = (0..300).map(|k| 1000.0 + speed * k as f64).collect();
            for v in read_at(&t, &pcm, 2, &pos, None) {
                assert!((v - 0.5).abs() < 1e-5, "{speed}: {v}");
            }
        }
        // a 1 kHz sine between its frames at 1x and slower: within -60 dB of the sine itself; the channels apart
        for (speed, offset) in [(1.0, 0.37), (0.61, 0.0), (1.0, 0.0)] {
            let (out, exact) = sine_read(1000.0, speed, offset);
            let err = rms(out.chunks(2).zip(&exact).map(|(f, e)| f[0] as f64 - e));
            assert!(err < 1e-3 * rms(exact.iter().copied()), "{speed} {offset}: {err}");
            assert!(out.chunks(2).all(|f| f[0] == -f[1]));
        }
        // 15 kHz read at 3x (past the 7.35 kHz it may keep): 30 dB down at least; 2 kHz at 3x kept (within 1 dB)
        let (out, _) = sine_read(15_000.0, 3.0, 0.25);
        assert!(rms(out.iter().map(|&v| v as f64)) < 0.707 * 0.0316, "{}", rms(out.iter().map(|&v| v as f64)));
        let (out, _) = sine_read(2000.0, 3.0, 0.25);
        let level = rms(out.iter().map(|&v| v as f64)) / 0.707;
        assert!(level > 0.89 && level < 1.0001, "{level}");
        // at the track's edges, positions far out or none a number: its first / last frame held, nothing else
        let ramp: Vec<f32> = (0..2000).flat_map(|i| [i as f32, i as f32]).collect();
        let out = read_at(&t, &ramp, 2, &[-50.0, 0.0, 1999.0, 5000.0, f64::NAN, f64::INFINITY], Some(0.0));
        assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1999.0), "{out:?}");
    }

    #[test]
    #[ignore]
    fn bench_read_at_by_speed() {
        let t = ReadTables::new();
        let n = 48000 * 240;
        let pcm: Vec<f32> = (0..n * 2).map(|i| ((i as f32) * 0.001).sin()).collect();
        for &block in &[110usize, 441] {
            for &v in &[1.0f64, 2.0, 3.0, 4.5, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 1024.0] {
                let mut p = 1000.0;
                let reps = 400;
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    let pos: Vec<f64> = (0..block).map(|k| p + v * (k + 1) as f64).collect();
                    let out = read_at(&t, &pcm, 2, &pos, Some(p));
                    std::hint::black_box(out);
                    p += v * block as f64;
                    if p > (n - 100000) as f64 { p = 1000.0; }
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                println!("block {block} speed {v}: {us:.1} us a block ({:.2} us a frame)", us / block as f64);
            }
        }
    }

    #[test]
    fn a_hands_sample_far_ahead_or_no_number_never_holds_the_record() {
        // a time far ahead held every later sample at it: the history never let go of, the record still
        let mut p = Platter::new(48000.0);
        p.reset(0.0, 10.0, 0.0);
        p.set_target(f64::NAN, 10.001, false);
        p.set_target(5.0, f64::INFINITY, false);
        p.set_target(6.0, 1e9, false);
        assert!(p.path.iter().all(|v| v.is_finite()) && *p.times.last().unwrap() <= 11.0 + 1e-9, "{:?}", p.times);
        for k in 0..10_000 {
            p.set_target(k as f64, 10.0 + k as f64 * 0.001, false);
        }
        // (a second's at most, and a batch to let go of)
        assert!(p.times.len() < 1100 + Platter::CUT_BATCH, "{} samples kept", p.times.len());
        assert_eq!(*p.path.last().unwrap(), 9999.0);
    }

    fn stereo_sine(f: f64, amp: f64, rate: f64, n: usize) -> Vec<f32> {
        (0..n).flat_map(|i| {
            let v = (amp * (2.0 * std::f64::consts::PI * f * i as f64 / rate).sin()) as f32;
            [v, 0.5 * v]
        }).collect()
    }

    #[test]
    fn the_limiter_passes_music_under_the_ceiling_as_it_is_only_late() {
        let rate = 48000.0;
        let mut lim = Limiter::new(rate);
        let d = lim.delay();
        assert_eq!(d, 47); // 1 ms less a frame
        let x = stereo_sine(440.0, 0.9, rate, 4800);
        let mut y = x.clone();
        lim.process(&mut y);
        assert!(y[..2 * d].iter().all(|&v| v == 0.0));
        assert_eq!(&y[2 * d..], &x[..x.len() - 2 * d]);
    }

    #[test]
    fn the_limiter_holds_overs_to_the_ceiling_smoothly_and_recovers() {
        let rate = 48000.0;
        let mut lim = Limiter::new(rate);
        let d = lim.delay();
        // 0.5 s at 0.5, a 200 ms burst at 2.0 (+6 dB over), 1 s at 0.5 again, in blocks as a callback gives them
        let n = |s: f64| (s * rate) as usize;
        let mut x = stereo_sine(100.0, 0.5, rate, n(0.5));
        x.extend(stereo_sine(100.0, 2.0, rate, n(0.2)));
        x.extend(stereo_sine(100.0, 0.5, rate, n(1.0)));
        let mut y = x.clone();
        for block in y.chunks_mut(2 * 256) {
            lim.process(block);
        }
        assert!(y.iter().all(|v| v.abs() <= 1.0));
        // the burst's peaks come out near the ceiling (not pumped far under it), the right side at half the left's
        let burst = &y[2 * (n(0.5) + d)..2 * (n(0.7) + d)];
        let top = burst.iter().step_by(2).fold(0f32, |m, v| m.max(v.abs()));
        assert!(top > 0.95, "{top}");
        // the gain changes smoothly: no sample's ratio to the input jumps between neighbours by more than 1/window
        let gains: Vec<f32> = (n(0.5)..n(0.9)).filter_map(|k| {
            let (xi, yi) = (x[2 * k], y[2 * (k + d)]);
            (xi.abs() > 0.2).then(|| yi / xi)
        }).collect();
        let step = gains.windows(2).map(|g| (g[1] - g[0]).abs()).fold(0f32, f32::max);
        assert!(step < 0.6 / (d + 1) as f32 + 1e-3, "{step}");
        // 1 s after the burst (10 release times): back to the music as it is
        let k = n(1.65);
        assert!((y[2 * (k + d)] - x[2 * k]).abs() < 1e-3);
    }

    #[test]
    fn a_still_record_is_silent_and_a_moving_one_at_its_level() {
        let rate = 48000.0;
        let n = 4800; // 0.1 s
        let mut g = SpeedGain::new(rate);
        // held still on a sample of 0.5 (the constant the reader gives): silent, no step in
        let mut out = vec![0.5f32; n * 2];
        g.apply(&mut out, 2, &vec![1000.0; n], 1000.0);
        assert!(out.iter().all(|v| v.abs() < 1e-6));
        // moved at unity: up to its level within a few ms, smoothly
        let mut out = vec![0.5f32; n * 2];
        let positions: Vec<f64> = (1..=n).map(|k| 1000.0 + k as f64).collect();
        g.apply(&mut out, 2, &positions, 1000.0);
        assert!(out[0].abs() < 0.05);
        assert!((out[2 * 960] - 0.5).abs() < 1e-4); // 20 ms on
        let jumps = out.chunks_exact(2).collect::<Vec<_>>().windows(2).map(|w| (w[1][0] - w[0][0]).abs())
            .fold(0.0f32, f32::max);
        assert!(jumps < 0.01, "{jumps}");
        // stopped again: back to silence
        let mut out = vec![0.5f32; n * 2];
        g.apply(&mut out, 2, &vec![1000.0 + n as f64; n], 1000.0 + n as f64);
        assert!(out[2 * (n - 1)].abs() < 1e-4);
    }
}
