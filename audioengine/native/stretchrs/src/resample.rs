//! The readers: varispeed (5-tap Lagrange) and the Kaiser-windowed sinc read at any positions (the key
//! shift's, keyshift.rs).

use crate::source::{Source, Src, SPAN_MAX};

/// The lowest sample rate read (44.1 kHz).
pub const MIN_RATE: u32 = 44_100;

/// 5-tap Lagrange varispeed: output frame k is the input at ``pos + factor * k`` (taps i0-1 .. i0+3, the
/// edges held), so consecutive calls are seamless.
/// ``source`` from input frame ``pos`` at ``step`` input frames an output frame (above 0) into ``out`` (interleaved,
/// as many frames as it holds): the frames written (fewer at the source's end). Nothing allocated.
pub fn varispeed(source: &dyn Source, pos: f64, step: f64, out: &mut [f32]) -> usize {
    let Some(src) = Src::checked(source) else { return 0 };
    let ch = source.channels();
    varispeed_src(out, src, ch, pos, step)
}

pub(crate) fn varispeed_src<'s>(out: &mut [f32], pcm: impl Into<Src<'s>>, ch: usize, pos: f64, factor: f64) -> usize {
    let pcm: Src = pcm.into();
    // (Power of 10 rule 5) channels, a place and a speed (above 0) that are numbers: else no frames
    let ok = ch > 0 && pos.is_finite() && factor.is_finite() && factor > 0.0;
    if !check!(ok, "a varispeed read at a place and a speed that are numbers") {
        return 0;
    }
    let n = pcm.len() / ch;
    let max_out = out.len() / ch;
    if max_out == 0 || pos >= n as f64 {
        return 0;
    }
    let m = max_out.min(((n as f64 - pos) / factor).ceil() as usize);
    let out = &mut out[..m * ch];
    out.fill(0.0);
    if factor == 1.0 && pos.fract() == 0.0 {
        // (read in pieces: source.rs SPAN_MAX)
        let i = pos as usize;
        for (p, part) in out.chunks_mut(SPAN_MAX * ch).enumerate() {
            let a = (i + p * SPAN_MAX) * ch;
            part.copy_from_slice(&pcm.read(a, a + part.len()));
        }
        return m;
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
    m
}

/// (varispeed's) its output frames from ``k0`` (``out``): the 5-tap Lagrange read at ``pos + factor * k``, the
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
pub(crate) struct ReadTables {
    /// [rate][phase][tap]: the taps of input frames ``i - HALF + 1 + tap`` for a position ``i + phase / PHASES``
    taps: Vec<f32>,
}

impl ReadTables {
    /// The tables (made once a process: ~3 ms of an x86 core each time, made for every stretcher and deck at the
    /// engine's start before; a copy of them each).
    pub(crate) fn new() -> ReadTables {
        Self::shared().clone()
    }

    /// The process's (made at its first use: ``crate::warm``).
    pub(crate) fn shared() -> &'static ReadTables {
        static MADE: std::sync::OnceLock<ReadTables> = std::sync::OnceLock::new();
        MADE.get_or_init(Self::make)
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

/// ``source`` read at fractional input ``positions`` (any order, either direction: a scratch, a short loop),
/// anti-aliased by the speed (each frame's distance from the one before; ``previous``: the position before the first),
/// its edges held, a frame a position into ``out`` (interleaved: as many positions as it holds frames). Nothing
/// allocated (once ``crate::warm`` has made the reader's tables).
pub fn read_at(source: &dyn Source, positions: &[f64], previous: Option<f64>, out: &mut [f32]) {
    let ch = source.channels();
    let Some(src) = Src::checked(source) else {
        out.fill(0.0);
        return;
    };
    let n = check_room(positions.len(), out.len() / ch);
    read_at_src(&mut out[..n * ch], ReadTables::shared(), src, ch, &positions[..n], previous);
    out[n * ch..].fill(0.0);
}

/// The positions read: as many as ``out`` holds frames.
fn check_room(positions: usize, frames: usize) -> usize {
    check!(frames >= positions, "a read's output holding a frame a position");
    positions.min(frames)
}

/// (read_at's) ``out`` a frame a position, ``positions.len() * ch`` samples.
pub(crate) fn read_at_src<'s>(out: &mut [f32], t: &ReadTables, pcm: impl Into<Src<'s>>, ch: usize,
                              positions: &[f64], previous: Option<f64>) {
    let pcm: Src = pcm.into();
    let n = if check!(ch > 0, "a read's channels at least one") { pcm.len() / ch } else { 0 };
    out.fill(0.0);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A slice read (the readers' own test of their arithmetic).
    fn read_at(t: &ReadTables, pcm: &[f32], ch: usize, positions: &[f64], previous: Option<f64>) -> Vec<f32> {
        let mut out = vec![0f32; positions.len() * ch];
        read_at_src(&mut out, t, pcm, ch, positions, previous);
        out
    }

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

}
