//! Sound Color FX: SPACE, DUB ECHO, SWEEP, NOISE, CRUSH and FILTER, one picked at a time on a channel, turned by the
//! channel's COLOR knob (0 - 1; the center, 0.5, leaves the sound as it is) and shaped by the parameter (0 - 1).
//!
//! Each effect is what it does to a signal, measured with test signals (impulses, noise, sines) swept over the knob and
//! the parameter: its filters' frequencies, Qs and gains, its delays, levels and decay times. The tables at the end
//! hold those measurements; between their points the values are interpolated. Below the knob's center an effect is
//! its darker or lower half, above it the brighter or higher one.
//! - SPACE: a reverb after the fader, sent through a band-pass (low below the center, high above it); the knob sets
//!   how much is sent (none near the center) and with the parameter how long it rings, up to an endless hold at the
//!   ends with the parameter full. A feedback delay network of eight lines, damped above a few kHz.
//! - DUB ECHO: an echo after the fader, its time set by the knob (55 - 189 ms below the center, 55 - 150 ms above),
//!   its repeats by the parameter (the time read between samples, which darkens the repeats a little); the repeats band-passed outside the loop (low below the center, high above).
//! - SWEEP: a band-stop below the center, a band-pass above it (fourth-order slopes), its edges set by the knob and
//!   the parameter.
//! - NOISE: band-passed white noise added before the EQ, its band moved by the knob, its level set by the parameter.
//! - CRUSH: the sample rate cut (the knob), the samples' mantissa cut and the steps' ramps (the parameter); above the
//!   center a high-pass after it.
//! - FILTER: a low-pass below the center, a high-pass above it, its resonance the parameter.
//!
//! The tempo plays no part. The knob and the parameter glide (15 ms); an effect picked or let go fades in or out
//! (8 ms); SPACE's and DUB ECHO's tails ring on once they are let go (shortened), until they are out.

use std::f64::consts::{PI, TAU};

/// The effects, by their codes (the mixer's COLOR_TYPE; Off past them).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorType {
    Space = 0,
    DubEcho = 1,
    Sweep = 2,
    Noise = 3,
    Crush = 4,
    Filter = 5,
    Off = 6,
}

/// A place in a channel's strip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    PreEq,     // after the trim, before the EQ
    PostEq,    // after the EQ, before the fader
    PostFader, // after the fader: a tail rings on with it down
}

impl ColorType {
    pub const COUNT: u8 = 6; // the effects (Off past them)
    const ALL: [ColorType; 6] =
        [ColorType::Space, ColorType::DubEcho, ColorType::Sweep, ColorType::Noise, ColorType::Crush, ColorType::Filter];

    /// Where the effect is in the strip: NOISE before the EQ (a kill takes its noise too), SPACE and DUB ECHO after
    /// the fader (their tails ring on with it down), the others between.
    pub fn slot(self) -> Slot {
        match self {
            ColorType::Noise => Slot::PreEq,
            ColorType::Space | ColorType::DubEcho => Slot::PostFader,
            _ => Slot::PostEq,
        }
    }

    pub fn from_code(c: u8) -> ColorType {
        if c < Self::COUNT { Self::ALL[c as usize] } else { ColorType::Off }
    }
}

/// Frames worked on with the same settings (the knob's and the parameter's glide, the filters' coefficients).
const SUB: usize = 16;
/// The glide of the knob and the parameter, and the fade of an effect picked or let go (s).
const GLIDE: f64 = 0.015;
const FADE: f64 = 0.008;
/// A tail below this (its output's peak) for QUIET_S (longer than the longest echo) is out.
const QUIET: f64 = 1e-6;
const QUIET_S: f64 = 0.25;

// ---- building blocks -------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Kind {
    Lp,
    Hp,
    Bp, // its peak at 0 dB
}

/// A biquad's coefficients (a0 = 1).
#[derive(Clone, Copy, Default)]
struct Coef {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Coef {
    /// The textbook bilinear second-order low-, high- and band-pass at ``fc`` (Hz) with ``q``.
    fn rbj(rate: f64, fc: f64, q: f64, kind: Kind) -> Coef {
        let w = TAU * (fc / rate).clamp(1e-6, 0.49);
        let (s, c) = w.sin_cos();
        let al = s / (2.0 * q.max(1e-3));
        let a0 = 1.0 + al;
        let (b0, b1, b2) = match kind {
            Kind::Lp => ((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0),
            Kind::Hp => ((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0),
            Kind::Bp => (al, 0.0, -al),
        };
        Coef { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: -2.0 * c / a0, a2: (1.0 - al) / a0 }
    }
}

/// A biquad's state (transposed direct form II).
#[derive(Clone, Copy, Default)]
struct Biquad {
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    fn run(&mut self, c: &Coef, x: f64) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }
}

/// Biquads in a row.
#[inline]
fn chain(st: &mut [Biquad], c: &[Coef], x: f64) -> f64 {
    st.iter_mut().zip(c).fold(x, |v, (s, c)| s.run(c, v))
}

/// The two sections of a fourth-order low- or high-pass (Qs 0.891 and 1.414 at one frequency).
fn fourth(rate: f64, fc: f64, kind: Kind) -> [Coef; 2] {
    [Coef::rbj(rate, fc, 0.891, kind), Coef::rbj(rate, fc, 1.414, kind)]
}

/// A delay line: the last frames written, read back whole or between two (linear).
struct Ring {
    buf: Vec<f64>,
    mask: usize,
    w: usize,
}

impl Ring {
    fn new(frames: usize) -> Ring {
        let len = (frames + 2).next_power_of_two();
        Ring { buf: vec![0.0; len], mask: len - 1, w: 0 }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
    }

    #[inline]
    fn push(&mut self, v: f64) {
        self.buf[self.w] = v;
        self.w = (self.w + 1) & self.mask;
    }

    /// The frame written ``d`` frames ago (1: the last).
    #[inline]
    fn tap(&self, d: usize) -> f64 {
        self.buf[self.w.wrapping_sub(d) & self.mask]
    }

    #[inline]
    fn frac(&self, d: f64) -> f64 {
        let i = d.floor();
        let f = d - i;
        let a = self.tap(i as usize);
        a + (self.tap(i as usize + 1) - a) * f
    }
}

/// A one-pole glide toward its target, stepped once per SUB frames.
struct Glide {
    v: f64,
    a: f64,
}

impl Glide {
    fn new(v: f64, tau: f64, rate: f64) -> Glide {
        Glide { v, a: (-(SUB as f64) / (tau * rate)).exp() }
    }

    fn step(&mut self, target: f64) -> f64 {
        self.v = target + (self.v - target) * self.a;
        if (self.v - target).abs() < 1e-7 {
            self.v = target;
        }
        self.v
    }
}

/// A uniform white noise (xorshift), -1 - 1.
struct Rand(u32);

impl Rand {
    #[inline]
    fn next(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x as f64 / 2147483648.0 - 1.0
    }
}

/// ``ys`` at ``x`` over the ascending ``xs`` (linear, held at the ends).
fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let i = xs.partition_point(|&v| v <= x) - 1;
    let t = (x - xs[i]) / (xs[i + 1] - xs[i]);
    ys[i] + (ys[i + 1] - ys[i]) * t
}

/// The same over an evenly spaced table from ``x0`` by ``dx``.
fn interp_even(ys: &[f64], x0: f64, dx: f64, x: f64) -> f64 {
    let u = ((x - x0) / dx).clamp(0.0, (ys.len() - 1) as f64);
    let i = (u.floor() as usize).min(ys.len() - 2);
    ys[i] + (ys[i + 1] - ys[i]) * (u - i as f64)
}

fn db_gain(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// Frames of a block: the input (two channels at most) and what the effects add to it.
type Frames = [[f64; 2]; SUB];

/// An effect's share of the output over a sub-block: from ``a0`` to ``a1``.
#[derive(Clone, Copy)]
struct Share {
    a0: f64,
    a1: f64,
    frames: usize,
}

impl Share {
    #[inline]
    fn at(&self, f: usize) -> f64 {
        self.a0 + (self.a1 - self.a0) * (f + 1) as f64 / self.frames as f64
    }
}

// ---- FILTER ----------------------------------------------------------------------------------------------------------

struct Filter {
    rate: f64,
    st: [Biquad; 2],
    low: bool,
    c: Coef,
    gain: f64,
    mix: f64,
}

impl Filter {
    fn new(rate: f64) -> Filter {
        Filter { rate, st: [Biquad::default(); 2], low: true, c: Coef::default(), gain: 1.0, mix: 0.0 }
    }

    fn reset(&mut self) {
        self.st = [Biquad::default(); 2];
    }

    fn set(&mut self, k: f64, p: f64) {
        let d = (k - 0.5).abs();
        let low = k < 0.5;
        if low != self.low {
            self.low = low;
            self.reset();
        }
        let fc = if low {
            interp_even(&FILTER_FC_LP, 0.0, 0.01, k.min(0.49)).exp()
        } else {
            interp_even(&FILTER_FC_HP, 0.51, 0.01, k.max(0.51)).exp()
        };
        self.mix = interp_even(if low { &FILTER_MIX_LP } else { &FILTER_MIX_HP }, 0.0, 0.01, d);
        // the resonance held down where the frequency is low
        let cap = if low { interp_even(&FILTER_PCAP_LP, 0.03, 0.01, k) } else { interp_even(&FILTER_PCAP_HP, 0.59, 0.01, k) };
        let pe = p.min(cap);
        let inv_q = if pe <= 0.5 { 0.5 + 14.0 * (0.5 - pe).powi(2) } else { 0.5 - 0.9365 * (pe - 0.5) };
        self.c = Coef::rbj(self.rate, fc, 1.0 / inv_q, if low { Kind::Lp } else { Kind::Hp });
        // the level brought down as the resonance rises (most at a quarter of each half)
        self.gain = if pe <= 0.5 {
            1.0
        } else {
            let a1 = 0.531 - 1.86 * (k - if low { 0.25 } else { 0.75 }).abs();
            1.0 - (1.0 - a1) * 2.0 * (pe - 0.5)
        };
    }

    fn run(&mut self, x: &Frames, y: &mut Frames, ch: usize, s: Share) {
        for f in 0..s.frames {
            let m = s.at(f) * self.mix;
            for c in 0..ch {
                let v = x[f][c];
                let w = self.st[c].run(&self.c, v);
                y[f][c] += m * (self.gain * w - v);
            }
        }
    }
}

// ---- CRUSH -----------------------------------------------------------------------------------------------------------

struct Crush {
    rate: f64,
    acc: f64,
    from: [f64; 2],
    to: [f64; 2],
    out: [f64; 2],
    j: f64,
    hold: f64,  // frames a sample is held
    ramp: f64,  // frames from one held sample to the next
    bits: i32,  // the mantissa's bits kept (below the leading one); -1: all
    dry: f64,
    high: bool,
    post: [[Biquad; 2]; 2],
    pc: [Coef; 2],
}

impl Crush {
    fn new(rate: f64) -> Crush {
        Crush {
            rate,
            acc: 0.0,
            from: [0.0; 2],
            to: [0.0; 2],
            out: [0.0; 2],
            j: 0.0,
            hold: 1.0,
            ramp: 1.0,
            bits: -1,
            dry: 1.0,
            high: false,
            post: [[Biquad::default(); 2]; 2],
            pc: [Coef::default(); 2],
        }
    }

    fn reset(&mut self) {
        self.acc = 0.0;
        self.from = [0.0; 2];
        self.to = [0.0; 2];
        self.out = [0.0; 2];
        self.j = 0.0;
        self.post = [[Biquad::default(); 2]; 2];
    }

    fn set(&mut self, k: f64, p: f64) {
        let d = (k - 0.5).abs();
        let over = 1.0 + (p - 0.5).max(0.0);
        let r48 = (48.38 * d - 0.19) * over; // at 48 kHz
        self.hold = (r48 * self.rate / 48000.0).max(1.0);
        self.ramp = if p < 0.5 { 1.0 + (self.hold - 1.0) * (1.0 - 2.0 * p) } else { 1.0 };
        let bits = (16.0 * (1.0 - p)).floor() as i32;
        self.bits = if bits <= 6 && r48 >= 10.85 { bits } else { -1 };
        self.dry = interp_even(&CRUSH_DRY, 0.0, 0.01, d);
        let high = k > 0.5;
        if high != self.high {
            self.high = high;
            self.post = [[Biquad::default(); 2]; 2];
        }
        if high {
            // a high-pass and a shelf (its gain 1 at Nyquist) after the crush
            let row = |i: usize| interp_even(&CRUSH_POST[i], 0.525, 0.025, k);
            let (fc, q, fp, fz) = (row(0).exp(), row(1), row(2).exp(), row(3).exp());
            let p1 = (-TAU * fp / self.rate).exp();
            let z1 = (-TAU * fz / self.rate).exp();
            let qp = -3.0 * fc / self.rate;
            let g = (1.0 + p1) * (1.0 + qp) / (1.0 + z1);
            self.pc = [
                Coef::rbj(self.rate, fc, q, Kind::Hp),
                Coef { b0: g, b1: -g * z1, b2: 0.0, a1: -(p1 + qp), a2: p1 * qp },
            ];
        }
    }

    #[inline]
    fn quantize(&self, v: f64) -> f64 {
        if self.bits < 0 || v == 0.0 {
            return v;
        }
        let e = v.abs().log2().floor() as i32 + 1; // v = m 2^e, 0.5 <= |m| < 1
        let scale = 2f64.powi(self.bits + 1 - e);
        (v * scale).trunc() / scale
    }

    fn run(&mut self, x: &Frames, y: &mut Frames, ch: usize, s: Share) {
        for f in 0..s.frames {
            self.acc += 1.0;
            let new = self.acc >= self.hold;
            if new {
                self.acc -= self.hold;
                self.j = 0.0;
            }
            let t = ((self.j + 1.0) / self.ramp).min(1.0);
            self.j += 1.0;
            let m = s.at(f);
            for c in 0..ch {
                if new {
                    self.from[c] = self.out[c];
                    self.to[c] = self.quantize(x[f][c]);
                }
                let v = self.from[c] + (self.to[c] - self.from[c]) * t;
                self.out[c] = v;
                let mut w = v;
                if self.high {
                    w = self.post[c][0].run(&self.pc[0], w);
                    w = self.post[c][1].run(&self.pc[1], w);
                }
                let o = self.dry * x[f][c] + (1.0 - self.dry) * w;
                y[f][c] += m * (o - x[f][c]);
            }
        }
    }
}

// ---- SWEEP -----------------------------------------------------------------------------------------------------------

struct Sweep {
    rate: f64,
    st: [[Biquad; 4]; 2],
    stop: bool, // below the center: a band-stop
    c: [Coef; 4],
    wet: f64,
}

impl Sweep {
    fn new(rate: f64) -> Sweep {
        Sweep { rate, st: [[Biquad::default(); 4]; 2], stop: true, c: [Coef::default(); 4], wet: 0.0 }
    }

    fn reset(&mut self) {
        self.st = [[Biquad::default(); 4]; 2];
    }

    fn set(&mut self, k: f64, p: f64) {
        let stop = k < 0.5;
        if stop != self.stop {
            self.stop = stop;
            self.reset();
        }
        // the table's rows by the knob, its columns by the parameter: ln f1, ln f2, the wet share
        let at = |v: usize| {
            let col: Vec<f64> = (0..SWEEP_K.len()).map(|i| interp_even(&SWEEP[i][v], 0.0, 0.125, p)).collect();
            interp(&SWEEP_K, &col, k)
        };
        let (f1, f2) = (at(0).exp(), at(1).exp());
        self.wet = at(2);
        let (a, b) = if stop {
            (fourth(self.rate, f1, Kind::Lp), fourth(self.rate, f2, Kind::Hp))
        } else {
            (fourth(self.rate, f1, Kind::Hp), fourth(self.rate, f2, Kind::Lp))
        };
        self.c = [a[0], a[1], b[0], b[1]];
    }

    fn run(&mut self, x: &Frames, y: &mut Frames, ch: usize, s: Share) {
        for f in 0..s.frames {
            let m = s.at(f) * self.wet;
            for c in 0..ch {
                let v = x[f][c];
                let st = &mut self.st[c];
                let a = chain(&mut st[0..2], &self.c[0..2], v);
                let o = if self.stop {
                    a + chain(&mut st[2..4], &self.c[2..4], v)
                } else {
                    chain(&mut st[2..4], &self.c[2..4], a)
                };
                y[f][c] += m * (o - v);
            }
        }
    }
}

// ---- NOISE -----------------------------------------------------------------------------------------------------------

struct Noise {
    rate: f64,
    rand: [Rand; 2],
    st: [Biquad; 2],
    c: Coef,
    level: f64,
}

impl Noise {
    fn new(rate: f64, seed: u32) -> Noise {
        let s = seed.max(1);
        Noise {
            rate,
            rand: [Rand(s), Rand(s.wrapping_mul(2654435761).max(1))],
            st: [Biquad::default(); 2],
            c: Coef::default(),
            level: 0.0,
        }
    }

    fn reset(&mut self) {
        self.st = [Biquad::default(); 2];
    }

    fn set(&mut self, k: f64, p: f64) {
        let fc = interp(&NOISE_K, &NOISE_FC, k).exp();
        let q = interp(&NOISE_K, &NOISE_Q, k);
        // the white noise's level (before the band-pass, its peak 0 dB) at the parameter's full; nothing at the center
        let full = db_gain(interp(&NOISE_K, &NOISE_DB, k)) * ((k - 0.5).abs() / 0.025).min(1.0);
        let by_p = if p <= 0.5 { (p / 0.5).powi(2) * db_gain(NOISE_P[0]) } else { db_gain(interp_even(&NOISE_P, 0.5, 0.05, p)) };
        // the same noise per Hz at any rate; uniform noise's deviation is 1 / sqrt 3 of its range
        self.level = full * by_p * (self.rate / 48000.0).sqrt() * 3f64.sqrt();
        self.c = Coef::rbj(self.rate, fc, q, Kind::Bp);
    }

    fn sounds(&self) -> bool {
        self.level > 0.0
    }

    fn run(&mut self, y: &mut Frames, ch: usize, s: Share) {
        for f in 0..s.frames {
            let m = s.at(f) * self.level;
            for c in 0..ch {
                let n = self.st[c].run(&self.c, self.rand[c].next());
                y[f][c] += m * n;
            }
        }
    }
}

// ---- DUB ECHO --------------------------------------------------------------------------------------------------------

/// DUB ECHO's shortest time (ms), near the knob's center.
const ECHO_SHORTEST: f64 = 55.0;

/// A tail's watch: how long its output has been below QUIET.
struct Tail {
    quiet: usize,
    out: usize, // frames below QUIET that make it out
}

impl Tail {
    fn new(rate: f64) -> Tail {
        let out = (QUIET_S * rate) as usize;
        Tail { quiet: out, out }
    }

    fn reset(&mut self) {
        self.quiet = 0;
    }

    fn saw(&mut self, peak: f64, frames: usize) {
        if peak > QUIET { self.quiet = 0 } else { self.quiet = (self.quiet + frames).min(self.out) }
    }

    fn ringing(&self) -> bool {
        self.quiet < self.out
    }
}

struct Echo {
    rate: f64,
    ring: [Ring; 2],
    st: [[Biquad; 2]; 2],
    c: [Coef; 2],
    gain: f64,
    high: bool,
    delay: f64, // frames
    to: f64,
    send: f64,
    feedback: f64,
    fresh: bool, // started again: its time taken at once when it first sends
    tail: Tail,
}

impl Echo {
    fn new(rate: f64) -> Echo {
        let max = (0.2 * rate) as usize + 4;
        let mut e = Echo {
            rate,
            ring: [Ring::new(max), Ring::new(max)],
            st: [[Biquad::default(); 2]; 2],
            c: [Coef::default(); 2],
            gain: 0.0,
            high: false,
            delay: 0.1 * rate,
            to: 0.1 * rate,
            send: 0.0,
            feedback: 0.0,
            fresh: true,
            tail: Tail::new(rate),
        };
        e.side(false);
        e
    }

    fn reset(&mut self) {
        self.ring.iter_mut().for_each(Ring::clear);
        self.st = [[Biquad::default(); 2]; 2];
        self.fresh = true;
        self.tail.reset();
    }

    /// The repeats' band and level: low below the center, high above it.
    fn side(&mut self, high: bool) {
        self.high = high;
        let r = self.rate;
        (self.c, self.gain) = if high {
            ([Coef::rbj(r, 2500.0, 0.707, Kind::Hp), Coef::rbj(r, 12000.0, 0.55, Kind::Lp)], 1.0)
        } else {
            ([Coef::rbj(r, 284.0, 0.707, Kind::Hp), Coef::rbj(r, 2500.0, 0.707, Kind::Lp)], 0.70)
        };
    }

    /// ``picked``: the effect's share (0 - 1: its send).
    fn set(&mut self, k: f64, p: f64, picked: f64) {
        let d = (k - 0.5).abs();
        let fade = interp_even(&ECHO_FADE, 0.0, 0.025, d);
        let high = k > 0.5;
        let ms = interp_even(&ECHO_MS, 0.0, 0.025, k);
        let longest = if high { ECHO_MS[ECHO_MS.len() - 1] } else { ECHO_MS[0] };
        if fade > 0.0 && picked > 0.0 {
            // the time and the band follow the knob while it sends (held as it nears the center)
            if high != self.high {
                self.side(high);
            }
            self.to = ms * self.rate / 1000.0;
            if self.fresh {
                self.fresh = false;
                self.delay = self.to;
            }
        }
        self.send = fade * picked;
        let now = self.to * 1000.0 / self.rate;
        let base = 0.08 * (now - ECHO_SHORTEST).max(0.0) / (longest - ECHO_SHORTEST);
        let half = base + 1.7415 * 0.5;
        let g = if p <= 0.5 { base + 1.7415 * p } else { half + (0.9897 - half) * (2.0 * p - 1.0) };
        // let go: its repeats shortened
        self.feedback = if picked > 0.0 { g } else { g.min(0.5) };
    }

    fn run(&mut self, x: &Frames, y: &mut Frames, ch: usize, frames: usize) {
        let from = self.delay;
        // the time glides (60 ms), frame by frame
        let a = (-(frames as f64) / (0.06 * self.rate)).exp();
        let mut to = self.to + (from - self.to) * a;
        if (to - self.to).abs() < 1e-3 {
            to = self.to;
        }
        self.delay = to;
        let mut peak = 0f64;
        for f in 0..frames {
            let d = from + (to - from) * (f + 1) as f64 / frames as f64;
            for c in 0..ch {
                let r = self.ring[c].frac(d);
                let st = &mut self.st[c];
                let w = self.gain * chain(st, &self.c, r);
                let mut v = self.send * x[f][c] + self.feedback * r;
                if v.abs() < 1e-30 {
                    v = 0.0;
                }
                self.ring[c].push(v);
                y[f][c] += w;
                peak = peak.max(w.abs());
            }
        }
        self.tail.saw(peak, frames);
    }
}

// ---- SPACE -----------------------------------------------------------------------------------------------------------

/// A diffusing all-pass (Schroeder's).
struct Allpass {
    ring: Ring,
    len: usize,
}

impl Allpass {
    const G: f64 = 0.6;

    fn new(len: usize) -> Allpass {
        Allpass { ring: Ring::new(len), len }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let d = self.ring.tap(self.len);
        let v = x + Self::G * d;
        self.ring.push(v);
        d - Self::G * v
    }
}

const LINES: usize = 8;
/// The network's lines (ms): spread, none a multiple of another.
const LINE_MS: [f64; LINES] = [29.7, 37.1, 41.1, 43.7, 53.3, 59.9, 67.1, 79.3];
/// The send's sign into each line (the lines' early parts unlike).
const IN_SIGN: [f64; LINES] = [1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0];
/// The high frequencies' faster decay (dB/s more at 8 kHz), below and above the center.
const SPACE_HF_LOW: f64 = 3.0;
const SPACE_HF_HIGH: f64 = 1.7;
/// Above the center, the share of the send past its high-pass (its low end's floor; in the high-pass's phase there).
const SPACE_LEAK_HIGH: f64 = -0.024;
/// The diffusers (ms), the left's and the right's.
const DIFFUSE_MS: [[f64; 4]; 2] = [[4.77, 3.59, 12.73, 9.31], [5.11, 3.87, 13.61, 9.97]];

struct Space {
    rate: f64,
    pre: [Ring; 2],
    send_st: [[Biquad; 2]; 2],
    send_c: [Coef; 2],
    send_gain: f64,
    leak: f64,
    pre_frames: usize,
    diffuse: [[Allpass; 4]; 2],
    lines: Vec<Ring>,
    len: [usize; LINES],
    lp: [f64; LINES],
    g: [f64; LINES],
    damp: [f64; LINES],
    high: bool,
    send: f64,
    mono: f64,
    wide: f64,
    tail: Tail,
}

impl Space {
    fn new(rate: f64) -> Space {
        let len = LINE_MS.map(|ms| odd_len(ms * rate / 1000.0));
        let pre = (0.03 * rate) as usize + 4;
        let diffuse = DIFFUSE_MS.map(|side| side.map(|ms| Allpass::new(odd_len(ms * rate / 1000.0))));
        let mut s = Space {
            rate,
            pre: [Ring::new(pre), Ring::new(pre)],
            send_st: [[Biquad::default(); 2]; 2],
            send_c: [Coef::default(); 2],
            send_gain: 0.0,
            leak: 0.0,
            pre_frames: 1,
            diffuse,
            lines: len.iter().map(|&l| Ring::new(l)).collect(),
            len,
            lp: [0.0; LINES],
            g: [0.0; LINES],
            damp: [0.0; LINES],
            high: true,
            send: 0.0,
            mono: 1.0,
            wide: 0.0,
            tail: Tail::new(rate),
        };
        s.side(false);
        s
    }

    fn reset(&mut self) {
        self.pre.iter_mut().for_each(Ring::clear);
        self.send_st = [[Biquad::default(); 2]; 2];
        for side in self.diffuse.iter_mut() {
            side.iter_mut().for_each(|a| a.ring.clear());
        }
        self.lines.iter_mut().for_each(Ring::clear);
        self.lp = [0.0; LINES];
        self.tail.reset();
    }

    /// The send's band, level and pre-delay: low below the center, high above it.
    fn side(&mut self, high: bool) {
        if high == self.high {
            return;
        }
        self.high = high;
        let r = self.rate;
        // [the low-pass, the high-pass], the level, the share past the high-pass, the pre-delay (ms)
        let (c, gain, leak, pre_ms) = if high {
            ([Coef::rbj(r, 7004.0, 0.78, Kind::Lp), Coef::rbj(r, 2838.0, 0.75, Kind::Hp)], SPACE_SEND_HIGH, SPACE_LEAK_HIGH, 24.9)
        } else {
            ([Coef::rbj(r, 1025.0, 0.83, Kind::Lp), Coef::rbj(r, 199.0, 0.86, Kind::Hp)], SPACE_SEND_LOW, 0.0, 27.7)
        };
        self.send_c = c;
        self.leak = leak;
        self.send_gain = db_gain(gain);
        self.pre_frames = ((pre_ms * r / 1000.0).round() as usize).max(1);
    }

    fn set(&mut self, k: f64, p: f64, picked: f64) {
        let d = (k - 0.5).abs();
        let fade = interp_even(&SPACE_FADE, 0.0, 0.01, d);
        let high = k > 0.5;
        if fade > 0.0 && picked > 0.0 {
            self.side(high);
        }
        self.send = fade * picked;
        // the decay (dB/s at about 1 kHz): the knob's depth sets how far the parameter takes it from the shortest
        let at = |t: &[f64]| interp_even(t, 0.0, 0.05, k);
        let (r0, rh, r1) = (at(&SPACE_R0), at(&SPACE_RH), at(&SPACE_R1));
        let mut rate_db = if p <= 0.5 { r0 - (r0 - rh) * interp_even(&SPACE_S, 0.0, 0.0625, p) } else { rh + (r1 - rh) * (2.0 * p - 1.0) };
        if picked <= 0.0 {
            rate_db = rate_db.max(r0); // let go: its tail as short as it gets
        }
        let rate_db = rate_db.max(0.02);
        // the high frequencies' faster decay (dB/s more at 8 kHz)
        let extra = if self.high { SPACE_HF_HIGH } else { SPACE_HF_LOW * (p / 0.35).min(1.0) };
        let cw = (TAU * 8000.0 / self.rate).min(PI * 0.98).cos();
        for i in 0..LINES {
            let secs = self.len[i] as f64 / self.rate;
            self.g[i] = db_gain(-rate_db * secs);
            // a one-pole low-pass whose loss at 8 kHz is ``extra`` dB/s over the line
            let g2 = db_gain(-extra * secs).powi(2);
            let b = 1.0 - g2 * cw;
            let den = 1.0 - g2;
            self.damp[i] = if den < 1e-12 { 0.0 } else { (b - (b * b - den * den).max(0.0).sqrt()) / den };
        }
        // the share common to both sides: most where the tail is short
        let corr = interp(&SPACE_CORR_RATE, &SPACE_CORR, rate_db);
        self.mono = corr.sqrt();
        self.wide = (1.0 - corr).sqrt();
    }

    fn run(&mut self, x: &Frames, y: &mut Frames, ch: usize, frames: usize) {
        let mut peak = 0f64;
        let norm = 1.0 / (LINES as f64).sqrt();
        for f in 0..frames {
            // the send: band-passed, delayed, diffused
            let mut dif = [0f64; 2];
            for c in 0..2 {
                let v = x[f][c.min(ch - 1)];
                let st = &mut self.send_st[c];
                let lp = st[0].run(&self.send_c[0], v);
                let u = self.send * self.send_gain * (st[1].run(&self.send_c[1], lp) + self.leak * lp);
                self.pre[c].push(u);
                let mut w = self.pre[c].tap(self.pre_frames);
                for a in self.diffuse[c].iter_mut() {
                    w = a.run(w);
                }
                dif[c] = w;
            }
            // the network: each line damped, scaled, mixed by a Hadamard matrix
            let mut s = [0f64; LINES];
            for i in 0..LINES {
                let v = self.lines[i].tap(self.len[i]);
                self.lp[i] = v + (self.lp[i] - v) * self.damp[i];
                s[i] = self.lp[i] * self.g[i];
            }
            let (mut m, mut l, mut r) = (0.0, 0.0, 0.0);
            for i in 0..LINES {
                let v = self.lines[i].tap(self.len[i]);
                m += v;
                l += if i & 1 == 0 { v } else { -v };
                r += if i & 2 == 0 { v } else { -v };
            }
            hadamard(&mut s);
            for i in 0..LINES {
                let mut v = s[i] * norm + IN_SIGN[i] * 0.5 * dif[i & 1];
                if v.abs() < 1e-30 {
                    v = 0.0;
                }
                self.lines[i].push(v);
            }
            let wet = [
                norm * (self.mono * m + self.wide * l) + SPACE_EARLY * dif[0],
                norm * (self.mono * m + self.wide * r) + SPACE_EARLY * dif[1],
            ];
            for c in 0..ch {
                y[f][c] += wet[c];
                peak = peak.max(wet[c].abs());
            }
        }
        self.tail.saw(peak, frames);
    }
}

/// The nearest odd length (frames, at least 3).
fn odd_len(frames: f64) -> usize {
    (frames.round() as usize).max(3) | 1
}

/// The unnormalized Hadamard transform of eight values, in place.
fn hadamard(v: &mut [f64; LINES]) {
    let mut h = 1;
    while h < LINES {
        for i in (0..LINES).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

// ---- the channel's Color FX ------------------------------------------------------------------------------------------

/// A channel's Sound Color FX: the effect picked, the one fading out, the tails ringing on.
pub struct ColorFx {
    knob: Glide,
    param: Glide,
    share: [f64; 6],
    live: [bool; 6],
    last: ColorType,
    fade_step: f64,
    filter: Filter,
    crush: Crush,
    sweep: Sweep,
    noise: Noise,
    echo: Echo,
    space: Space,
}

impl ColorFx {
    pub fn new(rate: f64, seed: u32) -> ColorFx {
        ColorFx {
            knob: Glide::new(0.5, GLIDE, rate),
            param: Glide::new(0.5, GLIDE, rate),
            share: [0.0; 6],
            live: [false; 6],
            last: ColorType::Off,
            fade_step: SUB as f64 / (FADE * rate),
            filter: Filter::new(rate),
            crush: Crush::new(rate),
            sweep: Sweep::new(rate),
            noise: Noise::new(rate, seed),
            echo: Echo::new(rate),
            space: Space::new(rate),
        }
    }

    /// Whether an effect is still at work (picked, fading out or its tail ringing).
    fn running(&self, e: usize) -> bool {
        self.live[e]
            && (self.share[e] > 0.0
                || match ColorType::ALL[e] {
                    ColorType::Space => self.space.tail.ringing(),
                    ColorType::DubEcho => self.echo.tail.ringing(),
                    _ => false,
                })
    }

    /// Nothing comes out of silence: no tail ringing, no noise.
    pub fn idle(&self) -> bool {
        let noise = ColorType::Noise as usize;
        !(self.live[noise] && self.share[noise] > 0.0 && self.noise.sounds())
            && !(self.live[ColorType::Space as usize] && self.space.tail.ringing())
            && !(self.live[ColorType::DubEcho as usize] && self.echo.tail.ringing())
    }

    /// The effect at work (the one picked last while it runs), else Off.
    pub fn kind(&self) -> ColorType {
        if self.last != ColorType::Off && self.running(self.last as usize) {
            return self.last;
        }
        (0..6).find(|&e| self.running(e)).map_or(ColorType::Off, |e| ColorType::ALL[e])
    }

    /// ``x``: ``n`` frames of ``ch`` channels (the first two worked on) through ``kind`` (Off: only what still rings
    /// or fades), ``knob`` the COLOR knob, ``param`` the parameter. The tempo plays no part.
    #[allow(clippy::too_many_arguments)]
    pub fn process(&mut self, x: &mut [f32], n: usize, ch: usize, kind: ColorType, knob: f64, param: f64, _bpm: f64) {
        if kind != ColorType::Off {
            self.last = kind;
        }
        if ch == 0 {
            return;
        }
        let w = ch.min(2);
        let knob = if knob.is_finite() { knob.clamp(0.0, 1.0) } else { 0.5 };
        let param = if param.is_finite() { param.clamp(0.0, 1.0) } else { 0.5 };
        let mut start = 0;
        while start < n {
            let frames = (n - start).min(SUB);
            let k = self.knob.step(knob);
            let p = self.param.step(param);
            let mut xin: Frames = [[0.0; 2]; SUB];
            for f in 0..frames {
                for c in 0..w {
                    xin[f][c] = x[(start + f) * ch + c] as f64;
                }
            }
            let mut add: Frames = [[0.0; 2]; SUB];
            for e in 0..6 {
                let a0 = self.share[e];
                let target = if kind as usize == e { 1.0 } else { 0.0 };
                let a1 = if target > a0 {
                    (a0 + self.fade_step).min(1.0)
                } else if target < a0 {
                    (a0 - self.fade_step).max(0.0)
                } else {
                    a0
                };
                if a0 == 0.0 && a1 == 0.0 && !self.running(e) {
                    self.live[e] = false;
                    continue;
                }
                if !self.live[e] {
                    self.start(e);
                }
                self.share[e] = a1;
                let s = Share { a0, a1, frames };
                match ColorType::ALL[e] {
                    ColorType::Filter => {
                        self.filter.set(k, p);
                        self.filter.run(&xin, &mut add, w, s);
                    }
                    ColorType::Crush => {
                        self.crush.set(k, p);
                        self.crush.run(&xin, &mut add, w, s);
                    }
                    ColorType::Sweep => {
                        self.sweep.set(k, p);
                        self.sweep.run(&xin, &mut add, w, s);
                    }
                    ColorType::Noise => {
                        self.noise.set(k, p);
                        self.noise.run(&mut add, w, s);
                    }
                    ColorType::DubEcho => {
                        self.echo.set(k, p, a1);
                        self.echo.run(&xin, &mut add, w, frames);
                    }
                    ColorType::Space => {
                        self.space.set(k, p, a1);
                        self.space.run(&xin, &mut add, w, frames);
                    }
                    ColorType::Off => {}
                }
            }
            for f in 0..frames {
                for c in 0..w {
                    x[(start + f) * ch + c] = (xin[f][c] + add[f][c]) as f32;
                }
            }
            start += frames;
        }
    }

    /// An effect started again: its state cleared.
    fn start(&mut self, e: usize) {
        self.live[e] = true;
        match ColorType::ALL[e] {
            ColorType::Filter => self.filter.reset(),
            ColorType::Crush => self.crush.reset(),
            ColorType::Sweep => self.sweep.reset(),
            ColorType::Noise => self.noise.reset(),
            ColorType::DubEcho => self.echo.reset(),
            ColorType::Space => self.space.reset(),
            ColorType::Off => {}
        }
    }
}

// ---- the measurements ---------------------------------------------------------------------------------------------
/// FILTER below the center: ln of the low-pass's frequency (Hz), the knob 0 - 0.49 by 0.01.
const FILTER_FC_LP: [f64; 50] = [4.60515, 4.60668, 4.61728, 4.6496, 4.70514, 4.78946, 4.90251, 5.05587, 5.21554, 5.38809, 5.56788, 5.76859, 5.95015, 6.12855, 6.30236, 6.47074, 6.6492, 6.80512, 6.95505, 7.09912, 7.25105, 7.38345, 7.51063, 7.63283, 7.76174, 7.87413, 7.98212, 8.08588, 8.18554, 8.29056, 8.38198, 8.46961, 8.55353, 8.64163, 8.71796, 8.79077, 8.8601, 8.93243, 8.99465, 9.05358, 9.10931, 9.16193, 9.21631, 9.26268, 9.30624, 9.3471, 9.3891, 9.42472, 9.45804, 9.48917];
/// FILTER above the center: ln of the high-pass's frequency (Hz), the knob 0.51 - 1 by 0.01.
const FILTER_FC_HP: [f64; 50] = [3.01738, 3.02698, 3.06979, 3.15421, 3.30045, 3.47703, 3.68367, 3.90745, 4.16112, 4.39065, 4.61465, 4.83182, 5.03634, 5.25328, 5.44082, 5.61936, 5.78934, 5.96706, 6.1208, 6.26765, 6.4081, 6.55547, 6.68438, 6.8079, 6.92649, 7.04072, 7.16112, 7.267, 7.36905, 7.4677, 7.57219, 7.66405, 7.75297, 7.83904, 7.93053, 8.01101, 8.08887, 8.16444, 8.23757, 8.31532, 8.38365, 8.44981, 8.51384, 8.5818, 8.64133, 8.69883, 8.75443, 8.81319, 8.8646, 8.91405];
/// FILTER's wet share by the knob's distance from the center (0 - 0.13 by 0.01), below it.
const FILTER_MIX_LP: [f64; 14] = [0.0, 0.003, 0.029, 0.081, 0.159, 0.275, 0.408, 0.533, 0.617, 0.708, 0.792, 0.875, 0.958, 1.0];
/// The same above it.
const FILTER_MIX_HP: [f64; 14] = [0.0, 0.002, 0.026, 0.077, 0.154, 0.268, 0.4, 0.525, 0.608, 0.7, 0.783, 0.867, 0.95, 1.0];
/// FILTER's parameter held under this (its resonance) where the frequency is low: the knob 0.03 - 0.10 by 0.01.
const FILTER_PCAP_LP: [f64; 8] = [0.173, 0.197, 0.236, 0.295, 0.394, 0.66, 0.823, 1.0];
/// The same, the knob 0.59 - 0.65 by 0.01.
const FILTER_PCAP_HP: [f64; 7] = [0.173, 0.216, 0.29, 0.391, 0.693, 0.932, 1.0];
/// CRUSH above the center, the knob 0.525 - 1 by 0.025: ln of the high-pass's frequency (Hz), its Q, ln of the shelf's
/// pole and zero (Hz).
const CRUSH_POST: [[f64; 20]; 4] = [
    [4.51008, 4.80671, 5.06877, 5.28123, 5.48524, 5.70129, 5.91604, 6.12157, 6.33393, 6.53671, 6.74574, 6.94445, 7.14871, 7.3495, 7.53906, 7.73154, 7.91159, 8.09294, 8.26088, 8.42815],
    [1.02487, 1.55163, 1.82664, 2.12943, 2.28129, 2.33585, 2.3725, 2.40981, 2.44992, 2.49098, 2.54353, 2.60479, 2.67903, 2.76947, 2.86599, 2.98119, 3.09688, 3.21705, 3.32062, 3.39783],
    [4.27621, 4.22276, 4.33284, 4.24685, 4.4217, 4.63754, 4.83941, 5.03019, 5.23246, 5.45202, 5.66109, 5.86742, 6.08383, 6.29603, 6.50264, 6.71329, 6.91651, 7.12367, 7.3242, 7.52828],
    [4.67984, 4.70872, 4.99246, 5.06155, 5.15268, 5.36625, 5.57673, 5.77774, 5.98901, 6.20522, 6.42037, 6.62942, 6.84895, 7.06626, 7.27835, 7.49702, 7.70915, 7.92967, 8.14569, 8.37148],
];
/// CRUSH's dry share by the knob's distance from the center (0 - 0.12 by 0.01).
const CRUSH_DRY: [f64; 13] = [1.0, 1.0, 1.0, 0.92, 0.8, 0.72, 0.65, 0.53, 0.42, 0.35, 0.28, 0.14, 0.0];
/// SWEEP's knob points (the rows of SWEEP).
const SWEEP_K: [f64; 46] = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.36, 0.37, 0.38, 0.39, 0.4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.4999, 0.5001, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0];
/// SWEEP by the knob (SWEEP_K) and the parameter (0 - 1 by 0.125): ln of the lower edge (Hz), ln of the upper edge
/// (Hz), the wet share.
#[allow(clippy::approx_constant)] // measured values (one lower edge's ln is 2.3026), not ln 10
const SWEEP:[[[f64; 9]; 3]; 46] = [
    [[3.9123, 3.9686, 4.4441, 4.9188, 5.3932, 5.7375, 6.0846, 6.4316, 6.7781], [7.9018, 8.358, 8.7881, 9.1658, 9.3492, 9.3492, 9.3492, 9.3492, 9.3492], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[3.9123, 4.1523, 4.6273, 5.1023, 5.5765, 5.9209, 6.2679, 6.6147, 6.961], [7.7222, 8.184, 8.6266, 9.0282, 9.3492, 9.3492, 9.3492, 9.3492, 9.3492], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[3.9124, 4.3511, 4.8256, 5.3009, 5.7749, 6.1193, 6.4662, 6.8127, 7.1586], [7.5265, 7.9926, 8.4452, 8.8673, 9.2305, 9.3492, 9.3492, 9.3492, 9.3492], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[4.0907, 4.5659, 5.0406, 5.5159, 5.9899, 6.3342, 6.6809, 7.0271, 7.3722], [7.3134, 7.7827, 8.2428, 8.6816, 9.075, 9.3156, 9.3492, 9.3492, 9.3492], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[4.3291, 4.8031, 5.2784, 5.7534, 6.2273, 6.5714, 6.9178, 7.2634, 7.6072], [7.0773, 7.5487, 8.0145, 8.4661, 8.8853, 9.1544, 9.3492, 9.3492, 9.3492], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[4.5791, 5.0538, 5.529, 6.004, 6.4777, 6.8216, 7.1674, 7.5118, 7.8535], [6.8275, 7.3005, 7.7698, 8.2304, 8.6691, 8.9622, 9.2225, 9.3492, 9.3492], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[4.843, 5.3184, 5.7933, 6.2682, 6.7417, 7.0851, 7.4299, 7.7723, 8.1102], [6.5636, 7.0375, 7.5093, 7.9757, 8.4281, 8.7397, 9.028, 9.2781, 9.3492], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[5.1104, 5.5852, 6.06, 6.5347, 7.0078, 7.3502, 7.6934, 8.0326, 8.3642], [6.2969, 6.7715, 7.2449, 7.7147, 8.1758, 8.4999, 8.8092, 9.0897, 9.3295], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[5.1602, 5.6356, 6.1105, 6.5852, 7.0581, 7.4004, 7.7432, 8.0816, 8.4117], [6.2466, 6.721, 7.1944, 7.6649, 8.1272, 8.4532, 8.7655, 9.051, 9.2974], [1.0, 1.0, 1.0, 0.99997, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[5.2152, 5.6906, 6.1651, 6.6397, 7.1124, 7.4546, 7.7968, 8.1342, 8.4625], [6.1917, 6.6662, 7.1402, 7.6111, 8.0746, 8.4023, 8.7178, 9.0084, 9.2616], [1.0, 1.0, 1.0, 0.99998, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[5.2618, 5.7369, 6.2126, 6.6873, 7.1598, 7.5018, 7.8438, 8.1809, 8.5092], [6.1457, 6.6198, 7.0931, 7.5642, 8.0285, 8.3577, 8.6754, 8.9694, 9.2274], [0.96358, 0.9631, 0.96159, 0.96128, 0.96131, 0.96161, 0.96139, 0.96093, 0.96011]],
    [[5.3345, 5.8077, 6.2808, 6.7547, 7.2269, 7.5689, 7.9103, 8.246, 8.5708], [6.0745, 6.5496, 7.0251, 7.4974, 7.9628, 8.2933, 8.614, 8.9132, 9.1792], [0.84281, 0.84391, 0.84616, 0.8469, 0.84674, 0.84619, 0.84532, 0.84395, 0.8421]],
    [[5.389, 5.8622, 6.3359, 6.8099, 7.2818, 7.6231, 7.9633, 8.2969, 8.6182], [6.0203, 6.4952, 6.97, 7.4425, 7.9089, 8.241, 8.5646, 8.8684, 9.1411], [0.73473, 0.73595, 0.73751, 0.7381, 0.7381, 0.73787, 0.73757, 0.73713, 0.73669]],
    [[5.4303, 5.9033, 6.3776, 6.8517, 7.3233, 7.6642, 8.0037, 8.3361, 8.6554], [5.9799, 6.4541, 6.9284, 7.401, 7.868, 8.2012, 8.5265, 8.8333, 9.1104], [0.64463, 0.64547, 0.64603, 0.64632, 0.64638, 0.64631, 0.64624, 0.64607, 0.6459]],
    [[5.4663, 5.9384, 6.4129, 6.8872, 7.3587, 7.6992, 8.0382, 8.3695, 8.6868], [5.9455, 6.4187, 6.893, 7.3656, 7.8331, 8.167, 8.4937, 8.8028, 9.0832], [0.55715, 0.55755, 0.55788, 0.55782, 0.5579, 0.55796, 0.55795, 0.558, 0.55803]],
    [[5.4854, 5.9599, 6.4343, 6.9085, 7.3805, 7.7207, 8.06, 8.3898, 8.7076], [5.9212, 6.3958, 6.87, 7.3435, 7.8113, 8.1464, 8.4733, 8.7843, 9.0676], [0.4853, 0.48496, 0.48539, 0.48601, 0.48596, 0.48554, 0.48483, 0.48652, 0.48596]],
    [[5.5067, 5.978, 6.4527, 6.927, 7.398, 7.7382, 8.0765, 8.4064, 8.7211], [5.9069, 6.3788, 6.8536, 7.3263, 7.7943, 8.129, 8.4573, 8.769, 9.0536], [0.41746, 0.41705, 0.41735, 0.41717, 0.41743, 0.41738, 0.4174, 0.41756, 0.41771]],
    [[5.5237, 5.9946, 6.4678, 6.9421, 7.4133, 7.753, 8.0908, 8.42, 8.7335], [5.8914, 6.3644, 6.8383, 7.311, 7.7793, 8.1142, 8.4429, 8.7555, 9.0417], [0.34294, 0.34312, 0.34351, 0.34328, 0.3435, 0.34347, 0.34348, 0.34349, 0.34355]],
    [[5.5374, 6.0077, 6.4804, 6.9543, 7.4255, 7.765, 8.1025, 8.4311, 8.7437], [5.8793, 6.3523, 6.8258, 7.2987, 7.7671, 8.1021, 8.4312, 8.7446, 9.0319], [0.25849, 0.25881, 0.25913, 0.25906, 0.25914, 0.25915, 0.25912, 0.25908, 0.25906]],
    [[5.5452, 6.0153, 6.4873, 6.9609, 7.4322, 7.7715, 8.1089, 8.4371, 8.7491], [5.8727, 6.3457, 6.819, 7.2919, 7.7603, 8.0954, 8.4247, 8.7384, 9.0264], [0.18061, 0.18088, 0.18115, 0.18116, 0.18117, 0.18118, 0.18113, 0.18108, 0.18104]],
    [[5.5489, 6.0189, 6.49, 6.9634, 7.4346, 7.7739, 8.1112, 8.4391, 8.7507], [5.8706, 6.3435, 6.8165, 7.2893, 7.7577, 8.0928, 8.4221, 8.7358, 9.0241], [0.10222, 0.10238, 0.10258, 0.10261, 0.1026, 0.1026, 0.10256, 0.10252, 0.10248]],
    [[5.5488, 6.0186, 6.4886, 6.9618, 7.4328, 7.7722, 8.1093, 8.4372, 8.7487], [5.8728, 6.3457, 6.8183, 7.2909, 7.7592, 8.0941, 8.4232, 8.7368, 9.0248], [0.023609, 0.023644, 0.023703, 0.023714, 0.023712, 0.023711, 0.023699, 0.023685, 0.023672]],
    [[5.5488, 6.0186, 6.4886, 6.9618, 7.4328, 7.7722, 8.1093, 8.4372, 8.7487], [5.8728, 6.3457, 6.8183, 7.2909, 7.7592, 8.0941, 8.4232, 8.7368, 9.0248], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    [[3.08, 3.115, 3.1553, 3.2037, 3.2765, 3.3661, 3.4765, 3.6173, 3.7825], [9.4566, 9.4604, 9.4666, 9.4764, 9.4914, 9.5067, 9.5271, 9.5535, 9.5863], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    [[3.08, 3.115, 3.1553, 3.2037, 3.2765, 3.3661, 3.4765, 3.6173, 3.7825], [9.4566, 9.4604, 9.4666, 9.4764, 9.4914, 9.5067, 9.5271, 9.5535, 9.5863], [0.015554, 0.015531, 0.015528, 0.015548, 0.015575, 0.015581, 0.0156, 0.015618, 0.01564]],
    [[3.0487, 3.1495, 3.2251, 3.364, 3.5535, 3.7235, 3.9268, 4.1606, 4.4197], [9.4275, 9.4384, 9.4556, 9.481, 9.5176, 9.5523, 9.5942, 9.6422, 9.6939], [0.09326, 0.0929, 0.093152, 0.0932, 0.093365, 0.093538, 0.093546, 0.093599, 0.093546]],
    [[2.3026, 3.2867, 3.4764, 3.5744, 3.7512, 3.9926, 4.2677, 4.4894, 4.7709], [9.4117, 9.4298, 9.4491, 9.503, 9.5577, 9.6114, 9.683, 9.7553, 9.8105], [0.5664, 0.57008, 0.57458, 0.58013, 0.58161, 0.58208, 0.58334, 0.58323, 0.57938]],
    [[2.9499, 3.2922, 3.6404, 3.7916, 4.0966, 4.2971, 4.5762, 4.8828, 5.1888], [9.3108, 9.3315, 9.3824, 9.4529, 9.5266, 9.5979, 9.6697, 9.7414, 9.7975], [0.54273, 0.54706, 0.5545, 0.55192, 0.55672, 0.55318, 0.55213, 0.55103, 0.54876]],
    [[3.0333, 3.2924, 3.6466, 3.9169, 4.2299, 4.5225, 4.8087, 5.1314, 5.4566], [9.2548, 9.3054, 9.3608, 9.4479, 9.5408, 9.6137, 9.6872, 9.7582, 9.8144], [0.51707, 0.51574, 0.52093, 0.51977, 0.51921, 0.52159, 0.51982, 0.51932, 0.51908]],
    [[3.0663, 3.2996, 3.6337, 4.0084, 4.3711, 4.645, 4.9736, 5.29, 5.6191], [9.2345, 9.2896, 9.364, 9.4566, 9.5653, 9.6406, 9.7136, 9.7836, 9.8377], [0.47443, 0.47446, 0.474, 0.47509, 0.47406, 0.47372, 0.47706, 0.47497, 0.47609]],
    [[3.0913, 3.3508, 3.6878, 4.063, 4.4735, 4.7824, 5.1078, 5.4372, 5.7716], [9.183, 9.2555, 9.35, 9.4637, 9.5851, 9.6695, 9.7444, 9.8075, 9.8582], [0.47572, 0.47474, 0.47521, 0.47477, 0.47286, 0.47309, 0.47543, 0.47511, 0.47508]],
    [[3.1538, 3.4296, 3.7929, 4.1952, 4.6241, 4.9448, 5.2762, 5.6112, 5.95], [9.0879, 9.1876, 9.3042, 9.4413, 9.5804, 9.6724, 9.7516, 9.8155, 9.8633], [0.56965, 0.55981, 0.56526, 0.56553, 0.56511, 0.56513, 0.566, 0.56742, 0.57143]],
    [[3.2245, 3.5596, 3.9393, 4.36, 4.7983, 5.1266, 5.4629, 5.8027, 6.1469], [8.9453, 9.0735, 9.2294, 9.4011, 9.5644, 9.6669, 9.7518, 9.8176, 9.8664], [0.68521, 0.68403, 0.68349, 0.68064, 0.6796, 0.67982, 0.68111, 0.68374, 0.68849]],
    [[3.2708, 3.6445, 4.0413, 4.4789, 4.9287, 5.2627, 5.603, 5.9452, 6.2891], [8.8031, 8.9703, 9.1664, 9.3711, 9.5564, 9.6676, 9.7566, 9.8239, 9.8732], [0.77767, 0.77748, 0.77638, 0.77415, 0.77337, 0.77374, 0.77508, 0.77722, 0.77921]],
    [[3.3085, 3.7068, 4.1303, 4.5839, 5.0443, 5.3829, 5.7259, 6.0695, 6.414], [8.6272, 8.8498, 9.097, 9.3408, 9.5501, 9.6699, 9.7625, 9.8306, 9.8797], [0.8649, 0.86467, 0.8641, 0.86287, 0.8626, 0.863, 0.86387, 0.86478, 0.86535]],
    [[3.3481, 3.7679, 4.2194, 4.6865, 5.1557, 5.4977, 5.8429, 6.1882, 6.5339], [8.3852, 8.692, 9.0092, 9.3028, 9.5403, 9.6698, 9.7664, 9.8356, 9.8848], [0.94978, 0.94971, 0.94957, 0.94922, 0.94924, 0.94944, 0.94963, 0.94976, 0.94983]],
    [[3.3969, 3.8395, 4.3104, 4.7896, 5.2654, 5.6106, 5.958, 6.3052, 6.6536], [8.0239, 8.4751, 8.8942, 9.2526, 9.5249, 9.666, 9.7678, 9.8389, 9.8882], [1.0, 1.0, 1.0, 0.99989, 0.99998, 0.99999, 1.0, 1.0, 1.0]],
    [[3.4419, 3.8889, 4.3612, 4.8405, 5.3163, 5.6613, 6.0088, 6.3558, 6.7044], [7.9747, 8.428, 8.8518, 9.2181, 9.5002, 9.6479, 9.7551, 9.8301, 9.8821], [1.0, 1.0, 1.0, 0.99991, 0.99998, 1.0, 1.0, 1.0, 1.0]],
    [[3.4622, 3.936, 4.413, 4.8889, 5.3641, 5.7093, 6.0565, 6.4036, 6.7503], [7.929, 8.3842, 8.8119, 9.1856, 9.4765, 9.6304, 9.7427, 9.8215, 9.8761], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[3.7157, 4.1926, 4.6682, 5.1447, 5.6196, 5.9643, 6.3115, 6.6583, 7.0045], [7.6791, 8.142, 8.587, 8.9937, 9.3314, 9.521, 9.6641, 9.7665, 9.838], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[3.9986, 4.4751, 4.9512, 5.4273, 5.9021, 6.2465, 6.5934, 6.9398, 7.2853], [7.4004, 7.8682, 8.3256, 8.7583, 9.1402, 9.3693, 9.5512, 9.686, 9.7819], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[4.3106, 4.7864, 5.2629, 5.7387, 6.2127, 6.557, 6.9034, 7.249, 7.593], [7.0914, 7.5627, 8.0282, 8.4793, 8.8972, 9.1647, 9.3908, 9.5675, 9.6978], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[4.6514, 5.1279, 5.6037, 6.0791, 6.5529, 6.8967, 7.2423, 7.5863, 7.927], [6.7518, 7.2252, 7.6954, 8.1581, 8.6015, 8.9006, 9.1696, 9.3947, 9.5705], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[4.9856, 5.4617, 5.9371, 6.412, 6.8853, 7.2283, 7.5723, 7.9133, 8.2481], [6.4187, 6.8931, 7.3664, 7.8351, 8.2927, 8.6118, 8.9123, 9.1797, 9.4029], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[5.2572, 5.7327, 6.2077, 6.6823, 7.1549, 7.4967, 7.8386, 8.1751, 8.5018], [6.1472, 6.6235, 7.0973, 7.5689, 8.0332, 8.3623, 8.6801, 8.9744, 9.233], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
    [[5.3664, 5.8422, 6.317, 6.7915, 7.2636, 7.6048, 7.9454, 8.2794, 8.6015], [6.0371, 6.514, 6.9886, 7.4607, 7.9269, 8.2589, 8.582, 8.885, 9.1561], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]],
];
/// NOISE's knob points.
const NOISE_K: [f64; 41] = [0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45, 0.475, 0.5, 0.525, 0.55, 0.575, 0.6, 0.625, 0.65, 0.675, 0.7, 0.725, 0.75, 0.775, 0.8, 0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975, 1.0];
/// ln of its band's center (Hz).
const NOISE_FC: [f64; 41] = [4.60753, 4.85832, 5.10856, 5.36488, 5.61462, 5.87209, 6.12519, 6.37512, 6.63092, 6.87335, 7.12825, 7.36738, 7.61441, 7.84887, 8.08637, 8.31894, 8.53584, 8.75104, 8.94739, 9.19991, 7.01052, 4.82114, 5.07828, 5.32486, 5.58494, 5.83204, 6.09512, 6.34698, 6.59315, 6.84384, 7.08922, 7.33944, 7.57693, 7.82115, 8.05891, 8.2834, 8.50996, 8.71762, 8.92146, 9.14549, 9.41621];
/// Its band's Q.
const NOISE_Q: [f64; 41] = [10.2002, 8.64647, 7.3419, 6.83477, 6.84569, 6.42626, 6.67402, 6.96022, 6.90971, 6.47176, 6.34877, 6.39364, 6.05505, 5.75789, 5.27695, 4.73274, 4.20496, 3.62726, 3.06752, 1.78135, 4.63801, 7.49466, 6.83835, 6.80633, 6.77934, 6.49581, 6.58369, 7.05852, 6.88648, 6.52883, 6.32266, 6.42181, 6.07279, 5.77587, 5.33468, 4.82342, 4.28775, 3.75385, 3.18779, 2.06363, 1.11463];
/// The white noise's level before the band-pass (dB), the parameter full (faded to nothing at the center).
const NOISE_DB: [f64; 41] = [29.9135, 28.0888, 26.19, 25.0747, 24.5512, 23.4253, 23.1048, 22.4072, 20.9988, 19.0937, 17.4128, 15.9503, 13.767, 11.5296, 8.71493, 5.4151, -0.740836, -9.52024, -21.8489, -45.2427, -60.0, -13.8867, 5.18855, 14.1402, 19.3272, 21.3844, 20.7675, 20.5724, 19.4669, 18.0721, 16.8618, 15.8995, 14.2429, 12.4541, 10.3049, 7.90386, 5.17034, 2.26547, -1.07851, -4.7487, -8.95229];
/// Its level by the parameter (0.5 - 1 by 0.05; dB from the full); below 0.5 the square of the parameter.
const NOISE_P: [f64; 11] = [-21.55, -19.05, -16.66, -14.35, -12.04, -9.86, -7.69, -5.66, -3.64, -1.82, 0.0];
/// DUB ECHO's time (ms) by the knob (0 - 1 by 0.025).
const ECHO_MS: [f64; 41] = [189.0, 180.336, 171.673, 161.565, 152.901, 142.793, 134.129, 125.465, 115.358, 106.694, 96.5863, 87.9225, 79.2585, 69.1508, 60.4871, 55.0113, 55.0113, 55.0113, 55.0113, 55.0112, 55.0112, 55.0112, 55.0113, 55.0113, 55.0113, 55.0113, 58.89, 65.0323, 72.1983, 78.3404, 84.4827, 91.6488, 97.791, 104.957, 111.099, 117.241, 124.407, 130.55, 137.715, 143.858, 150.0];
/// DUB ECHO's send by the knob's distance from the center (0 - 0.2 by 0.025).
const ECHO_FADE: [f64; 9] = [0.0, 0.0, 0.029, 0.23, 0.402, 0.575, 0.776, 0.948, 1.0];
/// SPACE's decay (dB/s, about 1 kHz) by the knob (0 - 1 by 0.05), the parameter 0.
const SPACE_R0: [f64; 21] = [25.2462, 25.2462, 25.2462, 25.2462, 25.2462, 25.2462, 25.2462, 25.2462, 25.2462, 25.2462, 25.7105, 26.1749, 26.1749, 26.1749, 26.1749, 26.1749, 26.1749, 26.1749, 26.1749, 26.1749, 26.1749];
/// The same, the parameter 0.5.
const SPACE_RH: [f64; 21] = [3.29082, 3.58855, 4.55509, 6.25817, 8.76576, 11.9905, 16.1029, 20.0047, 23.7208, 25.2387, 25.3409, 25.4432, 23.19, 19.2198, 14.8427, 11.0086, 7.83054, 5.37683, 3.78977, 2.83599, 2.55134];
/// The same, the parameter 1.
const SPACE_R1: [f64; 21] = [0.909519, 1.30464, 2.18554, 3.89639, 6.50332, 9.94261, 14.2104, 19.2164, 23.3223, 25.359, 25.3671, 25.3752, 22.9782, 18.4157, 13.2227, 8.97593, 5.70681, 3.1765, 1.6343, 0.549284, 0.167426];
/// How far the parameter (0 - 0.5 by 0.0625) takes the decay from the parameter 0's to 0.5's.
const SPACE_S: [f64; 9] = [0.0, 0.0301905, 0.0875991, 0.173212, 0.302307, 0.465594, 0.650693, 0.823863, 1.0];
/// The decays (dB/s) of SPACE_CORR.
const SPACE_CORR_RATE: [f64; 12] = [0.17, 0.91, 1.63, 2.2, 3.9, 6.5, 10.0, 14.2, 19.4, 23.0, 25.0, 26.2];
/// The two sides' correlation (a mono input) by the decay.
const SPACE_CORR: [f64; 12] = [0.22, 0.23, 0.25, 0.25, 0.29, 0.35, 0.42, 0.51, 0.62, 0.72, 0.8, 0.81];
/// SPACE's send by the knob's distance from the center (0 - 0.16 by 0.01).
const SPACE_FADE: [f64; 17] = [0.0, 0.0, 0.0, 0.0, 0.0416869, 0.133352, 0.216272, 0.301995, 0.384592, 0.47863, 0.562341, 0.645654, 0.724436, 0.812831, 0.901571, 0.988553, 1.0];
/// SPACE's send levels (dB) below and above the center, and its diffused share in the output.
const SPACE_SEND_LOW: f64 = -1.3;
const SPACE_SEND_HIGH: f64 = 1.7;
const SPACE_EARLY: f64 = 0.3;

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 48000.0;

    fn sine(hz: f64, frames: usize) -> Vec<f32> {
        (0..frames).flat_map(|i| {
            let v = (0.25 * (TAU * hz * i as f64 / RATE).sin()) as f32;
            [v, v]
        }).collect()
    }

    /// ``x`` (stereo) through ``kind`` in blocks of 256 frames.
    fn run(fx: &mut ColorFx, x: &mut [f32], kind: ColorType, knob: f64, param: f64) {
        for b in x.chunks_mut(512) {
            let n = b.len() / 2;
            fx.process(b, n, 2, kind, knob, param, 120.0);
        }
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
    }

    #[test]
    fn codes_and_places() {
        assert_eq!(ColorType::from_code(4), ColorType::Crush);
        assert_eq!(ColorType::from_code(6), ColorType::Off);
        assert_eq!(ColorType::from_code(200), ColorType::Off);
        assert_eq!(ColorType::Off as u8, ColorType::COUNT);
        assert_eq!(ColorType::Noise.slot(), Slot::PreEq);
        assert_eq!(ColorType::DubEcho.slot(), Slot::PostFader);
        assert_eq!(ColorType::Filter.slot(), Slot::PostEq);
    }

    /// At the knob's center every effect leaves the sound as it is and adds nothing.
    #[test]
    fn center_is_the_sound_itself() {
        for kind in ColorType::ALL {
            let mut fx = ColorFx::new(RATE, 7);
            let x = sine(997.0, 24000);
            let mut y = x.clone();
            run(&mut fx, &mut y, kind, 0.5, 0.8);
            let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 1e-6, "{kind:?}: {err}");
        }
    }

    /// FILTER at the knob's ends: a low-pass at 100 Hz, a high-pass at about 7.4 kHz.
    #[test]
    fn filter_ends() {
        let mut fx = ColorFx::new(RATE, 7);
        let mut y = sine(3000.0, 48000);
        run(&mut fx, &mut y, ColorType::Filter, 0.0, 0.0);
        let level = 20.0 * (rms(&y[48000..]) / (0.25 / 2f64.sqrt())).log10();
        assert!(level < -55.0, "3 kHz through the low-pass at 100 Hz: {level} dB");
        let mut fx = ColorFx::new(RATE, 7);
        let mut y = sine(200.0, 48000);
        run(&mut fx, &mut y, ColorType::Filter, 1.0, 0.0);
        let level = 20.0 * (rms(&y[48000..]) / (0.25 / 2f64.sqrt())).log10();
        assert!(level < -60.0, "200 Hz through the high-pass: {level} dB");
    }

    /// DUB ECHO: the first repeat of an impulse at the knob's time, then fewer; let go, the repeats ring on until
    /// they are out.
    #[test]
    fn echo_repeats_and_rings_out() {
        let mut fx = ColorFx::new(RATE, 7);
        let start = 48000; // the knob, the send and the time settled
        let mut x = vec![0f32; 2 * (start + 24000)];
        run(&mut fx, &mut x[..2 * start], ColorType::DubEcho, 0.0, 0.5);
        x[2 * start] = 1.0;
        run(&mut fx, &mut x[2 * start..], ColorType::DubEcho, 0.0, 0.5);
        let at = start + (0.189 * RATE) as usize;
        let first = x[2 * (at - 40)..2 * (at + 40)].iter().step_by(2).fold(0f32, |m, v| m.max(v.abs()));
        let before = x[2 * (start + 10)..2 * (at - 60)].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(first > 0.01 && before < 1e-6, "first repeat {first}, before it {before}");
        assert!(!fx.idle() && fx.kind() == ColorType::DubEcho);
        let mut silence = vec![0f32; 2 * 48000 * 4];
        run(&mut fx, &mut silence, ColorType::Off, 0.0, 0.5);
        assert!(fx.idle(), "the repeats out after 4 s let go");
        assert_eq!(fx.kind(), ColorType::Off);
    }

    /// SPACE: a tail after the pre-delay, decaying; at the ends with the parameter full it holds.
    #[test]
    fn space_rings() {
        let mut fx = ColorFx::new(RATE, 7);
        let mut x = vec![0f32; 2 * 48000 * 3];
        run(&mut fx, &mut x[..2 * 4800], ColorType::Space, 1.0, 1.0);
        x[2 * 4800] = 1.0;
        x[2 * 4800 + 1] = 1.0;
        run(&mut fx, &mut x[2 * 4800..], ColorType::Space, 1.0, 1.0);
        let early = rms(&x[2 * 4800 + 2400..2 * 4800 + 2 * 24000]);
        let late = rms(&x[2 * 120000..]);
        assert!(early > 1e-3 && late > 0.5 * early, "early {early}, late {late}");
        assert!(!fx.idle());
    }

    /// NOISE comes out of silence, before the EQ.
    #[test]
    fn noise_sounds() {
        let mut fx = ColorFx::new(RATE, 7);
        let mut x = vec![0f32; 2 * 48000];
        run(&mut fx, &mut x, ColorType::Noise, 0.25, 1.0);
        assert!(rms(&x[48000..]) > 0.1);
        assert!(!fx.idle());
    }
}
