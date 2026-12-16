//! Small DSP pieces of the player (audioengine/python/dsp.py): fades, the outputs' clips and limiter, the varispeed
//! reader, the scratch reader and the platter under the hand. The readers (varispeed, the Kaiser-windowed sinc read at
//! any positions) are stretchrs' (its resample.rs: the key shift reads with them too).

pub use stretchrs::resample::{read_at, varispeed_into, ReadTables};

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
