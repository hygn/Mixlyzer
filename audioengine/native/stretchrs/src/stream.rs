//! The crate's one real-time interface: a [`Stream`] made once ([`Setup`]), then called from one thread (a deck's)
//! with the program's [`Source`], where to play ([`Place`]) and the call's [`Params`]. The program holds the track,
//! its timeline and its policy (which stream plays, what is prepared ahead, when): a stream renders where it is asked
//! and says where it stands.
//!
//! What a DJ player needs is here: any tempo and key at every call; a stream prepared ahead where a jump will land,
//! its work in steps within the program's budget; copies without an allocation (``clone_from``: a pool of prepared
//! streams); taking over from the original without a jump (``follow``); the input heard (``Rendered::content``).
//! Nothing allocates, frees or blocks on the calling thread once a stream is made; a call given what it cannot use
//! (a source of other channels, a span of the wrong length, a place that is not a number) recovers (no frames,
//! silence) and is said once (``Hooks::report``), never a panic.
//!
//! The shape only grows: ``Setup``, ``Params``, ``Rendered`` take new fields, ``Stream`` new methods.

use crate::keyshift::Pitched;
use crate::source::{Source, Src};
use crate::stretch::DetectorTable;
use crate::Profile;

/// What a stream is made with: fixed for its life.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    /// 1 to ``CHANNELS_MAX``.
    pub channels: usize,
    /// 44.1 to 192 kHz.
    pub rate: u32,
    /// The stretch's tuning (``Hq`` from ``Setup::new``).
    pub profile: Profile,
}

impl Setup {
    pub fn new(channels: usize, rate: u32) -> Setup {
        Setup { channels, rate, profile: Profile::default() }
    }
}

/// Where a call plays: from input frame ``pos`` at ``step`` input frames an output frame (1.06: a tempo 6 % up), the
/// pitch moved by ``pitch`` (1: the tempo's own pitch kept; ``key_ratio`` of a key shift). ``step`` and ``pitch`` above 0
/// and 16 at most, the stretch's own step (``step / pitch``) too, ``pos`` within 2^52 frames: another place is refused.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Place {
    pub pos: f64,
    pub step: f64,
    pub pitch: f64,
}

impl Place {
    pub const fn new(pos: f64, step: f64, pitch: f64) -> Place {
        Place { pos, step, pitch }
    }

    fn ok(&self) -> bool {
        let within = |x: f64| x > 0.0 && x <= 16.0;
        self.pos.abs() <= (1u64 << 52) as f64 && within(self.step) && within(self.pitch) && within(self.step / self.pitch)
    }
}

/// The program's state a call is made in (given each call: a stream keeps none of it).
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct Params<'a> {
    /// The stream kept at a step of 1 too (MT on), not handed back to the original.
    pub keep_streaming: bool,
    /// Attacks restored from the source's spectrum (off: a source far from the track's sound, a stems' mix: their
    /// phases reset instead).
    pub restore_attacks: bool,
    /// The track's detector table (none: the stream detects its own). A stream reads the one it started with while
    /// it is given; it keeps no reference, so the program's drop is the table's.
    pub table: Option<&'a DetectorTable>,
}

impl Default for Params<'_> {
    fn default() -> Self {
        Params { keep_streaming: false, restore_attacks: true, table: None }
    }
}

impl<'a> Params<'a> {
    pub fn new() -> Params<'a> {
        Params::default()
    }
}

/// What a ``render`` gave.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default)]
pub struct Rendered {
    /// Frames written (fewer than asked at the source's end; none for a call it could not use).
    pub frames: usize,
    /// The input positions heard at the first frame and after the last (the stream's timeline as heard).
    pub content: Option<(f64, f64)>,
    /// (A trace's) the part of the render that took long.
    pub slow: Option<&'static str>,
}

/// A time-stretched, key-shifted stream of a source.
pub struct Stream {
    p: Pitched,
    ch: usize,
    out: Vec<f32>,
}

impl Clone for Stream {
    fn clone(&self) -> Stream {
        Stream { p: self.p.clone(), ch: self.ch, out: Vec::with_capacity(self.out.capacity()) }
    }

    /// Into this one's buffers: nothing allocated between streams of the same setup.
    fn clone_from(&mut self, source: &Stream) {
        self.p.clone_from(&source.p);
        self.ch = source.ch;
    }
}

impl Stream {
    /// The most frames one ``render`` gives.
    pub const BLOCK_MAX: usize = 4096;
    /// An attack's restoration made this many of its frames a render beyond those it reads (each a part of a ms; all
    /// of an attack's at once were 8 - 21 ms on a small core): the same samples as all at once.
    const RESTORE_FRAMES: usize = 2;

    /// The stream (None: a setup outside its ranges). Allocates all it will (the transforms' plans: tens of ms):
    /// never on the deck's thread.
    pub fn new(setup: &Setup) -> Option<Stream> {
        let ok = (1..=crate::CHANNELS_MAX).contains(&setup.channels) && crate::rate_ok(setup.rate);
        if !check!(ok, "a stream's channels and rate within their ranges") {
            return None;
        }
        crate::warm();
        let ch = setup.channels;
        Some(Stream::of(Pitched::with_profile(ch, setup.rate, setup.profile), ch, Self::RESTORE_FRAMES))
    }

    pub(crate) fn of(mut p: Pitched, ch: usize, restore_frames: usize) -> Stream {
        p.set_restore_frames(restore_frames);
        Stream { p, ch, out: Vec::with_capacity(Self::BLOCK_MAX * ch) }
    }

    /// Nothing playing: the next call starts a stream.
    pub fn reset(&mut self) {
        self.p.reset();
    }

    /// The call's source (its channels the stream's) and params taken; the place's pitch by a call placing it.
    fn begin<'s>(&mut self, source: &'s dyn Source, p: &Params, at: Option<Place>) -> Option<Src<'s>> {
        let src = Src::checked(source)?;
        if !check!(source.channels() == self.ch, "a stream's source of its channels") {
            return None;
        }
        if let Some(at) = at {
            if !check!(at.ok(), "a stream's place within its ranges") {
                return None;
            }
            self.p.set_pitch(at.pitch);
        }
        self.p.set_keep_streaming(p.keep_streaming);
        self.p.set_stems_mixed(!p.restore_attacks);
        self.p.set_detector_table(p.table.map(DetectorTable::inner));
        Some(src)
    }

    /// The call's table let go (the stream keeps no reference past the call).
    fn end(&mut self) {
        self.p.set_detector_table(None);
    }

    /// The program has played the original up to input ``pos``: a stream from there (what it played before ended)
    /// as if it had read it at a step of 1, so its first render elsewhere warms up and crossfades in.
    pub fn follow(&mut self, source: &dyn Source, pos: f64, p: &Params) {
        self.p.reset();
        if let Some(src) = self.begin(source, p, Some(Place::new(pos, 1.0, 1.0))) {
            self.p.follow(src, pos);
        }
        self.end();
    }

    /// A stream at ``at``, to be rendered from there later: its work in ``prepare_step``'s steps (refused: nothing
    /// prepared, the stream reset).
    pub fn prepare(&mut self, source: &dyn Source, at: Place, p: &Params) {
        match self.begin(source, p, Some(at)) {
            Some(src) => self.p.prepare(src, at.pos, at.step),
            None => self.p.reset(),
        }
        self.end();
    }

    /// Some of a prepared stream's work (a part of a ms): true once its first ``frames`` render without more, or when
    /// there is nothing it can do.
    pub fn prepare_step(&mut self, source: &dyn Source, frames: usize, p: &Params) -> bool {
        let ready = match self.begin(source, p, None) {
            Some(src) => self.p.prepare_step(src, frames),
            None => true,
        };
        self.end();
        ready
    }

    /// Frames at ``at`` into ``out`` (interleaved: as many as it holds, BLOCK_MAX at most). A call where the last one
    /// ended goes on; anywhere else starts a stream (prepared there: at once; else in this call, a dropout's worth of
    /// work: ``prepare`` ahead).
    pub fn render(&mut self, source: &dyn Source, at: Place, p: &Params, out: &mut [f32]) -> Rendered {
        let Some(src) = self.begin(source, p, Some(at)) else {
            self.end();
            return Rendered::default();
        };
        let ch = self.ch;
        let n = (out.len() / ch).min(Self::BLOCK_MAX);
        let mut buf = std::mem::take(&mut self.out);
        self.p.render_into(src, at.pos, at.step, n, &mut buf);
        self.end();
        let frames = (buf.len() / ch).min(n);
        out[..frames * ch].copy_from_slice(&buf[..frames * ch]);
        self.out = buf;
        Rendered { frames, content: self.p.last_content(), slow: self.p.take_slow() }
    }

    /// More of the stream's work made ahead of its reading (the time a render leaves): false once it is ``frames``
    /// output frames ahead, or not streaming.
    pub fn work_ahead(&mut self, source: &dyn Source, frames: usize, p: &Params) -> bool {
        let more = match self.begin(source, p, None) {
            Some(src) => self.p.work_ahead(src, frames.min(i64::MAX as usize) as i64),
            None => false,
        };
        self.end();
        more
    }

    /// The input position the next call goes on from.
    pub fn position(&self) -> Option<f64> {
        self.p.expected_input_position()
    }

    /// Input frames an output frame the next render advances at ``step`` (1 while it warms up), at the pitch it was
    /// placed at.
    pub fn input_step(&self, step: f64) -> f64 {
        self.p.input_step(step)
    }

    /// The output frames until what is heard reaches input ``input``; None while the key is shifted or the original
    /// is heard.
    pub fn output_until(&self, input: f64) -> Option<f64> {
        self.p.output_until(input)
    }

    /// (The tests) streaming, warming up.
    #[cfg(any(test, feature = "testing"))]
    pub fn stream_state(&self) -> (bool, bool) {
        self.p.stream_state()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{key_ratio, Plain, SourceId};
    use std::sync::Arc;

    fn track(secs: f64) -> Vec<f32> {
        let rate = 48000.0;
        (0..(rate * secs) as usize).flat_map(|i| {
            let t = i as f64 / rate;
            let b = t % 0.5;
            let v = (0.5 * (-b * 30.0).exp() * (2.0 * std::f64::consts::PI * 60.0 * b).sin()
                + 0.1 * (2.0 * std::f64::consts::PI * 330.0 * t).sin()) as f32;
            [v, 0.9 * v]
        }).collect()
    }

    /// The program's calls through the interface (the table given and taken back, a prepared stream copied into a
    /// pool's, the key moved, MT on and off, a source of the same track read in its place) allocate nothing.
    #[test]
    fn the_programs_calls_allocate_nothing() {
        let samples = Arc::new(track(30.0));
        let table = DetectorTable::spawn(samples.clone(), 2, 48000, 7);
        table.wait();
        let mix = samples.to_vec();
        let (src, other) = (Plain::new(&samples, 2, SourceId::new(7, 0)), Plain::new(&mix, 2, SourceId::new(7, 1)));
        let setup = Setup::new(2, 48000);
        let mut s = Stream::new(&setup).unwrap();
        let mut copy = Stream::new(&setup).unwrap();
        let mut out = vec![0f32; 2 * Stream::BLOCK_MAX];
        let mut p = Params::new();
        let before = crate::rtalloc::here();
        let rt = crate::rtalloc::Section::enter();
        let mut pos = 48000.0;
        for j in 0..600 {
            p.table = if (j / 100) % 2 == 0 { Some(&table) } else { None };
            p.keep_streaming = j % 150 < 120;
            p.restore_attacks = j % 200 < 170;
            let at = Place::new(pos, 1.05, key_ratio((j % 13) as f64 / 6.0 - 1.0));
            let source: &dyn Source = if j % 300 < 150 { &src } else { &other };
            let r = s.render(source, at, &p, &mut out[..512 * 2]);
            assert_eq!(r.frames, 512);
            pos = s.position().unwrap_or(pos + 512.0 * 1.05);
            while s.work_ahead(source, 1024, &p) {}
            if j == 300 {
                copy.prepare(&src, Place::new(20.0 * 48000.0, 0.95, 1.0), &p);
                while !copy.prepare_step(&src, 2048, &p) {}
                s.clone_from(&copy);
                pos = 20.0 * 48000.0;
            }
        }
        s.reset();
        drop(rt);
        assert_eq!(crate::rtalloc::here() - before, 0, "allocations on the deck's thread");
    }

    /// The profile is the stream's, set when it is made: streams of each, side by side in one program, one table
    /// lent to all, each render its own (Xll's attacks reset, not restored: another sound than Hq's).
    #[test]
    fn streams_of_every_profile_play_side_by_side() {
        if std::env::var_os("MIXLYZER_STRETCH_CFG").is_some() {
            return; // its values over every stream's profile: the profiles alike
        }
        let samples = Arc::new(track(6.0));
        let table = DetectorTable::spawn(samples.clone(), 2, 48000, 3);
        table.wait();
        let src = Plain::new(&samples, 2, SourceId::new(3, 0));
        let mut p = Params::new();
        p.table = Some(&table);
        assert_eq!(Setup::new(2, 48000).profile, Profile::Hq);
        let renders: Vec<Vec<f32>> = [Profile::Hq, Profile::Ll, Profile::Xll].into_iter().map(|profile| {
            let mut setup = Setup::new(2, 48000);
            setup.profile = profile;
            let mut s = Stream::new(&setup).unwrap();
            let (mut pos, mut all, mut out) = (48000.0, Vec::new(), vec![0f32; 2 * 512]);
            for _ in 0..300 {
                let r = s.render(&src, Place::new(pos, 0.9, 1.0), &p, &mut out);
                assert_eq!(r.frames, 512);
                all.extend_from_slice(&out[..2 * r.frames]);
                pos = s.position().unwrap_or(pos + 0.9 * 512.0);
            }
            assert!(all.iter().all(|v| v.is_finite()) && all.iter().any(|v| v.abs() > 0.01), "{profile:?}");
            all
        }).collect();
        assert_ne!(renders[0], renders[1]);
        assert_ne!(renders[0], renders[2]);
    }

    /// A table made at another rate (its detector's grid another) is not read: the stream detects its own, as
    /// without one; at its own rate it gives the same samples too.
    #[test]
    fn a_table_of_another_rate_is_not_read() {
        let samples = Arc::new(track(6.0));
        let src = Plain::new(&samples, 2, SourceId::new(5, 0));
        let render = |table: Option<&DetectorTable>| {
            let mut p = Params::new();
            p.table = table;
            let mut s = Stream::new(&Setup::new(2, 48000)).unwrap();
            let (mut pos, mut all, mut out) = (48000.0, Vec::new(), vec![0f32; 2 * 512]);
            for _ in 0..200 {
                let r = s.render(&src, Place::new(pos, 0.9, 1.0), &p, &mut out);
                all.extend_from_slice(&out[..2 * r.frames]);
                pos = s.position().unwrap_or(pos + 0.9 * 512.0);
            }
            all
        };
        let own = render(None);
        let other = DetectorTable::spawn(samples.clone(), 2, 44100, 5);
        other.wait();
        assert_eq!(render(Some(&other)), own);
        let same = DetectorTable::spawn(samples.clone(), 2, 48000, 5);
        same.wait();
        assert_eq!(render(Some(&same)), own);
    }

    /// What it is given wrong is refused, never a panic: a setup out of range, a source of other channels, a source's
    /// span of the wrong length (silence), places that are not numbers, an output of no whole frame.
    #[test]
    fn misuse_is_refused_not_a_panic() {
        assert!(Stream::new(&Setup::new(0, 48000)).is_none());
        assert!(Stream::new(&Setup::new(9, 48000)).is_none());
        assert!(Stream::new(&Setup::new(2, 8000)).is_none());
        let samples = track(4.0);
        let mut s = Stream::new(&Setup::new(2, 48000)).unwrap();
        let p = Params::new();
        let mut out = vec![0f32; 2 * 512];
        let mono = Plain::new(&samples, 1, SourceId::new(1, 0));
        assert_eq!(s.render(&mono, Place::new(0.0, 1.1, 1.0), &p, &mut out).frames, 0);
        struct Short<'a>(&'a [f32]);
        impl Source for Short<'_> {
            fn id(&self) -> SourceId { SourceId::new(2, 0) }
            fn channels(&self) -> usize { 2 }
            fn frames(&self) -> usize { self.0.len() / 2 }
            fn read(&self, a: usize, b: usize) -> crate::Span<'_> {
                crate::Span::plain(&self.0[2 * a..(2 * b).saturating_sub(2).max(2 * a)]) // a frame short
            }
        }
        let short = Short(&samples);
        for at in [Place::new(1000.0, 1.1, 1.0), Place::new(f64::NAN, 1.1, 1.0), Place::new(0.0, f64::INFINITY, 1.0),
                   Place::new(0.0, -1.0, 2.0), Place::new(0.0, 0.0, f64::NAN), Place::new(1e300, 1.0, 1.0)] {
            let r = s.render(&short, at, &p, &mut out);
            assert!(out[..r.frames * 2].iter().all(|v| v.is_finite()));
            s.prepare(&short, at, &p);
            let steps = (0..100_000).take_while(|_| !s.prepare_step(&short, 512, &p)).count();
            s.follow(&short, at.pos, &p);
            let ahead = (0..100_000).take_while(|_| s.work_ahead(&short, 512, &p)).count();
            eprintln!("{at:?}: {steps} steps, {ahead} ahead");
            assert!(steps < 100_000 && ahead < 100_000, "{at:?}: a loop until done never ends");
        }
        assert_eq!(s.render(&short, Place::new(0.0, 1.0, 1.0), &p, &mut out[..1]).frames, 0);
        let mut buf = vec![0f32; 2 * 100];
        crate::resample::read_at(&short, &[10.5, 20.25, f64::NAN], None, &mut buf[..4]);
        assert_eq!(crate::resample::varispeed(&mono, 0.0, 1.0, &mut buf), 200); // a mono source: its frames
        assert!(crate::stats::failed() > 0);
    }
}
