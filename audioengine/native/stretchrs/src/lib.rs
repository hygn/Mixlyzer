//! stretchrs: real-time time stretch and key shift for a DJ deck's track.
//!
//! - [`Stream`]: the one real-time interface. Made once ([`Setup`]: its channels, rate, profile; all it allocates; a
//!   setup out of range gives none), then called on the deck's thread with the program's [`Source`], where to play
//!   ([`Place`]: position, step, pitch) and the [`Params`] of the moment: ``render``, ``prepare`` / ``prepare_step``
//!   (a stream made ahead, in steps), ``follow`` (taking over from the original), ``work_ahead``; copies without an
//!   allocation (``clone_from``). What a call cannot use is refused (no frames, silence), never a panic. Inside, a phase vocoder in two bands (RTPGHI with
//!   identity phase locking), its percussive events detected (SELEBI), each attack restored from the source's
//!   spectrum; the key shift its stream read at the pitch ratio (a Kaiser-windowed sinc, [`resample`]).
//! - [`Source`]: what a stream reads, the program's (it holds the samples and the timeline): windows asked for where
//!   the stream needs them ([`Plain`]: a track held whole in memory). [`SourceId`] tells a stream of one track from
//!   another.
//! - [`DetectorTable`] (optional): a track's percussive events, made once on a thread of its own (``spawn``; dropped,
//!   its thread stops) and lent to its streams call by call (``Params::table``: a stream keeps no reference). Without one (the default) each stream detects its own as it goes: the same detector,
//!   its share of a frame's work (about 29 % of the cycles on a small ARM core) on the stream's thread, and a stream
//!   started mid-track finds its events from where it starts; with one, every stream of the track (a deck's playing
//!   one, its prepared ones, their copies) is spared that work and finds the same events wherever it starts.
//! - [`resample`]: the readers (varispeed and the sinc read at any positions: a scratch, a short loop).
//! - [`stretch_buffer`]: a whole buffer stretched and shifted at once (offline).
//!
//! # Profiles (chosen when a stream is made: `Setup::profile`)
//!
//! | profile | attacks | look-ahead (a tempo change heard after) |
//! |---|---|---|
//! | `Hq` | restored, 20 ms windows | ~100 ms |
//! | `Ll` | restored, 10 ms windows | ~74 ms |
//! | `Xll` | phases reset, none restored | ~24 ms |
//!
//! `Setup::new` takes `Hq` (`Profile::default()`); another is set in its `profile` before `Stream::new`. Streams of
//! every profile run side by side in one program, and a detector table serves them all (its events are the same).
//!
//! # The program's hooks ([`install`])
//!
//! - `pace`: called often by the detector's background thread (a battery's pacing); nothing by default.
//! - `thread_start`: called first on each thread the crate starts (its priority); nothing by default.
//! - `report`: told each failed invariant's first breach (the call recovers); nothing by default ([`stats::failed`]
//!   counts them).
//!
//! The vector work is VOLK's (LGPL-3.0-or-later), linked as a library (`volk`, found by pkg-config): the program
//! ships it beside itself. Each kernel's dispatch is written at its first call: [`warm`] makes those calls once a
//! process, from `Stream::new` and `DetectorTable::spawn` (never on a deck's thread); a program calling the readers
//! ([`resample`]) before either calls it itself.

#[macro_use]
mod check;
mod keyshift;
pub mod resample;
#[allow(dead_code)] // (the tests' counting allocator; its pools the engines' own copies)
mod rtalloc;
mod source;
mod split;
mod stream;
mod stretch;
mod vk;

pub use keyshift::key_ratio;
pub use source::{Plain, Source, SourceId, Span, SpanGuard, SPAN_MAX};
pub use stream::{Params, Place, Rendered, Setup, Stream};
pub use stretch::{DetectorTable, Samples};

use std::sync::atomic::{AtomicPtr, Ordering};

/// The most channels a stream or a source has.
pub const CHANNELS_MAX: usize = 8;

/// A rate the stretch is made for (44.1 to 192 kHz: its windows in ms, its bands' filters measured there).
pub(crate) fn rate_ok(rate: u32) -> bool {
    (44_100..=192_000).contains(&rate)
}

/// What every thread needs made before it renders (VOLK's kernels' dispatch, the readers' tables, the silence a bad
/// read gives), once a process: ``Stream::new`` and ``DetectorTable::spawn`` make it themselves; a program that
/// calls the readers first (``resample``) calls it before its threads start.
pub fn warm() {
    static WARM: std::sync::Once = std::sync::Once::new();
    WARM.call_once(|| {
        vk::warm();
        resample::ReadTables::shared();
        source::zeros();
    });
}

#[cfg(test)]
#[global_allocator]
static ALLOC: rtalloc::Counting = rtalloc::Counting;

/// The stretch's tuning: how attacks are kept, and so how far ahead it works (the crate's table).
#[non_exhaustive]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Profile {
    /// Attacks restored over 20 ms windows: the sound first (~100 ms of look-ahead).
    Hq,
    /// Attacks restored over 10 ms windows (~74 ms).
    Ll,
    /// No look-ahead for attacks: their frames' phases reset to the source's (~24 ms).
    Xll,
}

impl Profile {
    /// The attacks' windows (Config::attack_window_ms, attack_after_ms).
    pub(crate) const fn attack_ms(self) -> f64 {
        match self {
            Profile::Hq => 20.0,
            Profile::Ll | Profile::Xll => 10.0,
        }
    }

    /// Attacks kept by their phases reset instead of restored (Config::attack_reset).
    pub(crate) const fn attack_reset(self) -> bool {
        matches!(self, Profile::Xll)
    }
}

/// ``Hq``: the sound first.
impl Default for Profile {
    fn default() -> Profile {
        Profile::Hq
    }
}

static PACER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());
static STARTER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// ``Hooks::thread_start``, on the thread starting.
pub(crate) fn thread_start() {
    let f = STARTER.load(Ordering::Acquire);
    if !f.is_null() {
        // SAFETY: only install stores here, a fn() as a pointer
        let start: fn() = unsafe { std::mem::transmute::<*mut (), fn()>(f) };
        start();
    }
}

/// What the program is told and asked, process-wide (``install``).
#[non_exhaustive]
#[derive(Clone, Copy, Default)]
pub struct Hooks {
    /// Told each failed invariant's first breach at its place (the call recovers: no frames, a value refused); it
    /// may be called on a real-time thread (a queue's push).
    pub report: Option<fn(&'static str)>,
    /// Called at each frame of the detector's background thread (it may sleep there to hold the thread to a share of
    /// a core: a battery's pacing).
    pub pace: Option<fn()>,
    /// Called first on each thread the crate starts (a detector table's): its priority, its CPUs.
    pub thread_start: Option<fn()>,
}

impl Hooks {
    pub fn new() -> Hooks {
        Hooks::default()
    }
}

/// The program's hooks, before its threads start (none by default).
pub fn install(hooks: Hooks) {
    PACER.store(hooks.pace.map_or(std::ptr::null_mut(), |f| f as *mut ()), Ordering::Release);
    STARTER.store(hooks.thread_start.map_or(std::ptr::null_mut(), |f| f as *mut ()), Ordering::Release);
    check::set_reporter(hooks.report);
}

/// What the streams did (``failed``: every thread's breaches; with the feature ``testing``, the calling thread's
/// counts the engines' tests read).
pub mod stats {
    /// The calling thread's counts since its start or ``reset``.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Stats {
        /// Streams started whole in one render (off unity, away from where the last ended): a dropout on a device;
        /// every path there prepares its stream ahead or warms it up.
        pub cold_starts: usize,
        /// Streams begun warming up (each a few ms of a device's work).
        pub warm_begins: usize,
        /// Renders in which a warm-up was taken at the fast pace (tens of ms of a tick on a device).
        pub warm_bursts: usize,
        /// The most frames of attacks' restorations made in one render.
        pub restore_at_once: usize,
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn this_thread() -> Stats {
        use crate::stretch::{COLD_STARTS, RESTORE_FRAMES_AT_ONCE, WARM_BEGINS, WARM_BURSTS};
        Stats {
            cold_starts: COLD_STARTS.with(|c| c.get()),
            warm_begins: WARM_BEGINS.with(|c| c.get()),
            warm_bursts: WARM_BURSTS.with(|c| c.get()),
            restore_at_once: RESTORE_FRAMES_AT_ONCE.with(|c| c.get()),
        }
    }

    /// The calling thread's counts from 0.
    #[cfg(any(test, feature = "testing"))]
    pub fn reset() {
        use crate::stretch::{COLD_STARTS, RESTORE_FRAMES_AT_ONCE, WARM_BEGINS, WARM_BURSTS};
        for c in [&COLD_STARTS, &WARM_BEGINS, &WARM_BURSTS, &RESTORE_FRAMES_AT_ONCE] {
            c.with(|c| c.set(0));
        }
    }

    /// Failed invariants since the start (every thread's).
    pub fn failed() -> u64 {
        crate::check::FAILED.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[inline]
pub(crate) fn pace() {
    let f = PACER.load(Ordering::Acquire);
    if !f.is_null() {
        // SAFETY: only set_pacer stores here, a fn() as a pointer
        let pace: fn() = unsafe { std::mem::transmute::<*mut (), fn()>(f) };
        pace();
    }
}

/// ``input`` (interleaved, ``channels``) played at ``tempo`` (1.25: a quarter faster) with its key moved by
/// ``semitones``, whole (offline): the stream rendered in blocks, its work made ahead between them, as a deck plays it.
pub fn stretch_buffer(input: &[f32], channels: usize, sample_rate: u32, tempo: f64, semitones: f64) -> Vec<f32> {
    const BLOCK: usize = 1024;
    let mut out = Vec::new();
    if channels == 0 || !(tempo > 0.0) || !tempo.is_finite() || !semitones.is_finite() || input.len() < channels {
        return out;
    }
    let Some(mut s) = Stream::new(&Setup::new(channels, sample_rate)) else { return out };
    let src = Plain::new(input, channels, SourceId::new(0, 0));
    let p = Params::new();
    let mut pos = 0.0;
    let mut block = vec![0f32; BLOCK * channels];
    loop {
        let r = s.render(&src, Place::new(pos, tempo, key_ratio(semitones)), &p, &mut block);
        if r.frames == 0 {
            break;
        }
        out.extend_from_slice(&block[..r.frames * channels]);
        pos = s.position().unwrap_or(pos + tempo * r.frames as f64);
        while s.work_ahead(&src, BLOCK, &p) {}
    }
    out
}
