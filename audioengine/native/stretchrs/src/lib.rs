//! stretchrs: real-time time stretch and key shift for a track held in memory (a DJ deck's).
//!
//! - [`Stretcher`]: the time stretch. A phase vocoder in two bands (RTPGHI with identity phase locking), its
//!   percussive events detected (SELEBI), each attack restored from the source's spectrum.
//! - [`Pitched`]: the key shift. The stretch's stream at tempo / pitch, read at the pitch ratio (a Kaiser-windowed
//!   sinc, [`resample`]); the ratio may change at every call.
//! - [`resample`]: the readers (varispeed and the sinc read at any positions).
//! - [`stretch_buffer`]: a whole buffer stretched and shifted at once (offline).
//!
//! A stream reads its source where it needs (`render(source, pos, factor, max_out)`): the whole track in memory,
//! interleaved, `pos` the input frame it starts at, `factor` input frames per output frame. Nothing is allocated on
//! the caller's real-time path once a stream is made (`render_into`, `work_ahead`, `prepare_step`).
//!
//! # Profiles (one per build: the features `hq`, `ll`, `xll`)
//!
//! | profile | attacks | look-ahead (a tempo change heard after) |
//! |---|---|---|
//! | `hq` (default) | restored, 20 ms windows | ~100 ms |
//! | `ll` | restored, 10 ms windows | ~74 ms |
//! | `xll` | phases reset, none restored | ~24 ms |
//!
//! [`PROFILE`] is the build's; [`Config::default`] its configuration, [`Config::of`] any profile's, and
//! [`Stretcher::with_config`] a stretcher of a configuration given.
//!
//! # Hooks the program sets
//!
//! - [`set_pacer`]: called often by the detector's background thread (a battery's pacing); nothing by default.
//! - [`check::set_reporter`]: told each failed invariant's first breach (the call recovers); nothing by default.
//!
//! The vector work is VOLK's (LGPL-3.0-or-later), linked as a library (`volk`, found by pkg-config): the program
//! ships it beside itself, and calls [`warm`] once before its threads start (each kernel's dispatch is written at
//! its first call).

#[cfg(any(
    all(feature = "hq", feature = "ll"),
    all(feature = "hq", feature = "xll"),
    all(feature = "ll", feature = "xll")
))]
compile_error!("stretchrs: one profile a build (hq, ll or xll): turn the default off for ll / xll (--no-default-features)");

#[cfg(not(any(feature = "hq", feature = "ll", feature = "xll")))]
compile_error!("stretchrs: a profile is needed (the features hq, ll or xll)");

#[macro_use]
pub mod check;
pub mod keyshift;
pub mod resample;
pub mod rtalloc;
pub mod source;
pub mod split;
pub mod stretch;
pub mod vk;

pub use keyshift::{key_ratio, Pitched, KEY_SHIFT_MAX};
pub use source::{Span, Src, SPAN_MAX};
pub use stretch::{Config, DetectorTable, Stretcher};
pub use vk::warm;

use std::sync::atomic::{AtomicPtr, Ordering};

#[cfg(test)]
#[global_allocator]
static ALLOC: rtalloc::Counting = rtalloc::Counting;

/// The stretch's tuning: how attacks are kept, and so how far ahead it works (the crate's table).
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
    pub const fn attack_ms(self) -> f64 {
        match self {
            Profile::Hq => 20.0,
            Profile::Ll | Profile::Xll => 10.0,
        }
    }

    /// Attacks kept by their phases reset instead of restored (Config::attack_reset).
    pub const fn attack_reset(self) -> bool {
        matches!(self, Profile::Xll)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Profile::Hq => "HQ",
            Profile::Ll => "LL",
            Profile::Xll => "xLL",
        }
    }
}

/// The build's profile (its feature).
#[cfg(feature = "xll")]
pub const PROFILE: Profile = Profile::Xll;
#[cfg(feature = "ll")]
pub const PROFILE: Profile = Profile::Ll;
#[cfg(all(feature = "hq", not(feature = "ll"), not(feature = "xll")))]
pub const PROFILE: Profile = Profile::Hq;

static PACER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// The detector's background thread's pacing: ``pace`` is called at each of its frames (it may sleep there to hold
/// the thread to a share of a core). Nothing by default.
pub fn set_pacer(pace: fn()) {
    PACER.store(pace as *mut (), Ordering::Release);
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
    let mut p = Pitched::new(channels, sample_rate);
    p.set_pitch(key_ratio(semitones));
    let mut pos = 0.0;
    let mut block = Vec::with_capacity(BLOCK * channels);
    loop {
        p.render_into(input, pos, tempo, BLOCK, &mut block);
        if block.is_empty() {
            break;
        }
        out.extend_from_slice(&block);
        pos = p.expected_input_position().unwrap_or(pos + tempo * (block.len() / channels) as f64);
        while p.work_ahead(input, BLOCK as i64) {}
    }
    out
}
