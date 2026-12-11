//! (Power of 10 rule 5) the engine's assertions, kept in release builds: an invariant checked where a fault would
//! reach the sound or the decks' state (the audio path's bounds and numbers, a command's values, the decks' modes),
//! its breach counted (FAILED), said once a place (log_line!: queued,
//! never a write on a real-time thread), and the caller's recovery taken (a sample made 0, a value refused, a mode set
//! back). Never a panic: the audio goes on.
//!
//! ``check!(condition, "what holds")`` is the condition's value; its place's own flag says it once.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Breaches since the start (every thread's).
pub static FAILED: AtomicU64 = AtomicU64::new(0);

/// ``ok`` as it is; false: the breach of ``what`` counted, and said the first time at its place (``said``).
#[inline]
pub fn that(ok: bool, what: &'static str, said: &AtomicBool) -> bool {
    if !ok {
        breach(what, said);
    }
    ok
}

#[cold]
#[inline(never)]
fn breach(what: &'static str, said: &AtomicBool) {
    FAILED.fetch_add(1, Ordering::Relaxed);
    if !said.swap(true, Ordering::Relaxed) {
        log_line!("CHECK FAILED: {what} (recovered; said once)");
    }
}

#[macro_export]
macro_rules! check {
    ($cond:expr, $what:expr) => {{
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        $crate::check::that($cond, $what, &SAID)
    }};
}
