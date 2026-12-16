//! (Power of 10 rule 5) the library's assertions, kept in release builds: an invariant checked where a fault would
//! reach the sound (the bounds and numbers a call is given), its breach counted (FAILED), handed once a place to the
//! reporter the program set (crate::install: never written from here, a real-time thread may be the caller), and the
//! caller's recovery taken (no frames, a value refused). Never a panic: the audio goes on.
//!
//! ``check!(condition, "what holds")`` is the condition's value; its place's own flag says it once.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};

/// Breaches since the start (every thread's).
pub(crate) static FAILED: AtomicU64 = AtomicU64::new(0);

static REPORTER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// The program's reporter of a breach, each place's first (a queue's push: it may be called on a real-time thread).
pub(crate) fn set_reporter(report: Option<fn(&'static str)>) {
    REPORTER.store(report.map_or(std::ptr::null_mut(), |f| f as *mut ()), Ordering::Release);
}

/// ``ok`` as it is; false: the breach of ``what`` counted, and reported the first time at its place (``said``).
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
        let f = REPORTER.load(Ordering::Acquire);
        if !f.is_null() {
            // SAFETY: only set_reporter stores here, a fn(&'static str) as a pointer
            let report: fn(&'static str) = unsafe { std::mem::transmute::<*mut (), fn(&'static str)>(f) };
            report(what);
        }
    }
}

macro_rules! check {
    ($cond:expr, $what:expr) => {{
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        $crate::check::that($cond, $what, &SAID)
    }};
}
