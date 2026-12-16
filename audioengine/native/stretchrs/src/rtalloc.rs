//! (Power of 10 rule 3, the tests) memory allocated or freed on a real-time thread counted. A test marks what a deck's
//! thread runs as real-time (``Section``); every allocation, reallocation and free made inside one is counted per
//! thread (``here``), and where it was made (``sites``). glibc's malloc may wait for a lock another thread holds, or
//! fault new pages in: a wait the audio path never makes. Whatever a real-time call needs is made before (when the
//! stream is made).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// The tests' allocator: the system's, its real-time use counted.
pub struct Counting;

thread_local! {
    static RT: Cell<bool> = const { Cell::new(false) };
    static HERE: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn note() {
    if RT.try_with(Cell::get).unwrap_or(false) {
        let _ = HERE.try_with(|c| c.set(c.get() + 1));
        sites::note();
    }
}

// SAFETY: each call is the system allocator's with the caller's arguments (GlobalAlloc's contract passed on); what is
// added counts in thread-locals only
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: the caller's layout, as GlobalAlloc::alloc asks (its size not 0)
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: as alloc's
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        // SAFETY: the caller's block (this allocator's: the system's), its layout and new size, as realloc asks
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note();
        // SAFETY: the caller's block, the system's, freed with the layout it was made with
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// A real-time section: from here to its drop, this thread's allocations counted (sections nest).
pub struct Section(bool);

impl Section {
    #[inline]
    pub fn enter() -> Section {
        Section(RT.with(|c| c.replace(true)))
    }
}

impl Drop for Section {
    #[inline]
    fn drop(&mut self) {
        RT.with(|c| c.set(self.0));
    }
}

/// Off a real-time section for what is not the audio path's (the counting's own bookkeeping).
struct Outside(bool);

impl Outside {
    #[inline]
    fn enter() -> Outside {
        Outside(RT.with(|c| c.replace(false)))
    }
}

impl Drop for Outside {
    #[inline]
    fn drop(&mut self) {
        RT.with(|c| c.set(self.0));
    }
}

/// This thread's real-time allocations so far.
pub fn here() -> u64 {
    HERE.with(Cell::get)
}

/// Where real-time allocations were made: each place's few frames of this crate, and how often.
pub mod sites {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::sync::Mutex;

    thread_local! {
        static BUSY: Cell<bool> = const { Cell::new(false) };
    }

    static SEEN: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

    pub(super) fn note() {
        if BUSY.try_with(|b| b.replace(true)).unwrap_or(true) {
            return;
        }
        let _off = super::Outside::enter();
        let bt = std::backtrace::Backtrace::force_capture().to_string();
        let mut frames = Vec::new();
        // (each frame: "N: name" then "at path:line"; this crate's paths are ./src/...)
        let lines: Vec<&str> = bt.lines().map(str::trim).collect();
        for w in lines.windows(2) {
            let (Some((_, name)), Some(at)) = (w[0].split_once(": "), w[1].strip_prefix("at ./src/")) else { continue };
            // (the allocator's own frames: this file's, main.rs's static near its top; main.rs's others kept)
            let line = |p: &str| at.strip_prefix(p).and_then(|r| r.split(':').next()).and_then(|l| l.parse::<u32>().ok());
            if at.starts_with("rtalloc.rs") || line("main.rs:").is_some_and(|l| l < 100) {
                continue;
            }
            frames.push(format!("{name} ({at})"));
            if frames.len() == 5 {
                break;
            }
        }
        if let Ok(mut seen) = SEEN.lock() {
            *seen.get_or_insert_with(HashMap::new).entry(frames.join(" <- ")).or_insert(0) += 1;
        }
        let _ = BUSY.try_with(|b| b.set(false));
    }

    /// The places seen so far, most often first.
    pub fn take() -> Vec<(u64, String)> {
        let _off = super::Outside::enter();
        let mut v: Vec<(u64, String)> = SEEN.lock().map(|mut s| s.take().unwrap_or_default().into_iter().map(|(k, n)| (n, k)).collect())
            .unwrap_or_default();
        v.sort_by(|a, b| b.cmp(a));
        v
    }
}
