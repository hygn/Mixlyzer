//! (Power of 10 rule 3) memory allocated or freed on a real-time thread counted. A deck's thread and the
//! output's callback mark what they run as real-time (``Section``); every allocation, reallocation and free made
//! inside one is counted (``ON_RT``, published as st::RT_ALLOCS for the device's stress test; per thread for the x86
//! tests: ``here``). glibc's malloc may wait for a lock another thread holds, or fault new pages in: a wait the audio
//! path never makes. Whatever a real-time thread needs is made before (at the start, at a command off the beat).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

/// The process's allocator: the system's, its real-time use counted.
pub struct Counting;

thread_local! {
    static RT: Cell<bool> = const { Cell::new(false) };
    static HERE: Cell<u64> = const { Cell::new(0) };
    static TOUCH: Cell<bool> = const { Cell::new(false) };
    static TOUCHED: Cell<u64> = const { Cell::new(0) };
}

/// Allocations, reallocations and frees made inside a real-time section since the start (every thread's).
pub static ON_RT: AtomicU64 = AtomicU64::new(0);

/// The smallest page (4 KiB; a larger one is written more than once, no harm).
const PAGE: usize = 4096;

#[inline]
fn note() {
    if RT.try_with(Cell::get).unwrap_or(false) {
        ON_RT.fetch_add(1, Ordering::Relaxed);
        let _ = HERE.try_with(|c| c.set(c.get() + 1));
        #[cfg(test)]
        sites::note();
    }
}

/// In a ``Touching`` section: the block ``p`` of ``size`` bytes made resident (a byte a page read and written back as
/// it was: what it holds kept, made or not yet), its size counted.
#[inline]
fn touch(p: *mut u8, size: usize) {
    if p.is_null() || size == 0 || !TOUCH.try_with(Cell::get).unwrap_or(false) {
        return;
    }
    let _ = TOUCHED.try_with(|c| c.set(c.get() + size as u64));
    if populate(p, size) {
        return;
    }
    let last = size - 1;
    let mut at = 0;
    loop {
        // SAFETY: at <= last < size: within the block the system's allocator just returned; a MaybeUninit byte may be
        // read whatever it holds, and is written back unchanged
        unsafe {
            let b = p.add(at).cast::<std::mem::MaybeUninit<u8>>();
            b.write_volatile(b.read_volatile());
        }
        if at == last {
            break;
        }
        at = (at + PAGE).min(last);
    }
}

/// (Linux 5.14 on) a large block's pages faulted in by one call (MADV_POPULATE_WRITE: no trap a page; a stretcher's
/// copy made resident in an eighth of the time on x86); false: not done (an older kernel, a small block).
#[cfg(target_os = "linux")]
fn populate(p: *mut u8, size: usize) -> bool {
    const FROM: usize = 64 * 1024;
    if size < FROM {
        return false;
    }
    let start = p as usize & !(PAGE - 1);
    let end = (p as usize + size).next_multiple_of(PAGE);
    // SAFETY: the whole pages the block lies in, all of them in the mapping that holds it (a mapping is whole pages);
    // MADV_POPULATE_WRITE faults them in writable and changes nothing they hold
    unsafe { libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_POPULATE_WRITE) == 0 }
}

#[cfg(not(target_os = "linux"))]
fn populate(_p: *mut u8, _size: usize) -> bool {
    false
}

// SAFETY: each call is the system allocator's with the caller's arguments (GlobalAlloc's contract passed on); what is
// added counts in thread-locals and touches only the block just returned (touch)
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: the caller's layout, as GlobalAlloc::alloc asks (its size not 0)
        let p = unsafe { System.alloc(layout) };
        touch(p, layout.size());
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: as alloc's
        let p = unsafe { System.alloc_zeroed(layout) };
        touch(p, layout.size());
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        // SAFETY: the caller's block (this allocator's: the system's), its layout and new size, as realloc asks
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        touch(p, new_size);
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note();
        // SAFETY: the caller's block, the system's, freed with the layout it was made with
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// A section whose allocations are made resident as they are made: each block's pages faulted in here
/// (and locked: main.rs lock_memory), not where a real-time thread first writes them (a page fault there: the
/// kernel zeroes the page under the process's memory lock; ``Section`` does not count it). A deck's player and rules
/// (deck::Slot::new: the stretchers, the jump copies' pool, the buffers' pools), the output's mixer (device.rs).
pub struct Touching(bool);

impl Touching {
    pub fn enter() -> Touching {
        Touching(TOUCH.with(|c| c.replace(true)))
    }
}

impl Drop for Touching {
    fn drop(&mut self) {
        TOUCH.with(|c| c.set(self.0));
    }
}

/// The bytes this thread's ``Touching`` sections made resident so far (each block's whole size).
pub fn touched() -> u64 {
    TOUCHED.with(Cell::get)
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

/// Off a real-time section for what is not the audio path's (a test's own bookkeeping, a command's work that runs
/// on a deck's thread before its marked part).
pub struct Outside(bool);

impl Outside {
    #[inline]
    pub fn enter() -> Outside {
        Outside(RT.with(|c| c.replace(false)))
    }
}

impl Drop for Outside {
    #[inline]
    fn drop(&mut self) {
        RT.with(|c| c.set(self.0));
    }
}

/// Buffers made at the start, lent for a block's work and given back: a real-time thread's buffers are
/// never allocated. A buffer taken is cleared and sized within its capacity (made whole: its pages touched before a
/// real-time thread needs them, the engine's memory locked as touched). One not given back is one fewer to lend, the
/// next take past the last allocates: the x86 tests count it (no_control_allocates_on_the_decks_thread).
pub struct Pool<T> {
    free: Vec<Vec<T>>,
}

impl<T: Copy + Default> Pool<T> {
    pub fn new(count: usize, capacity: usize) -> Pool<T> {
        let mut free = Vec::with_capacity(count);
        for _ in 0..count {
            let mut v = Vec::with_capacity(capacity);
            v.resize(capacity, T::default());
            v.clear();
            free.push(v);
        }
        Pool { free }
    }

    /// A buffer of ``len`` defaults.
    #[inline]
    pub fn take(&mut self, len: usize) -> Vec<T> {
        let mut v = self.free.pop().unwrap_or_default();
        v.clear();
        v.resize(len, T::default());
        v
    }

    /// ``v`` back to lend again (an empty one, never taken: nothing).
    #[inline]
    pub fn give(&mut self, mut v: Vec<T>) {
        if v.capacity() > 0 && self.free.len() < self.free.capacity() {
            v.clear();
            self.free.push(v);
        }
    }
}

/// A short list of at most ``N`` items kept in place (a jump's few candidates and ranges): never a Vec
/// made or freed on a real-time thread. Past ``N`` an item is not kept (``push`` says so).
#[derive(Clone, Copy, Debug)]
pub struct Few<T: Copy + Default, const N: usize> {
    items: [T; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> Few<T, N> {
    pub fn new() -> Self {
        Few { items: [T::default(); N], len: 0 }
    }

    pub fn of(items: &[T]) -> Self {
        let mut f = Self::new();
        for &x in items {
            f.push(x);
        }
        f
    }

    pub fn push(&mut self, x: T) -> bool {
        if self.len == N {
            return false;
        }
        self.items[self.len] = x;
        self.len += 1;
        true
    }

    /// Consecutive equal items made one (Vec::dedup's).
    pub fn dedup(&mut self)
    where
        T: PartialEq,
    {
        let mut w = 0;
        for r in 0..self.len {
            if w == 0 || self.items[r] != self.items[w - 1] {
                self.items[w] = self.items[r];
                w += 1;
            }
        }
        self.len = w;
    }
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.items[..self.len]
    }
}

impl<T: Copy + Default, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.items[..self.len]
    }
}

impl<T: Copy + Default, const N: usize> FromIterator<T> for Few<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut f = Self::new();
        for x in iter {
            f.push(x);
        }
        f
    }
}

impl<T: Copy + Default, const N: usize> Extend<T> for Few<T, N> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        for x in iter {
            self.push(x);
        }
    }
}

/// This thread's real-time allocations so far.
#[cfg(test)]
pub fn here() -> u64 {
    HERE.with(Cell::get)
}

/// (The tests) where real-time allocations were made: each place's few frames of this crate, and how often.
#[cfg(test)]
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
