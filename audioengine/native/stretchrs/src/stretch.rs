//! Streaming, percussion-aware, pitch-preserving time scaling, grown from audioengine/python/timestretch.py's
//! StreamingTimeStretcher (its event detector, RTPGHI with identity phase locking, the time map and the stream's
//! handovers are that one's), with the FFTs on realfft / rustfft and the vector work on VOLK. ``factor`` is input
//! frames per output frame. Two phase vocoders on the same frames and time map, split in the spectrum (see
//! ``Light``), and each attack made the source's by the spectrum (``restore_attack``).

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use num_complex::{Complex32, Complex64};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::split::BandSplit;
use crate::source::{Span, SourceId, Src, SPAN_MAX};
use crate::vk;

const EPS: f64 = 1e-12;

/// (Power of 10 rule 3) the most output frames a call reads or makes ahead: a render's, a stream prepared
/// or worked ahead (the engine's chunk and its fade, 2528 frames, at the key shift's ratio, 1.41, and its reader's
/// margin: 3611). The stretcher's buffers are made for it when it is made; a call for more grows them (an
/// allocation).
pub const READ_MAX: usize = 4096;

/// A buffer's copy with its room (its capacity): ``Vec``'s and ``VecDeque``'s own make one as long as it
/// holds, which a stream's copy then grew on the deck's thread where the original had the room made for it.
pub(crate) trait Room {
    fn with_room(&self) -> Self;
}

impl<T: Clone> Room for Vec<T> {
    fn with_room(&self) -> Vec<T> {
        let mut v = Vec::with_capacity(self.capacity());
        v.extend_from_slice(self);
        v
    }
}

impl<T: Clone> Room for VecDeque<T> {
    fn with_room(&self) -> VecDeque<T> {
        let mut v = VecDeque::with_capacity(self.capacity());
        v.extend(self.iter().cloned());
        v
    }
}

/// The frames' times (apply.py stretch-stats: MIXLYZER_STRETCH_STATS set), reported every 5 s.
mod frame_stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    static N: AtomicU64 = AtomicU64::new(0);
    static SUM_US: AtomicU64 = AtomicU64::new(0);
    static MAX_US: AtomicU64 = AtomicU64::new(0);
    static OVER5: AtomicU64 = AtomicU64::new(0);
    /// each stage's time (ns) over the frames (MIXLYZER_STRETCH_STATS): where a frame's work goes
    pub const STAGES: [&str; 35] = ["detector", "analysis", "polar", "rtpghi", "synthesis", "crossover", "low ola",
                                    "upper", "events", "upsample", "attacks",
                                    // the upper band's parts
                                    "u.fft", "u.two-an", "u.polar", "u.classify", "u.rtpghi", "u.turn", "u.coherent",
                                    "u.two", "u.ifft",
                                    // the detector's
                                    "d.fft", "d.polar", "d.partials", "d.percussive", "d.rest",
                                    // RTPGHI's (both bands')
                                    "r.seeds", "r.queue", "r.peaks", "r.lock", "r.wrap", "r.setup", "r.maps",
                                    // the detector's frame's input, its peaks' checks, its table's writing
                                    "d.input", "d.peaks", "d.table"];
    static STAGE_NS: [AtomicU64; 35] = [const { AtomicU64::new(0) }; 35];

    /// ``ns`` added to stage ``i``'s (a part timed apart, taken out of the stage it was in).
    pub fn add(i: usize, ns: i64) {
        STAGE_NS[i].fetch_add(ns as u64, Relaxed); // wrapping: a negative part comes off
    }

    /// The time since ``t`` as stage ``i``'s, ``t`` now (and the PMU's counts since the last stage's).
    pub fn stage(i: usize, t: &mut Option<std::time::Instant>) {
        if let Some(t0) = t {
            let now = std::time::Instant::now();
            STAGE_NS[i].fetch_add((now - *t0).as_nanos() as u64, Relaxed);
            *t = Some(now);
            pmu::stage(i);
        }
    }

    /// A stage timer's start (None: the stats off), the PMU's counts taken there.
    pub fn start() -> Option<std::time::Instant> {
        if !on() {
            return None;
        }
        pmu::mark();
        Some(std::time::Instant::now())
    }

    /// Without the pmu feature: nothing counted.
    #[cfg(not(feature = "pmu"))]
    pub mod pmu {
        #[inline(always)]
        pub fn stage(_i: usize) {}
        #[inline(always)]
        pub fn mark() {}
        pub fn report(_n: u64) -> Option<String> {
            None
        }
    }

    /// The Cortex-A55's PMU (MIXLYZER_STRETCH_PMU): each stage's counts (this thread's, user mode).
    #[cfg(feature = "pmu")]
    pub mod pmu {
        use super::STAGES;
        use std::cell::RefCell;
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        use std::sync::OnceLock;
        /// ARMv8's common events: CPU_CYCLES, INST_RETIRED, L1D_CACHE_REFILL, L2D_CACHE_REFILL, BR_MIS_PRED,
        /// STALL_BACKEND
        const EVENTS: [u64; 6] = [0x11, 0x08, 0x03, 0x17, 0x10, 0x24];
        pub static COUNTS: [[AtomicU64; 6]; STAGES.len()] = [const { [const { AtomicU64::new(0) }; 6] }; STAGES.len()];
        thread_local! {
            static FDS: RefCell<Option<Vec<i32>>> = const { RefCell::new(None) };
            static LAST: RefCell<[u64; 6]> = const { RefCell::new([0; 6]) };
        }

        pub fn on() -> bool {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| std::env::var_os("MIXLYZER_STRETCH_PMU").is_some_and(|v| !v.is_empty()))
        }

        #[cfg(target_os = "linux")]
        fn open(config: u64) -> i32 {
            // perf_event_attr: type PERF_TYPE_RAW (4), its size, the event; user mode alone (exclude_kernel,
            // exclude_hv); this thread on any CPU
            let mut attr = [0u8; 128];
            attr[0..4].copy_from_slice(&4u32.to_ne_bytes());
            attr[4..8].copy_from_slice(&128u32.to_ne_bytes());
            attr[8..16].copy_from_slice(&config.to_ne_bytes());
            attr[40..48].copy_from_slice(&((1u64 << 5) | (1u64 << 6)).to_ne_bytes());
            // SAFETY: ``attr`` a live local, 128 bytes as its size field says (all the kernel reads); no other pointer
            unsafe { libc::syscall(libc::SYS_perf_event_open, attr.as_ptr(), 0, -1, -1, 0) as i32 }
        }

        #[cfg(not(target_os = "linux"))]
        fn open(_config: u64) -> i32 {
            -1
        }

        fn read() -> Option<[u64; 6]> {
            FDS.with(|f| {
                let mut f = f.borrow_mut();
                let fds = f.get_or_insert_with(|| EVENTS.iter().map(|&e| open(e)).collect());
                let mut out = [0u64; 6];
                for (o, &fd) in out.iter_mut().zip(fds.iter()) {
                    if fd < 0 {
                        return None;
                    }
                    // SAFETY: ``o`` one u64 of ``out`` (a live local): the 8 bytes read; ``fd`` our counter (>= 0)
                    #[cfg(target_os = "linux")]
                    unsafe {
                        libc::read(fd, o as *mut u64 as *mut libc::c_void, 8);
                    }
                }
                Some(out)
            })
        }

        pub fn mark() {
            if on() {
                if let Some(now) = read() {
                    LAST.with(|l| *l.borrow_mut() = now);
                }
            }
        }

        pub fn stage(i: usize) {
            if !on() {
                return;
            }
            if let Some(now) = read() {
                LAST.with(|l| {
                    let mut l = l.borrow_mut();
                    for k in 0..6 {
                        COUNTS[i][k].fetch_add(now[k].wrapping_sub(l[k]), Relaxed);
                    }
                    *l = now;
                });
            }
        }

        /// Each stage's counts a frame over ``n`` frames, taken: cycles (thousands), instructions a cycle, L1D and
        /// L2 refills, branch mispredictions, the back-end's stalls as a share of the cycles.
        pub fn report(n: u64) -> Option<String> {
            if !on() {
                return None;
            }
            let parts: Vec<String> = STAGES.iter().zip(COUNTS.iter()).filter_map(|(name, c)| {
                let v: Vec<f64> = c.iter().map(|a| a.swap(0, Relaxed) as f64 / n as f64).collect();
                (v[0] > 0.0).then(|| format!("{name} {:.0}k ipc {:.2} l1 {:.0} l2 {:.0} br {:.0} be {:.0}%", v[0] / 1e3,
                                             v[1] / v[0], v[2], v[3], v[4], 100.0 * v[5] / v[0]))
            }).collect();
            Some(parts.join("\n  "))
        }
    }
    static SINCE: OnceLock<std::sync::Mutex<std::time::Instant>> = OnceLock::new();

    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("MIXLYZER_STRETCH_STATS").is_some())
    }

    /// The detector's stages (d.*) over ``n`` of its frames, taken: its table's report (us a frame).
    pub fn detector_report(n: u64) -> String {
        let n = n.max(1) as f64;
        STAGES.iter().zip(STAGE_NS.iter()).filter(|(name, _)| name.starts_with("d."))
            .map(|(name, ns)| format!("{name} {:.1}", ns.swap(0, Relaxed) as f64 / n / 1000.0))
            .collect::<Vec<_>>().join(", ")
    }

    pub fn record(us: u64) {
        N.fetch_add(1, Relaxed);
        SUM_US.fetch_add(us, Relaxed);
        MAX_US.fetch_max(us, Relaxed);
        if us > 5000 {
            OVER5.fetch_add(1, Relaxed);
        }
        let since = SINCE.get_or_init(|| std::sync::Mutex::new(std::time::Instant::now()));
        let mut at = since.lock().unwrap();
        if at.elapsed().as_secs_f64() >= 5.0 {
            let n = N.swap(0, Relaxed).max(1);
            eprintln!("[stretch] {n} frames: mean {:.2} ms, longest {:.2} ms, over 5 ms {}",
                      SUM_US.swap(0, Relaxed) as f64 / n as f64 / 1000.0, MAX_US.swap(0, Relaxed) as f64 / 1000.0,
                      OVER5.swap(0, Relaxed));
            let parts: Vec<String> = STAGES.iter().zip(STAGE_NS.iter())
                .map(|(name, ns)| format!("{name} {:.0}", ns.swap(0, Relaxed) as f64 / n as f64 / 1000.0)).collect();
            eprintln!("[stretch] us a frame: {}", parts.join(", "));
            if let Some(r) = pmu::report(n) {
                eprintln!("[stretch] PMU a frame:\n  {r}");
            }
            *at = std::time::Instant::now();
        }
    }
}
const TWO_PI: f64 = 2.0 * PI;

/// ``wrap`` in f32 (the detector's phase derivatives).
#[inline(always)]
fn wrap32(v: f32) -> f32 {
    const TAU: f32 = std::f32::consts::TAU;
    v - TAU * (v * (1.0 / TAU)).round_ties_even()
}

#[inline(always)]
fn wrap(v: f64) -> f64 {
    const INV_TWO_PI: f64 = 1.0 / TWO_PI;
    v - TWO_PI * round_even(v * INV_TWO_PI)
}

/// ``x.round_ties_even()`` (a zero's sign aside) without a library call: x86-64 without SSE4.1 has no rounding
/// instruction, and ``rint`` was called per bin (RTPGHI, the phase locking, the detector). Under 2^51, the addition
/// of 1.5 * 2^52 rounds x to an integer itself (the f64's step is 1 there, ties to even). Aarch64's own:
/// FRINTN, one instruction and no branch, so the loops that wrap phases vectorise (the same values).
#[inline(always)]
fn round_even(x: f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        x.round_ties_even()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        const MAGIC: f64 = 6_755_399_441_055_744.0;
        if x.abs() < 2_251_799_813_685_248.0 { (x + MAGIC) - MAGIC } else { x.round_ties_even() }
    }
}

fn periodic_hann(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n).map(|i| (0.5 - 0.5 * (TWO_PI * i as f64 / n as f64).cos()) as f32).collect()
}

/// np.interp: ``x`` on the polyline of ``points`` (x, y), held past its ends. On the frame map's points
/// as they are (its xs and ys were copied into two vectors at each event: allocations on the deck's thread).
fn interp(x: f64, points: &[(i64, i64)]) -> f64 {
    let n = points.len();
    let (xs, ys) = (|i: usize| points[i].0 as f64, |i: usize| points[i].1 as f64);
    if n == 0 {
        return 0.0;
    }
    if x <= xs(0) {
        return ys(0);
    }
    if x >= xs(n - 1) {
        return ys(n - 1);
    }
    let j = points.partition_point(|p| (p.0 as f64) <= x);
    let (x0, x1) = (xs(j - 1), xs(j));
    if x1 <= x0 {
        return ys(j);
    }
    ys(j - 1) + (x - x0) / (x1 - x0) * (ys(j) - ys(j - 1))
}

/// ln x within about 0.06, from the float's bits (Schraudolph): a threshold's background needs no more.
#[inline(always)]
fn fast_ln(x: f32) -> f32 {
    (x.to_bits() as f32 - 1_064_866_805.0) * 8.262_958e-8
}

/// A run of bins' work in place of whole spectra's: ``RUN`` bins at a time from bin 0, its buffers
/// L1's, not the frame's working set (the L2 shared by the four cores is half of what a frame streamed through). A
/// multiple of VOLK's NEON blocks (8): each kernel's blocks and scalar tail fall on the same bins as over the whole
/// spectrum, so the values are the same; aligned as a spectrum's start (VOLK's dispatch by alignment).
const RUN: usize = 256;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct RunF([f32; RUN]);

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct RunC([Complex32; RUN]);

/// A spectrum's partials (``mag``: a frame's magnitude per bin): each bin within ``lobe`` of a peak, from bin
/// ``from`` on, ``ratio`` times over the background of the bins within ``reach`` either side in power, ``mark``ed
/// (a run of bins at a time, ``mark(a, b)``: bins a..b). The background is a noise's median power: the bins'
/// geometric mean over 0.81, from running sums of the log power, compared in logs: O(bins), where a median per peak
/// was the band's dearest work. From the magnitudes alone: a bin's power's f32 is its magnitude's
/// square (the f64 square of an f32 exact, rounded once) and the peaks compare alike. The log powers a map into
/// ``logs`` (NEON's lanes), their running sum one chain of adds in the bins' order with its last ``RING`` values
/// kept (the prefix array's values, read 2 reach + 1 bins apart at most): the power and the prefix array (8 bytes
/// a bin each) not streamed through, the same values. A chunk of bins at a time: its local maxima
/// found first (compares into a word's bits, no branch a bin: a spectrum's peaks are as random as its noise, the
/// branch mispredicted at every third bin), the running sums carried on as far as its last bin reads, then each
/// maximum alone (the same sums, the same comparison: the same bins marked).
fn mark_partials(mag: &[f32], from: usize, ratio: f64, reach: usize, lobe: usize, logs: &mut Vec<f32>,
                 mut mark: impl FnMut(usize, usize)) {
    const RING: usize = 256;
    let bins = mag.len();
    assert!(2 * reach + 2 <= RING, "the partials' reach {reach} past the running sums kept");
    // into the slice as it is (a map extending the vector stayed scalar: its capacity checked a bin)
    logs.resize(bins, 0.0);
    for (l, &m) in logs.iter_mut().zip(mag) {
        *l = fast_ln(m * m + 1e-30);
    }
    let over = (ratio * 1.23).ln();
    // 1 / n for the n bins a background is over (2 reach + 1 but at the ends): a multiplication where
    // a division held the in-order core 22 cycles a maximum (the same to its last bit or one off)
    let mut inverse = [0f64; RING];
    for (n, v) in inverse.iter_mut().enumerate().skip(1).take(2 * reach + 1) {
        *v = 1.0 / n as f64;
    }
    // sums[i % RING]: the sum of the logs below bin i (i up to ib)
    let mut sums = [0f64; RING];
    let (mut ib, mut sum) = (0usize, 0f64);
    // a chunk's maxima read the sums from its first bin's reach below to its last's above: all in the ring
    let chunk = 64.min(RING - 2 * reach - 2).max(1);
    let mut m0 = from.max(1);
    while m0 + 1 < bins {
        let m1 = (m0 + chunk).min(bins - 1);
        let mut peaks = local_maxima(&mag[m0 - 1..m1 + 1]);
        let top = (m1 - 1 + reach + 1).min(bins);
        if ib < top {
            for &l in &logs[ib..top] {
                sum += l as f64;
                ib += 1;
                sums[ib % RING] = sum;
            }
        }
        while peaks != 0 {
            let m = m0 + peaks.trailing_zeros() as usize;
            peaks &= peaks - 1;
            let (a, b) = (m.saturating_sub(reach), (m + reach + 1).min(bins));
            let background = (sums[b % RING] - sums[a % RING]) * inverse[b - a];
            if sums[(m + 1) % RING] - sums[m % RING] > over + background {
                mark(m.saturating_sub(lobe), (m + lobe + 1).min(bins));
            }
        }
        m0 = m1;
    }
}

/// A frame's window (``wl`` samples, ``x(k)`` for k in k0..k1, 0 elsewhere) into an FFT's ``input`` rotated by
/// half the window: sample k at (k - wl / 2) mod n, the rest 0. Its spectrum is then the window centre's: each bin's
/// phase ramp e^{i 2 pi m (wl / 2) / n} made by the transform itself, exactly (the device: a table's product rounded
/// it, its table and a pass a spectrum streamed through); its inverse read back alike (``centred``).
fn put_centred(input: &mut [f32], wl: usize, k0: usize, k1: usize, x: impl Fn(usize) -> f32) {
    let (n, h) = (input.len(), wl / 2);
    input.fill(0.0);
    for k in k0.max(h)..k1 {
        input[k - h] = x(k);
    }
    for k in k0..k1.min(h) {
        input[n - h + k] = x(k);
    }
}

/// Sample k of a frame's window (``wl`` samples) from its inverse transform ``output`` (rotated as
/// ``put_centred``'s input: the inverse ramp e^{-i 2 pi m (wl / 2) / n} so made).
#[inline(always)]
fn centred(output: &[f32], wl: usize, k: usize) -> f32 {
    let h = wl / 2;
    if k >= h { output[k - h] } else { output[output.len() - h + k] }
}

/// The event detector's percussive measure over a frame (``x``: its spectrum, ``mag`` its magnitudes,
/// ``prev`` the frame computed before's spectrum, given this one's): the sum of its magnitudes and of those of its
/// bins over ``floor`` whose mixed derivative is within the range (``range``: its middle's cosine and sine, the
/// tangent of its half width; ``Detector::compute_frame``). z_m = X_m conj(P_m), w = z_{m+1} conj(z_m) turned back
/// by the middle: within half the width of the real axis. The last bin is between it and the one below (bin
/// bins - 2's pair). The spectra as they are: |w| under 1e15 (|X| a few thousand at most), the bins whose products
/// underflow far under the floor. Four bins a NEON register (LD2: re, im), the bin below's z and magnitude by EXT,
/// no store but the spectrum kept (the run-by-run arrays streamed through the A55's L1: 0.5 instructions a cycle).
fn percussive_sums(x: &[Complex32], prev: &mut [Complex32], mag: &[f32], floor: f32, (mc, ms, mt): (f32, f32, f32))
                   -> (f64, f64) {
    let bins = x.len();
    assert!(prev.len() == bins && mag.len() == bins && bins >= 2);
    let (mut hits, mut total) = (0f64, 0f64);
    // the bin before's z and magnitude, and the z before it (none before bin 0: zeros, no hit)
    let (mut za, mut zb, mut ma) = ((0f32, 0f32), (0f32, 0f32), 0f32);
    let mut k = 0;
    // SAFETY: NEON is aarch64's baseline; k + 4 < bins: bins k .. k + 3 of x, prev (Complex32: repr(C) pairs) and mag
    // inside (their lengths asserted), prev ours alone (&mut)
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let (vmc, vms, vmt, vfloor) = (vdupq_n_f32(mc), vdupq_n_f32(ms), vdupq_n_f32(mt), vdupq_n_f32(floor));
        let (mut lr, mut li, mut lm) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut hacc, mut tacc) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let xp = x.as_ptr() as *const f32;
        let pp = prev.as_mut_ptr() as *mut f32;
        // (one bin at least left to the scalar part: it ends with the last bin's pair)
        while k + 4 < bins {
            let xv = vld2q_f32(xp.add(2 * k));
            let pv = vld2q_f32(pp.add(2 * k));
            vst2q_f32(pp.add(2 * k), xv);
            let zr = vfmaq_f32(vmulq_f32(xv.0, pv.0), xv.1, pv.1);
            let zi = vfmsq_f32(vmulq_f32(xv.1, pv.0), xv.0, pv.1);
            let m = vld1q_f32(mag.as_ptr().add(k));
            // the bins below: k - 1 .. k + 2
            let (z0r, z0i, m0) = (vextq_f32(lr, zr, 3), vextq_f32(li, zi, 3), vextq_f32(lm, m, 3));
            let wr = vfmaq_f32(vmulq_f32(zr, z0r), zi, z0i);
            let wi = vfmsq_f32(vmulq_f32(zi, z0r), zr, z0i);
            let tr = vfmaq_f32(vmulq_f32(wr, vmc), wi, vms);
            let ti = vfmsq_f32(vmulq_f32(wi, vmc), wr, vms);
            let hit = vandq_u32(vcltq_f32(vabsq_f32(ti), vmulq_f32(vmt, tr)), vcgtq_f32(m0, vfloor));
            hacc = vaddq_f32(hacc, vreinterpretq_f32_u32(vandq_u32(hit, vreinterpretq_u32_f32(m0))));
            tacc = vaddq_f32(tacc, m);
            (lr, li, lm) = (zr, zi, m);
            k += 4;
        }
        hits += vaddvq_f32(hacc) as f64;
        total += vaddvq_f32(tacc) as f64;
        if k > 0 {
            za = (vgetq_lane_f32(lr, 3), vgetq_lane_f32(li, 3));
            zb = (vgetq_lane_f32(lr, 2), vgetq_lane_f32(li, 2));
            ma = vgetq_lane_f32(lm, 3);
        }
    }
    percussive_rest(x, prev, mag, floor, (mc, ms, mt), &mut k, &mut za, &mut zb, &mut ma, &mut hits, &mut total);
    (hits, total)
}

/// Percussive_sums' bins from ``k`` on, one at a time (``za``, ``zb``, ``ma``: the bin before's z and
/// magnitude, the z before it), then the last bin's pair: added to ``hits`` and ``total``.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn percussive_rest(x: &[Complex32], prev: &mut [Complex32], mag: &[f32], floor: f32, (mc, ms, mt): (f32, f32, f32),
                   k: &mut usize, za: &mut (f32, f32), zb: &mut (f32, f32), ma: &mut f32, hits: &mut f64,
                   total: &mut f64) {
    let bins = x.len();
    let within = |r0: f32, i0: f32, r1: f32, i1: f32| -> bool {
        let wr = r1 * r0 + i1 * i0;
        let wi = i1 * r0 - r1 * i0;
        let (tr, ti) = (wr * mc + wi * ms, wi * mc - wr * ms);
        ti.abs() < mt * tr
    };
    while *k < bins {
        let (xr, xi) = (x[*k].re, x[*k].im);
        let (qr, qi) = (prev[*k].re, prev[*k].im);
        let z = (xr * qr + xi * qi, xi * qr - xr * qi);
        prev[*k] = x[*k];
        if *k > 0 && within(za.0, za.1, z.0, z.1) && *ma > floor {
            *hits += *ma as f64;
        }
        *total += mag[*k] as f64;
        (*zb, *za, *ma) = (*za, z, mag[*k]);
        *k += 1;
    }
    // the last bin: its pair the one below's
    if within(zb.0, zb.1, za.0, za.1) && *ma > floor {
        *hits += *ma as f64;
    }
}

/// The sum of the squares of ``v`` (magnitudes: their power) by eight lanes (NEON's two registers;
/// LLVM keeps the order of a plain sum, one add waiting on the last), the lanes then added in f64.
fn lane_power(v: &[f32]) -> f64 {
    let mut acc = [0f32; 8];
    let mut chunks = v.chunks_exact(8);
    for c in &mut chunks {
        for (a, &x) in acc.iter_mut().zip(c) {
            *a += x * x;
        }
    }
    acc.iter().map(|&a| a as f64).sum::<f64>() + chunks.remainder().iter().map(|&x| (x * x) as f64).sum::<f64>()
}

/// The local maxima of ``v``'s inner values (v[i + 1] at least both its neighbours; at most 64 of them): bit i.
/// Four compares a NEON register, their lanes made bits by a weighted sum.
fn local_maxima(v: &[f32]) -> u64 {
    let n = v.len().saturating_sub(2);
    debug_assert!(n <= 64);
    let mut bits = 0u64;
    let mut i = 0;
    // SAFETY: NEON is aarch64's baseline; i + 4 <= n = v.len() - 2: the loads end at v[i + 5], inside; ``weights``
    // read from a 4-lane temporary alive through its statement
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let weights = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        while i + 4 <= n {
            let (l, m, r) = (vld1q_f32(v.as_ptr().add(i)), vld1q_f32(v.as_ptr().add(i + 1)), vld1q_f32(v.as_ptr().add(i + 2)));
            let c = vandq_u32(vcgeq_f32(m, l), vcgeq_f32(m, r));
            bits |= (vaddvq_u32(vandq_u32(c, weights)) as u64) << i;
            i += 4;
        }
    }
    while i < n {
        bits |= (((v[i + 1] >= v[i]) & (v[i + 1] >= v[i + 2])) as u64) << i;
        i += 1;
    }
    bits
}

/// Bits a..b of ``bits`` set (bit k: word k / 64, bit k % 64), a word at a time.
fn set_bits(bits: &mut [u64], a: usize, b: usize) {
    if a >= b {
        return;
    }
    let (wa, wb) = (a >> 6, (b - 1) >> 6);
    let (lo, hi) = (!0u64 << (a & 63), !0u64 >> (63 - ((b - 1) & 63)));
    if wa == wb {
        bits[wa] |= lo & hi;
    } else {
        bits[wa] |= lo;
        bits[wa + 1..wb].fill(!0);
        bits[wb] |= hi;
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Config {
    /// the event detector's window (the Python stretcher's)
    pub window_ms: f64,
    pub synthesis_hop_ms: f64,
    /// the zero padding of the detector's and the low band's FFTs, and of the upper band's: none there (its bins a
    /// third fewer, a fifth of the work less, chosen by listening; a chord's partials' contrast kept, its noise's
    /// level kept by ``NoiseBins::UNRELATED`` measured again)
    pub frequency_oversampling: f64,
    pub upper_oversampling: f64,
    pub detector_magnitude_floor: f64,
    pub mpd_lower: f64,
    pub mpd_upper: f64,
    pub detector_median_frames: i64,
    pub peak_prominence: f64,
    pub prominence_window_ms: f64,
    pub kick_low_hz: f64,
    pub phase_lock_strength: f64,
    pub stereo_coherence: bool,
    /// the bins RTPGHI integrates: over this of the frame's loudest (-60 dB); those under it, masked by the louder
    /// ones, keep their analysis phase (-120 dB integrated bins nobody hears)
    pub rtpghi_tolerance: f64,
    pub dry_transient_threshold: f64,
    pub dry_transient_full_strength: f64,
    /// the low band's vocoder's window: a held note's partials resolved (a shorter one rang: a noise vocoded on a
    /// coarser grid is a sum of steadier sinusoids), its smear before an attack gated. With the crossover at 1.5 kHz,
    /// 80 ms (1 kHz and 110 ms before, chosen by listening): a vibrato's partials move with their frequency, their
    /// smear in the window with its length, so the higher crossover takes the shorter window
    pub low_window_ms: f64,
    /// the upper band's: from ``mid_hz`` up, a window of ``mid_window_hops`` synthesis hops (every frame). Above a
    /// voice's resolved harmonics (about its eighth) the ear hears the pitch in the waveform's period, not in the
    /// partials, so the time structure matters there: and a vibrato or a glide moves its partials by tens of Hz
    /// within a long window, the bins' phases then at odds (a level beating at twice the vibrato's rate: the "LFO"
    /// of a slowed voice). Short, its noise's bins are made noise again (``noise_*``)
    pub mid_hz: f64,
    pub mid_window_hops: usize,
    /// the crossover's width: each bin is one vocoder's, so no tone is the sum of two unrelated phases; the
    /// crossover moved each frame to the spectrum's valley nearest it, within ``crossover_range_hz`` of ``mid_hz``,
    /// by ``crossover_slew_hz`` a frame at most (``valley``)
    pub crossover_width_hz: f64,
    pub crossover_range_hz: f64,
    pub crossover_slew_hz: f64,
    /// the upper band's noise: a bin within ``noise_lobe_hz`` of a peak ``noise_peak_db`` over the background (a
    /// noise's median power) of the bins within ``noise_median_hz`` is a partial's (a voice's harmonics, between
    /// them nothing: far over it, a vibrato's smeared ones too); so is one within ``partial_lobe_hz`` of a peak
    /// ``partial_peak_db`` over it in the event detector's spectrum (its window two of the band's: the partials of a
    /// chord, too close for the band's short window, resolved there; from ``partial_from_hz``, below the
    /// crossover's range). The others are noise's, their synthesis phase turned at random each frame, by up to a
    /// whole turn from half speed down (the
    /// slower, the longer a bin's phase advance holds its noise still as a sinusoid: a metallic ring), none at unity,
    /// their level kept (a turned frame overlap-adds partly unrelated). A partial turned as noise is heard blurred: a
    /// chord's notes lost their pitch slowed down
    pub noise_peak_db: f64,
    pub noise_median_hz: f64,
    pub noise_lobe_hz: f64,
    pub partial_peak_db: f64,
    pub partial_lobe_hz: f64,
    pub partial_from_hz: f64,
    /// the attack's spectra: their window, how long after the attack its frames reach, how wide in Hz a bin's
    /// power is averaged when compared (a noise's single bins are as random as its phase), the bass left alone, and
    /// above ``attack_whole_hz`` the attack added whole whatever the event (a cymbal's, a hat's)
    pub attack_window_ms: f64,
    pub attack_after_ms: f64,
    pub attack_smoothing_hz: f64,
    pub attack_bass_hz: f64,
    pub attack_whole_hz: f64,
    /// the upper band's bins that hold two steady tones (``TwoTones``): on by default, off by the engine's
    /// environment (``two_tones_enabled``); the prediction's step along the frames (ms: adjacent frames, 3 ms apart
    /// at -70 %, are too alike to tell two tones 40 Hz apart, and any smooth bin fits), the fit's residual, the
    /// weaker tone's share of the stronger, the least the two are apart, how far a root's modulus may be from 1 a
    /// step (how fast a tone may grow or fade: at 0.15 real music's own level changes stopped a quarter of the bins
    /// that hold two tones, and each frame's amplitudes are solved anew whatever the roots say; 0.5 by blind
    /// listening), how far both tones may move a frame and for how many frames in a
    /// row they must have held (a voice's gliding harmonic passing a bin fits two tones for a frame or two: taken,
    /// its vibrato trembled), the bins' level under the frame's loudest, and the band's top
    pub two_tones: bool,
    pub two_tone_span_ms: f64,
    pub two_tone_residual: f64,
    pub two_tone_ratio: f64,
    pub two_tone_apart_hz: f64,
    pub two_tone_modulus: f64,
    pub two_tone_drift_hz: f64,
    pub two_tone_hold: u32,
    pub two_tone_floor: f64,
    pub two_tone_top_hz: f64,
    /// an attack kept by its frame's phases reset to the source's (the vocoders' analysis phases there),
    /// not restored from the source afterwards: no look-ahead for it (the restoration's was 92 ms of every tempo
    /// change's way to the sound)
    pub attack_reset: bool,
    /// the attacks restored only while the stretch is ``restore_from`` off unity or more (|factor - 1|),
    /// let go under ``restore_off``: nearer unity their frames' phases reset instead (attack_reset's), none looked
    /// ahead for (a bend's and a small tempo's way to the sound 24 ms, not 74; the restoration's work spared)
    pub restore_from: f64,
    pub restore_off: f64,
}

/// The two tones a bin (``Config::two_tones``): off when the engine's environment has
/// ``MIXLYZER_STRETCH_TWO_TONES=0`` (read when a stretcher is made: the app's, an offline render's).
pub fn two_tones_enabled() -> bool {
    !matches!(std::env::var("MIXLYZER_STRETCH_TWO_TONES").as_deref(), Ok("0") | Ok("off"))
}

impl Config {
    /// A profile's configuration (Config::default: Hq's).
    pub fn of(profile: crate::Profile) -> Config {
        Config {
            attack_window_ms: profile.attack_ms(),
            attack_after_ms: profile.attack_ms(),
            attack_reset: profile.attack_reset(),
            ..Config::default()
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Config {
            window_ms: 93.0,
            synthesis_hop_ms: 10.67,
            frequency_oversampling: 1.5,
            upper_oversampling: 1.0,
            detector_magnitude_floor: 0.01,
            mpd_lower: 0.50,
            mpd_upper: 0.75,
            detector_median_frames: 5,
            peak_prominence: 0.10,
            prominence_window_ms: 90.0,
            kick_low_hz: 180.0,
            phase_lock_strength: 1.0,
            stereo_coherence: true,
            rtpghi_tolerance: 1e-3,
            dry_transient_threshold: 0.40,
            dry_transient_full_strength: 0.68,
            // 48 ms (the user's A/B of 2026-11-18: with the attacks' 10 ms, a look-ahead of 74 ms
            // against 132: a bend heard ~60 ms sooner)
            low_window_ms: 48.0,
            mid_hz: 1500.0,
            // 3 (the user's A/B of 2026-11-18: the upper band's window 43 -> 32 ms, its frames cheaper;
            // the look-ahead the low band's window's)
            mid_window_hops: 3,
            crossover_width_hz: 100.0,
            crossover_range_hz: 300.0,
            crossover_slew_hz: 50.0,
            noise_peak_db: 18.0,
            noise_median_hz: 180.0,
            noise_lobe_hz: 45.0,
            partial_peak_db: 8.0,
            partial_lobe_hz: 50.0,
            partial_from_hz: 1100.0,
            attack_window_ms: crate::Profile::Hq.attack_ms(),
            attack_after_ms: crate::Profile::Hq.attack_ms(),
            attack_smoothing_hz: 150.0,
            attack_bass_hz: 200.0,
            attack_whole_hz: 6500.0,
            two_tones: two_tones_enabled(),
            two_tone_span_ms: 12.0,
            two_tone_residual: 0.05,
            two_tone_ratio: 0.25,
            two_tone_apart_hz: 12.0,
            two_tone_modulus: 0.5,
            two_tone_drift_hz: 2.0,
            two_tone_hold: 3,
            two_tone_floor: 0.03,
            two_tone_top_hz: 6500.0,
            attack_reset: crate::Profile::Hq.attack_reset(),
            restore_from: 0.03,
            restore_off: 0.02,
        }
    }
}

// --- the percussive-event detector (SELEBI), on a fixed input grid: frame j centred on j * hop ---

#[derive(Clone, Copy)]
struct Event {
    strength: f64,
    kick: f64,
}

/// A track's samples (interleaved) a thread of its own can read: the engine's PCM, an offline render's.
pub trait Samples: Send + Sync {
    fn samples(&self) -> &[f32];
}

impl Samples for Vec<f32> {
    fn samples(&self) -> &[f32] {
        self
    }
}

/// The event detector's results over a whole track, made once when it is loaded, on a thread of its
/// own (``spawn``: the lowest priority, off the decks' CPUs), and read by every stream of it (the one playing, the
/// standby's, the jumps' copies). The detector looks at the source alone, not the tempo: a stream's frames need
/// none of its work (on the device about 29 % of a frame's cycles, a quarter of its memory traffic), a loop's
/// passes and the jumps' warm-ups none again, and the events are the same wherever a stream starts (the detector's
/// level held from the track's start). Made in the track's order as fast as the thread is given the time (about 14
/// times real time on an idle A55); a stream that starts past what is made yet detects its own as before
/// (``Detector``, inline), and so does one from where it would catch up with it.
pub(crate) struct Table {
    track: u64,             // the track's (SourceId::track): a stream of any of its sources reads the table
    frames: usize,          // the track's frames and channels: a source of another shape is not served
    channels: usize,
    rate: u32,              // the detector's grid at it: a stream at another reads its own
    serial: u64,            // the table told from any other (a stream reads only the one it started with)
    first: i64,             // the table's first frame (silence before the track's start: BEFORE frames)
    data: OnceLock<TableData>,
    partials_until: AtomicI64, // the frames below it: their partials there
    events_until: AtomicI64,   // the frames below it: their event (or none) confirmed there
    cancelled: AtomicBool,
    done: AtomicBool,
}

/// The table's frames: each one's event (its strength and kick, f64 bits; the strength NaN where none) and its
/// partials over the upper band's bins, ``words`` a frame (``NoiseBins``'s bits: each bin its detector bin's).
struct TableData {
    frames: usize,
    words: usize,
    events: Vec<AtomicU64>,
    partials: Vec<AtomicU64>,
}

/// A track's percussive events, made on a thread of its own and read by every stream given it (``Params::table``):
/// the program's; dropped, its thread stops (the table's memory let go by whichever of the two is the last).
pub struct DetectorTable {
    inner: Arc<Table>,
}

impl DetectorTable {
    /// The table of ``samples`` (``channels`` interleaved at ``rate``), the track ``track`` (``SourceId::track``: the
    /// streams of a source of that track, its frames and its channels read it), made on a thread of its own
    /// (``Hooks::thread_start`` run on it first).
    pub fn spawn(samples: Arc<dyn Samples>, channels: usize, rate: u32, track: u64) -> DetectorTable {
        crate::warm(); // (the thread's kernels' dispatch made here, before it starts)
        DetectorTable { inner: Table::spawn(samples, track, channels, rate, crate::thread_start) }
    }

    /// Made whole (or given up: no thread, bad settings).
    pub fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    /// Waits until it is made (an offline render's).
    pub fn wait(&self) {
        self.inner.wait();
    }

    pub(crate) fn inner(&self) -> &Table {
        &self.inner
    }
}

impl Drop for DetectorTable {
    fn drop(&mut self) {
        self.inner.cancel();
    }
}

impl Table {
    /// The frames made before the track's first (the first frames of a stream from its start reach before it).
    const BEFORE: i64 = 32;

    /// The table of ``source`` (``channels`` interleaved at ``rate``), track ``track`` (SourceId::track: a stems' mix
    /// of it reads the track's events too, none detected again at a stem's change: the user's, 2026-11-24), made on a
    /// thread of its own (``setup`` run on it first: its priority and CPUs), which keeps the samples while it works;
    /// ``cancel`` stops it.
    pub(crate) fn spawn(source: Arc<dyn Samples>, track: u64, channels: usize, rate: u32, setup: fn()) -> Arc<Table> {
        static SERIAL: AtomicU64 = AtomicU64::new(1);
        let channels_ok = check!((1..=crate::CHANNELS_MAX).contains(&channels) && crate::rate_ok(rate),
                                 "a detector table's channels and rate within the stream's");
        let table = Arc::new(Table {
            track,
            frames: source.samples().len() / channels.max(1),
            channels,
            rate,
            serial: SERIAL.fetch_add(1, Ordering::Relaxed),
            first: -Self::BEFORE,
            data: OnceLock::new(),
            partials_until: AtomicI64::new(-Self::BEFORE),
            events_until: AtomicI64::new(-Self::BEFORE),
            cancelled: AtomicBool::new(false),
            done: AtomicBool::new(false),
        });
        if !channels_ok {
            table.done.store(true, Ordering::Release); // none made: every stream detects its own
            return table;
        }
        let t = table.clone();
        let spawned = std::thread::Builder::new().name("detector".into()).spawn(move || {
            setup();
            t.fill(source.samples(), channels, rate);
            t.done.store(true, Ordering::Release);
        });
        if spawned.is_err() {
            table.done.store(true, Ordering::Release); // none made: every stream detects its own
        }
        table
    }

    /// The track it is of (SourceId::track).
    #[cfg(test)]
    pub(crate) fn track(&self) -> u64 {
        self.track
    }

    /// A stream of ``channels`` at ``rate`` reading a source of ``track`` of ``frames`` reads the table.
    fn serves(&self, (track, frames, channels, rate): (u64, usize, usize, u32)) -> bool {
        self.track == track && self.frames == frames && self.channels == channels && self.rate == rate
    }

    /// Stops the thread making it (the track unloaded).
    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Made whole (or given up: cancelled, no thread).
    pub(crate) fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Waits for the thread to finish (an offline render's, the tests').
    pub(crate) fn wait(&self) {
        while !self.done.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// The frames made so far: their partials, their events (below each).
    #[cfg(test)]
    pub(crate) fn made(&self) -> (i64, i64) {
        (self.partials_until.load(Ordering::Acquire), self.events_until.load(Ordering::Acquire))
    }

    fn events_until(&self) -> i64 {
        self.events_until.load(Ordering::Acquire)
    }

    fn partials_until(&self) -> i64 {
        self.partials_until.load(Ordering::Acquire)
    }

    fn index(&self, j: i64) -> Option<(&TableData, usize)> {
        let d = self.data.get()?;
        let i = usize::try_from(j - self.first).ok().filter(|&i| i < d.frames)?;
        Some((d, i))
    }

    /// Frame ``j``'s event (``j`` below ``events_until``).
    fn event(&self, j: i64) -> Option<Event> {
        let (d, i) = self.index(j)?;
        let strength = f64::from_bits(d.events[2 * i].load(Ordering::Relaxed));
        (!strength.is_nan()).then(|| Event { strength, kick: f64::from_bits(d.events[2 * i + 1].load(Ordering::Relaxed)) })
    }

    /// Frame ``j``'s partials over the upper band's bins into ``out`` (``j`` below ``partials_until``); false where
    /// the table has no such frame.
    fn partials(&self, j: i64, out: &mut [u64]) -> bool {
        let Some((d, i)) = self.index(j) else { return false };
        for (o, w) in out.iter_mut().zip(&d.partials[i * d.words..(i + 1) * d.words]) {
            *o = w.load(Ordering::Relaxed);
        }
        true
    }

    /// The thread's work: a stretcher's detector (the same settings as every stream's), from the table's first frame
    /// to past the track's end by its look-ahead, each frame's partials and event published as they are made.
    fn fill(&self, source: &[f32], ch: usize, rate: u32) {
        let mut s = Stretcher::new(ch, rate);
        let d = &mut s.detector;
        let words = d.band_words;
        let reach = d.prominence_frames + d.half_median + 4;
        let last = ((source.len() / ch) as i64 + d.hop - 1) / d.hop + 2 * reach;
        let frames = (last - self.first) as usize;
        let data = self.data.get_or_init(|| TableData {
            frames,
            words,
            events: (0..2 * frames).map(|_| AtomicU64::new(0)).collect(),
            partials: (0..words * frames).map(|_| AtomicU64::new(0)).collect(),
        });
        d.start(self.first, None);
        let (mut partials_done, mut events_done) = (self.first, self.first);
        let mut bits = vec![0u64; words];
        for frame in self.first..last {
            if self.cancelled.load(Ordering::Relaxed) {
                return;
            }
            // at most its share of a core (sched::background's thread; any other: nothing)
            crate::pace();
            d.ensure(Src::Plain(source), ch, frame);
            let mut lap = frame_stats::start();
            while partials_done < d.next_raw.min(last) {
                let i = (partials_done - self.first) as usize;
                if let Some((p, also)) = d.partials_about(partials_done) {
                    either(p, also, &mut bits);
                    for (w, &b) in data.partials[i * words..(i + 1) * words].iter().zip(&bits) {
                        w.store(b, Ordering::Relaxed);
                    }
                }
                partials_done += 1;
            }
            self.partials_until.store(partials_done, Ordering::Release);
            while events_done < d.checked.min(last) {
                let i = (events_done - self.first) as usize;
                let (strength, kick) = d.own_event(events_done).map_or((f64::NAN, 0.0), |e| (e.strength, e.kick));
                data.events[2 * i].store(strength.to_bits(), Ordering::Relaxed);
                data.events[2 * i + 1].store(kick.to_bits(), Ordering::Relaxed);
                events_done += 1;
            }
            self.events_until.store(events_done, Ordering::Release);
            frame_stats::stage(34, &mut lap);
        }
        if frame_stats::on() {
            eprintln!("[stretch] DT {} frames: {}", last - self.first, frame_stats::detector_report((last - self.first) as u64));
            if let Some(r) = frame_stats::pmu::report((last - self.first) as u64) {
                eprintln!("[stretch] DT PMU a frame:\n  {r}");
            }
        }
    }
}

/// A frame's partials (``a``; bits) with another's (``also``: between two computed frames, both's) into ``out``.
fn either(a: &[u64], also: Option<&[u64]>, out: &mut [u64]) {
    match also {
        Some(b) => {
            for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
                *o = x | y;
            }
        }
        None => out.copy_from_slice(a),
    }
}

struct Detector {
    rate: u32, // its grid's rate: a table read only by streams of it
    hop: i64,
    window: usize,
    bins: usize,
    hann: Vec<f32>,
    kick_bin: usize,
    wide_bin: usize,
    half_median: i64,
    prominence_frames: i64,
    level_decay: f64,
    floor: f64,
    peak_prominence: f64,
    first: i64,
    next_raw: i64,
    checked: i64,
    /// the frames [first, next_raw): their raw values, low shares and medians (NaN: not taken yet; the raw values
    /// are numbers, ``compute_frame``), frame ``first`` first. A run of the frames as they are kept, in
    /// rooms made for ``KEPT`` and a few frames more (maps grew on the deck's thread, a frame's hash and insertion
    /// each)
    raw: VecDeque<f64>,
    low: VecDeque<f64>,
    median: VecDeque<f64>,
    medians: Vec<f64>, // median_at's frames
    /// the frame computed before (``STEP``s of the grid apart): its spectrum over its peak (the
    /// products of the percussive measure in f32's range; ``has_previous``), and its frame, raw value and low share
    /// (the frames between it and the next computed are interpolated)
    previous: Vec<Complex32>,
    has_previous: bool,
    last_computed: Option<(i64, f64, f64)>,
    /// the mixed derivative's range (mpd_lower, mpd_upper) as the angle the difference of two bins' advances over a
    /// computed frame's step is within: its middle's cosine and sine, the tangent of its half width
    mpd_range: (f32, f32, f32),
    level: f64,
    events: VecDeque<(i64, Event)>, // the frames' events, in their order
    fft: Arc<dyn RealToComplex<f32>>,
    input: Vec<f32>,
    spectrum: Vec<Complex32>,
    scratch: Vec<Complex32>,
    mag: Vec<f32>,
    // per frame (oldest first), its partials (``Config::partial_peak_db``) over the upper band's bins, a bit a bin
    // (``set_bits``), which the upper band's frames read (``partials_about``): the detector runs ahead of them.
    // Marked there at once: ``band_from[k]`` the first band bin whose detector bin is k or over (the
    // band's bins' detector bins increase: a range of the detector's bins is a range of the band's), ``band_words``
    // a frame's words (``set_band``); each frame's bits mapped bin by bin before, 20 us a frame of the table's.
    // Each frame's bits in a slot of ``partial_bits`` (PARTIAL_FRAMES of them, ``band_words`` each),
    // the frames (and their slots) in ``partials``: a vector a frame was made on the deck's thread
    partials: VecDeque<(i64, usize)>,
    partial_bits: Vec<u64>,
    band_from: Vec<u32>,
    band_words: usize,
    partial_ratio: f64,
    partial_reach: usize,
    partial_lobe: usize,
    partial_from: usize,
    logs: Vec<f32>, // mark_partials's
    /// the source's mono downmix (compute_raw's input), a ring: the samples [mono_lo, mono_hi) at their
    /// index modulo its length (a power of two), of the source ``mono_of`` (its address and length). A frame reads
    /// its window, a hop of it new: the downmix made once a sample, the stereo read once
    mono: Vec<f32>,
    mono_lo: i64,
    mono_hi: i64,
    mono_of: Option<SourceId>,
    /// the track's table (``DetectorTable``) and this stream's reading of it: from it while it is
    /// ahead (``from_table``); once left (or never read), the events and partials below ``table_until`` (events,
    /// partials) still the table's, the rest the stream's own (inline)
    table: TableRef,
    from_serial: u64, // the table the stream started with (0: none): another given later is not read
    from_table: bool,
    table_until: (i64, i64),
}

/// The table a call was given (``Params::table``, borrowed for the call: Stream binds it at each call's start, so it
/// is read only while the program's borrow of it lives; a stream holds no reference of its own, so the program's
/// drop is the table's, never a stream's on the deck's thread).
#[derive(Clone, Copy)]
pub(crate) struct TableRef(Option<std::ptr::NonNull<Table>>);

// SAFETY: a Table is Sync (atomics, a OnceLock of atomics); the pointer is only read through ``get`` within a call
// that bound it from a live borrow (Stream's methods, the crate's tests holding the table)
unsafe impl Send for TableRef {}
unsafe impl Sync for TableRef {}

impl TableRef {
    pub(crate) const NONE: TableRef = TableRef(None);

    pub(crate) fn of(t: Option<&Table>) -> TableRef {
        TableRef(t.map(std::ptr::NonNull::from))
    }

    fn get(&self) -> Option<&Table> {
        // SAFETY: bound from a borrow alive for the call reading it (the type's doc)
        self.0.map(|p| unsafe { p.as_ref() })
    }
}

impl Clone for Detector {
    fn clone(&self) -> Detector {
        Detector {
            rate: self.rate,
            hop: self.hop,
            window: self.window,
            bins: self.bins,
            hann: self.hann.clone(),
            kick_bin: self.kick_bin,
            wide_bin: self.wide_bin,
            half_median: self.half_median,
            prominence_frames: self.prominence_frames,
            level_decay: self.level_decay,
            floor: self.floor,
            peak_prominence: self.peak_prominence,
            first: self.first,
            next_raw: self.next_raw,
            checked: self.checked,
            raw: self.raw.with_room(),
            low: self.low.with_room(),
            median: self.median.with_room(),
            medians: self.medians.with_room(),
            previous: self.previous.clone(),
            has_previous: self.has_previous,
            last_computed: self.last_computed,
            mpd_range: self.mpd_range,
            level: self.level,
            events: self.events.with_room(),
            fft: self.fft.clone(),
            input: self.input.clone(),
            spectrum: self.spectrum.clone(),
            scratch: self.scratch.clone(),
            mag: self.mag.clone(),
            partials: self.partials.with_room(),
            partial_bits: self.partial_bits.clone(),
            band_from: self.band_from.clone(),
            band_words: self.band_words,
            partial_ratio: self.partial_ratio,
            partial_reach: self.partial_reach,
            partial_lobe: self.partial_lobe,
            partial_from: self.partial_from,
            logs: self.logs.with_room(),
            mono: self.mono.clone(),
            mono_lo: self.mono_lo,
            mono_hi: self.mono_hi,
            mono_of: self.mono_of,
            table: self.table,
            from_serial: self.from_serial,
            from_table: self.from_table,
            table_until: self.table_until,
        }
    }

    /// Into this one's buffers (the same shape: ``Stretcher::clone_from``), nothing allocated; its
    /// window, FFT and band's map are the same, a frame's work buffers are written before they are read.
    fn clone_from(&mut self, source: &Detector) {
        let Detector {
            rate, hop, window, bins, hann: _, kick_bin, wide_bin, half_median, prominence_frames, level_decay, floor,
            peak_prominence, first, next_raw, checked, raw, low, median, medians: _, previous, has_previous,
            last_computed, mpd_range, level, events, fft: _, input: _, spectrum: _, scratch: _, mag: _, partials,
            partial_bits, band_from: _, band_words, partial_ratio, partial_reach, partial_lobe, partial_from, logs: _,
            mono, mono_lo, mono_hi, mono_of, table, from_serial, from_table, table_until,
        } = source;
        self.rate = *rate;
        self.hop = *hop;
        self.window = *window;
        self.bins = *bins;
        self.kick_bin = *kick_bin;
        self.wide_bin = *wide_bin;
        self.half_median = *half_median;
        self.prominence_frames = *prominence_frames;
        self.level_decay = *level_decay;
        self.floor = *floor;
        self.peak_prominence = *peak_prominence;
        self.first = *first;
        self.next_raw = *next_raw;
        self.checked = *checked;
        self.raw.clone_from(raw);
        self.low.clone_from(low);
        self.median.clone_from(median);
        self.previous.clone_from(previous);
        self.has_previous = *has_previous;
        self.last_computed = *last_computed;
        self.mpd_range = *mpd_range;
        self.level = *level;
        self.events.clone_from(events);
        self.partials.clone_from(partials);
        self.partial_bits.clone_from(partial_bits);
        self.band_words = *band_words;
        self.partial_ratio = *partial_ratio;
        self.partial_reach = *partial_reach;
        self.partial_lobe = *partial_lobe;
        self.partial_from = *partial_from;
        self.mono.clone_from(mono);
        self.mono_lo = *mono_lo;
        self.mono_hi = *mono_hi;
        self.mono_of = *mono_of;
        self.table = *table;
        self.from_serial = *from_serial;
        self.from_table = *from_table;
        self.table_until = *table_until;
    }
}

impl Detector {
    /// The frames of partials kept (computed frames): 1.7 s of the source at 48 kHz, past the detector's lead on the
    /// vocoder's frames.
    const PARTIAL_FRAMES: usize = (160 / Self::STEP) as usize;
    /// The grid's frames a computed frame stands for: every second one computed, the one between
    /// interpolated (its raw value, its low share; its partials the frame's before: ``partials_at``). The window is
    /// 93 ms, eight and a half hops: the raw value moves little in a hop, and an impulse's mixed derivative is the
    /// same over two hops as over one (the phases' advance 2 pi 2 hop / n_fft a bin, under pi). Its work halved:
    /// with the measure below, a quarter of the detector's before (its table, a stream's own detection).
    const STEP: i64 = 2;
    /// The two-hop measure's share (on the 6144-point frames: ``detector_length``) scaled to the one-hop measure's
    /// (8192 points) on music: 0.900 - 0.907 of it at 44.1 kHz, 0.912 - 0.920 at 48 kHz over 60 s of three tracks
    /// (every frame's raw value, their least squares), 0.91 taken. So scaled, its events against the one-hop
    /// detector's differ as much as that one's own do with the track moved by a quarter to half a hop under its grid
    /// (5 - 12 % missed and about as many new, the strength's spread 0.02; the raw values' correlation 0.972 -
    /// 0.974), its partials 85 - 94 % of the one-hop's kept.
    const MPD_SCALE: f64 = 1.0 / 0.91;
    /// The frames kept before the oldest is let go (``prune``: down to the last 144 or so); the
    /// rooms hold them and the frames made between two prunes (a frame's step at the fastest tempo and the look-ahead:
    /// a few tens). Mixlyzer's 4096, the same values: no frame let go is read again.
    const KEPT: usize = 1024;
    const KEPT_ROOM: usize = Self::KEPT + 128;

    fn new(rate: f64, window: usize, hop: i64, n_fft: usize, cfg: &Config, planner: &mut RealFftPlanner<f32>) -> Self {
        let bins = n_fft / 2 + 1;
        let kick_bin = ((cfg.kick_low_hz * n_fft as f64 / rate).round_ties_even() as i64).clamp(2, bins as i64 - 1) as usize;
        let wide_hz = 12000f64.min(0.5 * rate);
        let wide_bin = bins.min((kick_bin + 1).max((wide_hz * n_fft as f64 / rate).round_ties_even() as usize));
        let fft = planner.plan_fft_forward(n_fft);
        let scratch = fft.make_scratch_vec();
        let bin_hz = rate / n_fft as f64;
        let mut d = Detector {
            rate: rate as u32, hop, window, bins, hann: periodic_hann(window), kick_bin, wide_bin,
            half_median: cfg.detector_median_frames / 2,
            prominence_frames: ((cfg.prominence_window_ms * rate / 1000.0 / hop as f64).round_ties_even() as i64).max(1),
            level_decay: 0.5f64.powf((Self::STEP * hop) as f64 / (4.0 * rate)),
            floor: cfg.detector_magnitude_floor, peak_prominence: cfg.peak_prominence, first: 0, next_raw: 0,
            checked: 1, raw: VecDeque::with_capacity(Self::KEPT_ROOM), low: VecDeque::with_capacity(Self::KEPT_ROOM),
            median: VecDeque::with_capacity(Self::KEPT_ROOM),
            medians: Vec::with_capacity(2 * (cfg.detector_median_frames / 2).max(0) as usize + 1),
            previous: vec![Complex32::new(0.0, 0.0); bins], has_previous: false, last_computed: None,
            mpd_range: {
                // the mixed derivative x between lower and upper: the bins' advances' difference over a step
                // between x step hop 2 pi / n_fft (an impulse's, x = 1, under pi: one angle a value)
                let unit = (Self::STEP * hop) as f64 * TWO_PI / n_fft as f64;
                let (lo, hi) = ((1.0 - cfg.mpd_lower) * unit, (1.0 + cfg.mpd_upper) * unit);
                assert!(unit < PI && hi < PI, "the detector's step {hop} at {n_fft}: its range past pi");
                let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
                (mid.cos() as f32, mid.sin() as f32, half.tan() as f32)
            },
            level: 0.0,
            // (a peak's frame is over the one before it and not under the one after: one in two frames at most)
            events: VecDeque::with_capacity(Self::KEPT_ROOM / 2 + 1),
            input: vec![0.0; n_fft], spectrum: vec![Complex32::new(0.0, 0.0); bins], scratch, mag: vec![0.0; bins],
            partials: VecDeque::with_capacity(Self::PARTIAL_FRAMES), partial_bits: Vec::new(),
            band_from: vec![0; bins + 1], band_words: 0, partial_ratio: 10f64.powf(cfg.partial_peak_db / 10.0),
            partial_reach: 1.max((cfg.noise_median_hz / bin_hz).round() as usize),
            partial_lobe: (cfg.partial_lobe_hz / bin_hz).round() as usize,
            partial_from: (cfg.partial_from_hz / bin_hz) as usize, logs: vec![0.0; bins],
            mono: vec![0.0; (window + (Self::STEP as usize + 1) * hop as usize).next_power_of_two()], mono_lo: 0,
            mono_hi: 0, mono_of: None, table: TableRef::NONE, from_serial: 0, from_table: false, table_until: (i64::MIN, i64::MIN), fft,
        };
        d.start(0, None);
        d
    }

    /// The upper band's bins (``to_detector``: each one's detector bin, increasing) its partials are marked over.
    fn set_band(&mut self, to_detector: &[u32]) {
        for (k, f) in self.band_from.iter_mut().enumerate() {
            *f = to_detector.partition_point(|&d| (d as usize) < k) as u32;
        }
        self.band_words = to_detector.len().div_ceil(64);
        self.partials.clear();
        self.partial_bits = vec![0; Self::PARTIAL_FRAMES * self.band_words];
    }

    /// The partials' bits of slot ``slot`` (``partials``).
    fn slot_bits(&self, slot: usize) -> &[u64] {
        &self.partial_bits[slot * self.band_words..(slot + 1) * self.band_words]
    }

    /// The frames the stream's own detection starts before the first it needs (its medians and peaks there as
    /// they would be in a stream that had run on).
    fn inline_margin(&self) -> i64 {
        self.prominence_frames + self.half_median + 4
    }

    /// The table read no more from ``frame`` (it is not made that far yet): the stream's own detection from a little
    /// before it, the table's events and partials kept below what it had made.
    fn leave_table(&mut self, frame: i64) {
        self.from_table = false;
        if let Some(t) = self.own_table() {
            self.table_until = (t.events_until(), t.partials_until());
        }
        self.start_inline(frame - self.inline_margin());
    }

    /// Frame ``j``'s event, confirmed (by ``ensure`` up to it at least).
    fn event_at(&self, j: i64) -> Option<Event> {
        match self.own_table() {
            Some(t) if self.from_table || j < self.table_until.0 => t.event(j),
            _ => self.own_event(j),
        }
    }

    /// Frame ``j``'s event as the stream's own detection found it.
    fn own_event(&self, j: i64) -> Option<Event> {
        self.events.binary_search_by_key(&j, |e| e.0).ok().map(|i| self.events[i].1)
    }

    /// The partials about frame ``j`` over the upper band's bins into ``out``; false where none (before the stream's
    /// first).
    fn band_partials(&self, j: i64, out: &mut [u64]) -> bool {
        if let Some(t) = self.own_table() {
            if ((self.from_table && j < t.partials_until()) || j < self.table_until.1) && t.partials(j, out) {
                return true;
            }
        }
        match self.partials_about(j) {
            Some((p, also)) => {
                either(p, also, out);
                true
            }
            None => false,
        }
    }

    /// The partials about frame ``j``: the computed frame's at or before it, and (j between two computed: their
    /// partials both) the next one's if it is made yet; none before the stream's first.
    fn partials_about(&self, j: i64) -> Option<(&[u64], Option<&[u64]>)> {
        let k = self.partials.partition_point(|f| f.0 <= j);
        if k == 0 {
            return None;
        }
        let (at, slot) = self.partials[k - 1];
        let next = if at != j { self.partials.get(k).map(|f| self.slot_bits(f.1)) } else { None };
        Some((self.slot_bits(slot), next))
    }

    /// A stream from frame ``first`` of a source of ``track``: from the track's table where it is ahead of the stream
    /// (the table's, ``DetectorTable``), else its own detection.
    fn start(&mut self, first: i64, source: Option<(u64, usize, usize)>) {
        self.start_inline(first);
        self.table_until = (i64::MIN, i64::MIN);
        let served = match (self.table.get(), source) {
            (Some(t), Some(s)) if t.serves((s.0, s.1, s.2, self.rate)) => Some(t),
            _ => None,
        };
        self.from_serial = served.map_or(0, |t| t.serial);
        self.from_table = served.is_some_and(|t| t.first <= first && t.events_until() > first);
    }

    /// The table this stream started with, while it is the one given.
    fn own_table(&self) -> Option<&Table> {
        self.table.get().filter(|t| t.serial == self.from_serial)
    }

    fn start_inline(&mut self, first: i64) {
        // from a computed frame (the grid's every STEP-th: the same frames wherever a stream starts)
        let first = first - first.rem_euclid(Self::STEP);
        self.first = first;
        self.next_raw = first;
        self.checked = first + 1;
        self.raw.clear();
        self.low.clear();
        self.median.clear();
        self.has_previous = false;
        self.last_computed = None;
        self.level = 0.0;
        self.events.clear();
        self.partials.clear();
        self.mono_of = None;
    }

    /// The raw frames ``ensure(frame)`` reads, at most ``budget`` of them now; true once all are there.
    fn prepare(&mut self, source: Src, ch: usize, frame: i64, mut budget: usize) -> bool {
        if self.from_table {
            if self.own_table().is_some_and(|t| t.events_until() > frame) {
                return true;
            }
            self.leave_table(frame);
        }
        let last = frame + self.prominence_frames + self.half_median + 1;
        while self.next_raw <= last && budget > 0 {
            self.advance_raw(source, ch);
            budget -= 1;
        }
        self.next_raw > last
    }

    /// Confirms or rejects the peaks at every frame up to ``frame``.
    fn ensure(&mut self, source: Src, ch: usize, frame: i64) {
        if self.from_table {
            if self.own_table().is_some_and(|t| t.events_until() > frame) {
                return;
            }
            self.leave_table(frame);
        }
        let lookahead = self.prominence_frames + self.half_median + 1;
        while self.checked <= frame {
            while self.next_raw <= self.checked + lookahead {
                self.advance_raw(source, ch);
            }
            let mut lap = frame_stats::start();
            self.check_peak(self.checked);
            frame_stats::stage(33, &mut lap);
            self.checked += 1;
        }
        let mut lap = frame_stats::start();
        self.prune(frame);
        frame_stats::stage(33, &mut lap);
    }

    /// The raw frames from ``next_raw`` on to the next computed one (``compute_frame``), those between it and the one
    /// computed before interpolated; ``next_raw`` past it.
    fn advance_raw(&mut self, source: Src, ch: usize) {
        let c = match self.last_computed {
            Some((p, _, _)) => p + Self::STEP,
            None => self.next_raw + (Self::STEP - self.next_raw.rem_euclid(Self::STEP)) % Self::STEP,
        };
        let (ratio, low) = self.compute_frame(source, ch, c);
        if let Some((p, pr, pl)) = self.last_computed {
            // a measure between two frames sits at their midpoint (c's at c - STEP / 2), and a frame's raw value is the
            // measure's half a frame before it (the one-hop measure's place, between it and the frame before): the
            // measures' line read there (the frame after the stream's first: c's; its first: none, 0). 
            // each frame after the last kept (next_raw is p's from the second computed frame on)
            debug_assert_eq!(self.next_raw.max(p), self.first + self.raw.len() as i64);
            for k in self.next_raw.max(p)..c {
                let raw = if pr.is_nan() {
                    if k == p { 0.0 } else { ratio }
                } else {
                    let f = ((k - p) as f64 + 0.5 * (Self::STEP - 1) as f64) / Self::STEP as f64;
                    pr + f * (ratio - pr)
                };
                let f = (k - p) as f64 / Self::STEP as f64;
                self.raw.push_back(raw);
                self.low.push_back(pl + f * (low - pl));
                self.median.push_back(f64::NAN);
            }
            self.next_raw = c;
        }
        self.last_computed = Some((c, ratio, low));
    }

    /// Frame ``j`` computed: its partials kept, its raw value (the percussive share of its magnitudes) and its low
    /// share returned.
    fn compute_frame(&mut self, source: Src, ch: usize, j: i64) -> (f64, f64) {
        let mut lap = frame_stats::start();
        let window = self.window;
        self.window_input(source, ch, j, window);
        frame_stats::stage(32, &mut lap);
        vk::mul_in(&mut self.input[..window], &self.hann);
        self.fft.process_with_scratch(&mut self.input, &mut self.spectrum, &mut self.scratch).ok();
        frame_stats::stage(20, &mut lap);
        // no phase ramp to the window's centre: the phases are read only as their advance from the
        // frame before, where the ramp (the same each frame) cancels
        vk::magnitude(&mut self.mag, &self.spectrum);
        frame_stats::stage(21, &mut lap);
        self.keep_partials(j);
        frame_stats::stage(22, &mut lap);

        let bins = self.bins;
        let peak = self.mag.iter().fold(0f32, |m, &v| m.max(v)) as f64;
        self.level = peak.max(self.level * self.level_decay);
        let mut ratio = f64::NAN;
        let first = !self.has_previous;
        self.has_previous = true;
        let prev = &mut self.previous;
        if first || bins < 2 {
            // no frame before: the spectrum kept for the next
            prev.copy_from_slice(&self.spectrum);
        } else {
            // bin m percussive (its magnitude over the floor) where the mixed derivative of the phase,
            // x = (a - b) / (step hop 2 pi / n_fft) with a, b the advances of bins m + 1 and m since the frame computed
            // before, is within (lower, upper): a - b within (lo, hi), 0 < lo < hi < pi. Without a phase:
            // z_m = X_m conj(P_m) has the angle b, w = z_{m+1} conj(z_m) the angle a - b, within (lo, hi) where w
            // turned back by the middle of the range is within half its width of the real axis
            // (``percussive_sums``). Its atan2 a bin (and the phases kept) gone. The difference is taken wrapped: the
            // one-hop measure (the Python stretcher's) wrapped each advance alone and lost the bins where an
            // impulse's advance wrapped between two (hop / n_fft of them, more over more hops). Its share then scaled
            // to the one-hop measure's level (MPD_SCALE)
            let floor = (self.floor * self.level) as f32;
            let (percussive, total) = percussive_sums(&self.spectrum, prev, &self.mag, floor, self.mpd_range);
            ratio = Self::MPD_SCALE * percussive / (total + EPS);
            // a sample that is no number in the track (a damaged file's float PCM): a frame with no
            // event, not a ratio that is none (the median's sort of it ended the process: both decks silent)
            if !ratio.is_finite() {
                ratio = 0.0;
            }
        }
        frame_stats::stage(23, &mut lap);
        // the power below the kick's top and below 12 kHz (by lanes)
        let low = lane_power(&self.mag[1..self.kick_bin]);
        let wide = low + lane_power(&self.mag[self.kick_bin..self.wide_bin]);
        frame_stats::stage(24, &mut lap);
        (ratio, low / (wide + EPS))
    }

    /// Frame ``j``'s ``window`` samples of ``source``'s downmix into the transform's input (compute_frame's).
    fn window_input(&mut self, source: Src, ch: usize, j: i64, window: usize) {
        let frames = (source.len() / ch) as i64;
        let left = j * self.hop - (window / 2) as i64;
        // the window's downmix (zeros outside the source) from the ring, the samples new to it made first
        let (lo, hi) = (left, left + window as i64);
        let of = Some(source.id());
        if of != self.mono_of || lo < self.mono_lo || lo > self.mono_hi {
            (self.mono_of, self.mono_lo, self.mono_hi) = (of, lo, lo);
        }
        // the samples new to the ring by runs (no wrap within one, zeros outside the source): a pair's
        // mean a lane on NEON
        let len = self.mono.len();
        let mut i = self.mono_hi.max(lo);
        while i < hi {
            let r = (i as usize) & (len - 1);
            let run = ((len - r) as i64).min(hi - i);
            let out = &mut self.mono[r..r + run as usize];
            let (a, b) = (i.clamp(0, frames), (i + run).clamp(0, frames));
            if a >= b {
                out.fill(0.0);
            } else {
                let (z0, z1) = ((a - i) as usize, (b - i) as usize);
                out[..z0].fill(0.0);
                out[z1..].fill(0.0);
                let src = source.read(a as usize * ch, b as usize * ch);
                if ch == 2 {
                    for (o, s) in out[z0..z1].iter_mut().zip(src.chunks_exact(2)) {
                        *o = (s[0] + s[1]) / 2.0;
                    }
                } else {
                    for (o, s) in out[z0..z1].iter_mut().zip(src.chunks_exact(ch)) {
                        *o = s.iter().sum::<f32>() / ch as f32;
                    }
                }
            }
            i += run;
        }
        self.mono_hi = hi;
        self.mono_lo = self.mono_lo.max(hi - len as i64);
        let at = lo as usize & (len - 1);
        let first = window.min(len - at);
        self.input[..first].copy_from_slice(&self.mono[at..at + first]);
        self.input[first..window].copy_from_slice(&self.mono[..window - first]);
        self.input[window..].fill(0.0);
    }

    /// Frame ``j``'s partials kept (compute_frame's).
    fn keep_partials(&mut self, j: i64) {
        // the frame's partials, in the oldest frame's slot once all are kept (the slots taken in turn from a start:
        // while fewer are kept, the next one is free)
        let slot = if self.partials.len() >= Self::PARTIAL_FRAMES {
            self.partials.pop_front().map_or(0, |f| f.1)
        } else {
            self.partials.len()
        };
        let mask = &mut self.partial_bits[slot * self.band_words..(slot + 1) * self.band_words];
        mask.fill(0);
        let band_from = &self.band_from;
        mark_partials(&self.mag, self.partial_from, self.partial_ratio, self.partial_reach, self.partial_lobe,
                      &mut self.logs, |a, b| set_bits(mask, band_from[a] as usize, band_from[b] as usize));
        self.partials.push_back((j, slot));
    }

    fn median_at(&mut self, j: i64) -> f64 {
        let i = (j - self.first) as usize;
        if !self.median[i].is_nan() {
            return self.median[i];
        }
        let h = self.half_median;
        let (first, last) = (self.first, self.next_raw - 1);
        let w = &mut self.medians;
        w.clear();
        w.extend((j - h..=j + h).map(|k| self.raw[(k.max(first).min(last) - first) as usize]));
        w.sort_by(f64::total_cmp);
        let n = w.len();
        let v = if n % 2 == 1 { w[n / 2] } else { 0.5 * (w[n / 2 - 1] + w[n / 2]) };
        self.median[i] = v;
        v
    }

    fn check_peak(&mut self, j: i64) {
        let value = self.median_at(j);
        if !(value > self.median_at(j - 1) && value >= self.median_at(j + 1)) {
            return;
        }
        let span = self.prominence_frames;
        let mut left_min = value;
        let mut k = j - 1;
        while k >= (self.first).max(j - span) {
            let other = self.median_at(k);
            if other > value {
                break;
            }
            left_min = left_min.min(other);
            k -= 1;
        }
        let mut right_min = value;
        for k in j + 1..=j + span {
            let other = self.median_at(k);
            if other > value {
                break;
            }
            right_min = right_min.min(other);
        }
        if value - left_min.max(right_min) < self.peak_prominence {
            return;
        }
        let low_score = ((self.low[(j - self.first) as usize] - 0.25) / 0.35).clamp(0.0, 1.0);
        let percussion_score = ((value - 0.30) / 0.30).clamp(0.0, 1.0);
        self.events.push_back((j, Event { strength: value, kick: (low_score * percussion_score).sqrt() }));
    }

    fn prune(&mut self, frame: i64) {
        let keep_from = frame - 8 * (self.prominence_frames + self.half_median + 8);
        if self.raw.len() < Self::KEPT || keep_from <= self.first {
            return;
        }
        let drop = ((keep_from - self.first) as usize).min(self.raw.len());
        self.raw.drain(..drop);
        self.low.drain(..drop);
        self.median.drain(..drop);
        while self.events.front().is_some_and(|e| e.0 < keep_from) {
            self.events.pop_front();
        }
        self.first = keep_from;
    }
}

// --- the phase kernels ---

/// Identity phase locking around the joint peaks, then the phases wrapped.
fn lock_and_wrap(
    out: &mut [f32],
    analysis: &[f32],
    joint: &[f32],
    channels: usize,
    bins: usize,
    lock_strength: f64,
    work: &mut PhaseWork,
) {
    let mut lap = frame_stats::start();
    if lock_strength > 0.0 && bins >= 3 {
        joint_peaks(joint, bins, work);
        let peaks = &mut work.peaks;
        frame_stats::stage(27, &mut lap);
        // each bin's peak, then per channel the peaks' values gathered and every bin locked in one
        // run (vectorised: the runs about each peak are a few bins). A peak's own bin is left as it is by its
        // locking (its difference to itself 0), so its value read first is the same
        let peak_of = &mut work.peak_of;
        peak_of.resize(bins, 0);
        let mut start = 0;
        for index in 0..peaks.len() {
            let peak = peaks[index];
            let stop = if index + 1 < peaks.len() { (peak + peaks[index + 1]) / 2 + 1 } else { bins };
            peak_of[start..stop].fill(peak as u32);
            start = stop;
        }
        let (po, pa) = (&mut work.peak_out, &mut work.peak_an);
        po.resize(bins, 0.0);
        pa.resize(bins, 0.0);
        let (peak_of, po, pa) = (&peak_of[..bins], &mut po[..bins], &mut pa[..bins]);
        let strength = lock_strength as f32;
        for c in 0..channels {
            let b = c * bins;
            let (o, a) = (&mut out[b..b + bins], &analysis[b..b + bins]);
            for ((q, r), &p) in po.iter_mut().zip(pa.iter_mut()).zip(peak_of) {
                *q = o[p as usize];
                *r = a[p as usize];
            }
            for ((o, &a), (&q, &r)) in o.iter_mut().zip(a).zip(po.iter().zip(pa.iter())) {
                *o += strength * wrap32(q + wrap32(a - r) - *o);
            }
        }
        frame_stats::stage(28, &mut lap);
    }
    for v in out.iter_mut() {
        *v = wrap32(*v);
    }
    frame_stats::stage(29, &mut lap);
}

/// The joint magnitudes' peaks (``work.peaks``; none over the floor: the highest bin) (lock_and_wrap's).
fn joint_peaks(joint: &[f32], bins: usize, work: &mut PhaseWork) {
    let mut peak_at = 0;
    let mut peak_value = EPS;
    for m in 0..bins {
        if joint[m] as f64 > peak_value {
            peak_value = joint[m] as f64;
            peak_at = m;
        }
    }
    let threshold = 1e-3 * peak_value;
    let peaks = &mut work.peaks;
    peaks.clear();
    for m in 1..bins - 1 {
        if joint[m] >= joint[m - 1] && joint[m] > joint[m + 1] && joint[m] as f64 > threshold {
            peaks.push(m);
        }
    }
    if peaks.is_empty() {
        peaks.push(peak_at);
    }
}

/// Each bin's phase advance over ``hop`` samples at ``n_fft`` points, 2 pi ((m hop) mod n_fft) / n_fft:
/// whole numbers to the modulus (one addition a bin), so the f32 is the advance to its last bit however long the hop
/// (its 2 pi m hop / n_fft itself, hundreds of radians, kept a ten-thousandth of one).
fn phase_advances(out: &mut Vec<f32>, bins: usize, n_fft: usize, hop: i64) {
    out.resize(bins, 0.0);
    let step = hop.rem_euclid(n_fft as i64) as usize;
    let unit = (TWO_PI / n_fft as f64) as f32;
    let mut index = 0usize;
    for v in out.iter_mut() {
        *v = index as f32 * unit;
        index += step;
        if index >= n_fft {
            index -= n_fft;
        }
    }
}

// the buckets' stacks in one array: each bucket's last item (EMPTY: none), each item's one under it (an item is
// queued once a frame at most: a bin's seed, a bin integrated); last in, first out
const EMPTY: u32 = u32::MAX;

/// (RTPGHI's queue) ``item`` on bucket ``k``'s stack.
#[inline(always)]
fn push(heads: &mut [u32], below: &mut [u32], k: usize, item: u32) {
    below[item as usize] = heads[k];
    heads[k] = item;
}

/// RTPGHI: the synthesis phases of one frame (bins integrated in order of magnitude, in time from the previous
/// frame or in frequency from a neighbour), then identity phase locking around the joint peaks. The order is kept
/// by a bucket queue in place of the Python one's heap and sorted seeds: magnitudes ordered to 1/8 octave (0.75
/// dB; the f32's exponent and three mantissa bits), each push and pop O(1). Bins within one bucket go in last-in
/// first-out order: the order of integration is RTPGHI's heuristic, not its result's definition. With ``only``, those
/// bins alone are integrated (the others keep their analysis phases). In f32 (phases within a turn, their
/// advances whole numbers to the modulus: ``phase_advances``): half the memory a frame streams through, NEON's four
/// lanes; the integrations in time and the steps in frequency made first as maps, the queue only ordering them.
#[allow(clippy::too_many_arguments)]
fn rtpghi_frame(
    out: &mut [f32],
    analysis: &[f32],
    joint: &[f32],
    previous_analysis: &[f32],
    previous_synthesis: &[f32],
    previous_joint: &[f32],
    channels: usize,
    bins: usize,
    analysis_hop: i64,
    synthesis_hop: i64,
    n_fft: usize,
    tolerance: f64,
    lock_strength: f64,
    only: Option<&[bool]>,
    work: &mut PhaseWork,
) {
    const SHIFT: u32 = BUCKET_SHIFT;
    let mut lap = frame_stats::start();
    out.copy_from_slice(analysis);
    let ha = analysis_hop.max(1);
    let hs = synthesis_hop.max(1);
    let local = (hs as f64 / ha as f64) as f32;
    let mut max_mag = EPS;
    for m in 0..bins {
        max_mag = max_mag.max(previous_joint[m] as f64).max(joint[m] as f64);
    }
    let floor = tolerance * max_mag;
    let floor_key = (floor as f32).to_bits() >> SHIFT;
    let count = (((max_mag as f32).to_bits() >> SHIFT).saturating_sub(floor_key) + 2) as usize;
    let key = |v: f32| -> usize { ((v.to_bits() >> SHIFT).saturating_sub(floor_key) as usize).min(count - 1) };
    if work.advance_key != (n_fft, hs, bins) {
        phase_advances(&mut work.synthesis_advance, bins, n_fft, hs);
        work.advance_key = (n_fft, hs, bins);
    }
    phase_advances(&mut work.analysis_advance, bins, n_fft, ha);
    let heads = &mut work.heads;
    heads.clear();
    heads.resize(count, EMPTY);
    let below = &mut work.below;
    below.resize(2 * bins, EMPTY);
    frame_stats::stage(30, &mut lap);
    rtpghi_maps(analysis, previous_analysis, previous_synthesis, channels, bins, local, work);
    frame_stats::stage(31, &mut lap);
    let (remaining_count, top, queued) = rtpghi_seeds(joint, previous_joint, bins, floor, only, &key, work);
    frame_stats::stage(25, &mut lap);
    rtpghi_queue(out, joint, channels, bins, &key, work, remaining_count, top, queued);
    frame_stats::stage(26, &mut lap);
    lock_and_wrap(out, analysis, joint, channels, bins, lock_strength, work);
}

/// RTPGHI's queue (rtpghi_frame's): the bins integrated in order of magnitude from the seeds (``remaining_count``
/// left, ``top`` the top bucket, ``queued`` items), into ``out``.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rtpghi_queue(out: &mut [f32], joint: &[f32], channels: usize, bins: usize, key: &impl Fn(f32) -> usize,
                work: &mut PhaseWork, mut remaining_count: usize, mut top: usize, mut queued: usize) {
    let (heads, below) = (&mut work.heads, &mut work.below);
    let (fd, acc) = (&work.fd, &mut work.acc);
    let (remaining, seeded) = (&mut work.remaining, &work.seeded);
    // the integration in frequency wrapped at each step (the f32 kept within a turn along a run of bins; the result
    // is wrapped in the end in any case)
    while remaining_count > 0 {
        if queued == 0 {
            let mut m = 0;
            while m < bins && !remaining[m] {
                m += 1;
            }
            remaining[m] = false;
            remaining_count -= 1;
            let k = key(joint[m]);
            push(heads, below, k, 2 * m as u32 + 1);
            top = top.max(k);
            queued += 1;
        }
        while heads[top] == EMPTY {
            top -= 1;
        }
        let item = heads[top] as usize;
        heads[top] = below[item];
        queued -= 1;
        let m = item >> 1;
        if item & 1 == 0 {
            if remaining[m] {
                    remaining[m] = false;
                remaining_count -= 1;
                let k = key(joint[m]);
                push(heads, below, k, 2 * m as u32 + 1);
                top = top.max(k);
                queued += 1;
            }
            continue;
        }
        (remaining_count, top, queued) = rtpghi_neighbours(m, acc, fd, heads, below, remaining, joint, channels, bins, key,
                                                           remaining_count, top, queued);
    }
    // the bins integrated back (the others keep their analysis phases)
    for c in 0..channels {
        let b = c * bins;
        for (m, (o, &seed)) in out[b..b + bins].iter_mut().zip(seeded.iter()).enumerate() {
            if seed {
                *o = acc[m * channels + c];
            }
        }
    }
}

/// RTPGHI's maps of a frame (rtpghi_frame's; ``local`` the hops' ratio).
#[inline(always)]
fn rtpghi_maps(analysis: &[f32], previous_analysis: &[f32], previous_synthesis: &[f32], channels: usize, bins: usize,
               local: f32, work: &mut PhaseWork) {
    // every bin's integration in time (into ``acc``: a bin the queue integrates in time keeps it, one integrated in
    // frequency from a neighbour is set over it) and step in frequency to the next bin (``fd``), a channel's run at a
    // time (zipped, eight at a time: independent chains the in-order core overlaps), laid in a bin's channels side
    // by side as the queue's integration reads them
    let n2 = channels * bins;
    work.fd.resize(n2, 0.0);
    work.acc.resize(n2, 0.0);
    work.line.resize(bins, 0.0);
    let (adv_a, adv_s) = (&work.analysis_advance[..bins], &work.synthesis_advance[..bins]);
    let time = |a: f32, pa: f32, ps: f32, aa: f32, sa: f32| ps + sa + local * wrap32(a - pa - aa);
    for c in 0..channels {
        let b = c * bins;
        let (an, pan, psy) = (&analysis[b..b + bins], &previous_analysis[b..b + bins], &previous_synthesis[b..b + bins]);
        let line = &mut work.line[..bins];
        let n8 = bins - bins % 8;
        for ((t, (a, pa)), (ps, (aa, sa))) in line[..n8].chunks_exact_mut(8)
            .zip(an[..n8].chunks_exact(8).zip(pan[..n8].chunks_exact(8)))
            .zip(psy[..n8].chunks_exact(8).zip(adv_a[..n8].chunks_exact(8).zip(adv_s[..n8].chunks_exact(8))))
        {
            for j in 0..8 {
                t[j] = time(a[j], pa[j], ps[j], aa[j], sa[j]);
            }
        }
        for m in n8..bins {
            line[m] = time(an[m], pan[m], psy[m], adv_a[m], adv_s[m]);
        }
        for (m, &v) in line.iter().enumerate() {
            work.acc[m * channels + c] = v;
        }
        let k8 = (bins - 1) - (bins - 1) % 8;
        for (t, (a1, a0)) in line[..k8].chunks_exact_mut(8).zip(an[1..k8 + 1].chunks_exact(8).zip(an[..k8].chunks_exact(8))) {
            for j in 0..8 {
                t[j] = local * wrap32(a1[j] - a0[j]);
            }
        }
        for m in k8..bins - 1 {
            line[m] = local * wrap32(an[m + 1] - an[m]);
        }
        for (m, &v) in line[..bins - 1].iter().enumerate() {
            work.fd[m * channels + c] = v;
        }
    }
}

/// RTPGHI's seeds of a frame queued (rtpghi_frame's): (the bins left, the top bucket, the items queued).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rtpghi_seeds(joint: &[f32], previous_joint: &[f32], bins: usize, floor: f64, only: Option<&[bool]>,
                key: &impl Fn(f32) -> usize, work: &mut PhaseWork) -> (usize, usize, usize) {
    let (heads, below) = (&mut work.heads, &mut work.below);
    let remaining = &mut work.remaining;
    remaining.clear();
    remaining.resize(bins, false);
    let mut remaining_count = 0usize;
    let mut top = 0usize;
    let mut queued = 0usize;
    // the seeds: a bin's integration in time, keyed by its previous magnitude (item 2m)
    for m in 0..bins {
        if joint[m] as f64 > floor && only.is_none_or(|o| o[m]) {
            remaining[m] = true;
            remaining_count += 1;
            let k = key(previous_joint[m]);
            push(heads, below, k, 2 * m as u32);
            top = top.max(k);
            queued += 1;
        }
    }
    let seeded = &mut work.seeded;
    seeded.clear();
    seeded.extend_from_slice(remaining);
    (remaining_count, top, queued)
}

/// (RTPGHI's queue) bin ``m``'s neighbours left integrated in frequency from it, queued: (the bins left, the top
/// bucket, the items queued).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rtpghi_neighbours(m: usize, acc: &mut [f32], fd: &[f32], heads: &mut [u32], below: &mut [u32], remaining: &mut [bool],
                     joint: &[f32], channels: usize, bins: usize, key: &impl Fn(f32) -> usize,
                     mut remaining_count: usize, mut top: usize, mut queued: usize) -> (usize, usize, usize) {
    let up = m + 1;
    if up < bins && remaining[up] {
        for c in 0..channels {
            acc[up * channels + c] = wrap32(acc[m * channels + c] + fd[m * channels + c]);
        }
        remaining[up] = false;
        remaining_count -= 1;
        let k = key(joint[up]);
        push(heads, below, k, 2 * up as u32 + 1);
        top = top.max(k);
        queued += 1;
    }
    if m >= 1 && remaining[m - 1] {
        let down = m - 1;
        for c in 0..channels {
            acc[down * channels + c] = wrap32(acc[m * channels + c] - fd[down * channels + c]);
        }
        remaining[down] = false;
        remaining_count -= 1;
        let k = key(joint[down]);
        push(heads, below, k, 2 * down as u32 + 1);
        top = top.max(k);
        queued += 1;
    }
    (remaining_count, top, queued)
}

/// One rotation per bin shared by all channels (the input's L/R phase relation kept): the synthesis phases
/// and the analysis coefficients turned by that rotation. Vectorised on VOLK: each channel's rotation from its
/// analysis phase (f32: its sine and cosine to 1e-7), their magnitude-weighted sum, its angle and norm. 
/// a run of bins at a time (``RUN``: seven spectra's buffers out of the frame's working set).
fn coherent_synthesis(
    phase: &mut [f32],
    analysis: &[f32],
    magnitude: &[f32],
    coeff: &mut [Complex32],
    channels: usize,
    bins: usize,
) {
    let z = Complex32::new(0.0, 0.0);
    let (mut rot, mut sin, mut cos) = (RunF([0.0; RUN]), RunF([0.0; RUN]), RunF([0.0; RUN]));
    let (mut common, mut norm) = (RunF([0.0; RUN]), RunF([0.0; RUN]));
    let (mut sum, mut turn) = (RunC([z; RUN]), RunC([z; RUN]));
    let mut a = 0;
    while a < bins {
        let n = RUN.min(bins - a);
        let (sum, turn) = (&mut sum.0[..n], &mut turn.0[..n]);
        sum.fill(z);
        for c in 0..channels {
            let b = c * bins + a;
            for ((r, &p), &q) in rot.0[..n].iter_mut().zip(&phase[b..b + n]).zip(&analysis[b..b + n]) {
                *r = p - q;
            }
            vk::sin(&mut sin.0[..n], &rot.0[..n]);
            vk::cos(&mut cos.0[..n], &rot.0[..n]);
            for (((s, &m), &cv), &sv) in sum.iter_mut().zip(&magnitude[b..b + n]).zip(&cos.0[..n]).zip(&sin.0[..n]) {
                s.re += m * cv;
                s.im += m * sv;
            }
        }
        vk::phase(&mut common.0[..n], sum);
        vk::magnitude(&mut norm.0[..n], sum);
        for ((t, &v), &m) in turn.iter_mut().zip(sum.iter()).zip(&norm.0[..n]) {
            *t = if m > 0.0 { v / m } else { Complex32::new(1.0, 0.0) };
        }
        for c in 0..channels {
            let b = c * bins + a;
            for ((p, &q), &k) in phase[b..b + n].iter_mut().zip(&analysis[b..b + n]).zip(&common.0[..n]) {
                *p = wrap32(q + k);
            }
            vk::cmul_in(&mut coeff[b..b + n], turn);
        }
        a += n;
    }
}

struct PhaseWork {
    /// RTPGHI's queue (rtpghi_frame): each bucket's last item, each item's one under it
    heads: Vec<u32>,
    below: Vec<u32>,
    remaining: Vec<bool>,
    peaks: Vec<usize>,
    /// each bin's phase advance over the synthesis hop (for ``advance_key``: n_fft, the hop, the bins), over this
    /// frame's analysis hop
    synthesis_advance: Vec<f32>,
    advance_key: (usize, i64, usize),
    analysis_advance: Vec<f32>,
    /// RTPGHI's integrations ([bin][channel]): the step in frequency to the next bin, the queue's (each bin's in time
    /// to begin with; a channel's run made in ``line``)
    line: Vec<f32>,
    fd: Vec<f32>,
    acc: Vec<f32>,
    seeded: Vec<bool>,
    /// the phase locking's: each bin's peak, the peaks' values
    peak_of: Vec<u32>,
    peak_out: Vec<f32>,
    peak_an: Vec<f32>,
}

/// RTPGHI's buckets: a magnitude's f32 bits from its exponent's and three mantissa bits on (an eighth of an octave).
const BUCKET_SHIFT: u32 = 20;

impl PhaseWork {
    /// Every buffer made for ``channels`` x ``bins`` (the queue's buckets for any magnitudes: an f32's
    /// keys up to infinity's), so no frame grows one (they were made by the first frames, then the copies' again).
    fn new(channels: usize, bins: usize) -> PhaseWork {
        PhaseWork {
            heads: Vec::with_capacity((f32::INFINITY.to_bits() >> BUCKET_SHIFT) as usize + 2),
            below: vec![u32::MAX; 2 * bins],
            remaining: vec![false; bins],
            peaks: Vec::with_capacity(bins),
            synthesis_advance: vec![0.0; bins],
            advance_key: (0, 0, 0),
            analysis_advance: vec![0.0; bins],
            line: vec![0.0; bins],
            fd: vec![0.0; channels * bins],
            acc: vec![0.0; channels * bins],
            seeded: vec![false; bins],
            peak_of: vec![0; bins],
            peak_out: vec![0.0; bins],
            peak_an: vec![0.0; bins],
        }
    }
}

impl Clone for PhaseWork {
    fn clone(&self) -> PhaseWork {
        PhaseWork {
            heads: self.heads.with_room(),
            below: self.below.with_room(),
            remaining: self.remaining.with_room(),
            peaks: self.peaks.with_room(),
            synthesis_advance: self.synthesis_advance.with_room(),
            advance_key: self.advance_key,
            analysis_advance: self.analysis_advance.with_room(),
            line: self.line.with_room(),
            fd: self.fd.with_room(),
            acc: self.acc.with_room(),
            seeded: self.seeded.with_room(),
            peak_of: self.peak_of.with_room(),
            peak_out: self.peak_out.with_room(),
            peak_an: self.peak_an.with_room(),
        }
    }

    /// Into this one's buffers, nothing allocated (the synthesis hop's advances kept for
    /// ``advance_key``; the rest a frame's work).
    fn clone_from(&mut self, source: &PhaseWork) {
        let PhaseWork {
            heads, below, remaining, peaks, synthesis_advance, advance_key, analysis_advance, line, fd, acc, seeded,
            peak_of, peak_out, peak_an,
        } = source;
        self.heads.clone_from(heads);
        self.below.clone_from(below);
        self.remaining.clone_from(remaining);
        self.peaks.clone_from(peaks);
        self.synthesis_advance.clone_from(synthesis_advance);
        self.advance_key = *advance_key;
        self.analysis_advance.clone_from(analysis_advance);
        self.line.clone_from(line);
        self.fd.clone_from(fd);
        self.acc.clone_from(acc);
        self.seeded.clone_from(seeded);
        self.peak_of.clone_from(peak_of);
        self.peak_out.clone_from(peak_out);
        self.peak_an.clone_from(peak_an);
    }
}

/// The analysis and synthesis windows for one low-rate window length ``wl`` (both at the low rate). The
/// low band's one length's, made with the stretcher (made at its first frame, in a map, before).
#[derive(Clone)]
struct LightWindow {
    analysis: Vec<f32>,
    synthesis: Vec<f32>,
    synthesis_sq: Vec<f32>,
}

impl LightWindow {
    fn new(wl: usize) -> LightWindow {
        let synthesis = periodic_hann(wl);
        let synthesis_sq = synthesis.iter().map(|w| w * w).collect();
        LightWindow { analysis: periodic_hann(wl), synthesis, synthesis_sq }
    }
}

/// The STFT ``restore_attack`` works in (a periodic Hann, a quarter overlap) and its buffers.
struct AttackSpectra {
    n: usize,
    hop: usize,
    window: Vec<f32>,
    /// per bin: the bass's ramp (none below ``Config::attack_bass_hz``), and an attack's band (the bass
    /// and its amount: restore_attack's, made in it each call before)
    bass: Vec<f32>,
    band: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    scratch: Vec<Complex32>,
    input: Vec<f32>,
    out: Vec<f32>,
    x: Vec<Vec<Complex32>>, // [ch][bins]
    y: Vec<Complex32>,
    /// a frame's work, kept between the attacks: the output and the source before the attack ([ch]
    /// [bins]: the output's kept for the cut), the powers summed over the channels (py, px, py_pre, px_pre) and
    /// smoothed, the gains, the inverse's spectrum; the output read about the attack and the correction added
    yp: Vec<Vec<Complex32>>,
    xp: Vec<Complex32>,
    powers: [Vec<f32>; 4],
    smoothed: [Vec<f32>; 4],
    g: Vec<f32>,
    cut: Vec<f32>,
    spec: Vec<Complex32>,
    outs: Vec<f32>,
    added: Vec<f32>,
}

impl AttackSpectra {
    /// The spectra of ``n`` points at ``rate``, an attack's output and frames over ``span`` output frames at most.
    fn new(ch: usize, n: usize, rate: f64, cfg: &Config, span: usize, planner: &mut RealFftPlanner<f32>)
           -> AttackSpectra {
        let fft = planner.plan_fft_forward(n);
        let ifft = planner.plan_fft_inverse(n);
        let bins = n / 2 + 1;
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_scratch_len().max(ifft.get_scratch_len())];
        let ramp = |f: f64, at: f64, width: f64| ((f - (at - 0.5 * width)) / width).clamp(0.0, 1.0);
        AttackSpectra {
            n,
            hop: n / 4,
            window: periodic_hann(n),
            bass: (0..bins).map(|k| ramp(k as f64 * rate / n as f64, cfg.attack_bass_hz, 100.0) as f32).collect(),
            band: vec![0.0; bins],
            fft,
            ifft,
            scratch,
            input: vec![0.0; n],
            out: vec![0.0; n],
            x: vec![vec![Complex32::new(0.0, 0.0); bins]; ch],
            y: vec![Complex32::new(0.0, 0.0); bins],
            yp: vec![vec![Complex32::new(0.0, 0.0); bins]; ch],
            xp: vec![Complex32::new(0.0, 0.0); bins],
            powers: std::array::from_fn(|_| vec![0.0; bins]),
            smoothed: std::array::from_fn(|_| vec![0.0; bins]),
            g: vec![0.0; bins],
            cut: vec![0.0; bins],
            spec: vec![Complex32::new(0.0, 0.0); bins],
            outs: Vec::with_capacity(span * ch),
            added: Vec::with_capacity(span * ch),
        }
    }
}

impl Clone for AttackSpectra {
    fn clone(&self) -> AttackSpectra {
        AttackSpectra {
            n: self.n,
            hop: self.hop,
            window: self.window.clone(),
            bass: self.bass.clone(),
            band: self.band.clone(),
            fft: self.fft.clone(),
            ifft: self.ifft.clone(),
            scratch: self.scratch.clone(),
            input: self.input.clone(),
            out: self.out.clone(),
            x: self.x.clone(),
            y: self.y.clone(),
            yp: self.yp.clone(),
            xp: self.xp.clone(),
            powers: self.powers.clone(),
            smoothed: self.smoothed.clone(),
            g: self.g.clone(),
            cut: self.cut.clone(),
            spec: self.spec.clone(),
            outs: self.outs.with_room(),
            added: self.added.with_room(),
        }
    }

    /// An attack's restoration under way (the output it read, its sum so far) into this one's buffers
    /// (the same shape), nothing allocated: its window, ramp and FFTs are the same, a frame's spectra written before
    /// they are read.
    fn clone_from(&mut self, source: &AttackSpectra) {
        let AttackSpectra {
            n, hop, window: _, bass: _, band: _, fft: _, ifft: _, scratch: _, input: _, out: _, x: _, y: _, yp: _,
            xp: _, powers: _, smoothed: _, g: _, cut: _, spec: _, outs, added,
        } = source;
        self.n = *n;
        self.hop = *hop;
        self.outs.clone_from(outs);
        self.added.clone_from(added);
    }
}

/// The upper band's phase vocoder: the source at the full rate, on the low band's frames (their centres: one time
/// map), a periodic Hann of four of its hops (analysis and synthesis: the overlap sums to 1.5), only its band's bins
/// (``gain``), RTPGHI and the stereo rotation as the low band's; its noise's bins turned at random (``NoiseBins``).
struct UpperVocoder {
    window: Vec<f32>,
    n_fft: usize,
    bins: usize,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    scratch: Vec<Complex32>, // the FFT's and the inverse's (one buffer, either's length)
    input: Vec<f32>,         // the FFT's input, the inverse's output (put_centred, centred)
    coeff: Vec<Complex32>,
    analysis_phase: Vec<f32>,
    synthesis_phase: Vec<f32>,
    previous_analysis_phase: Vec<f32>,
    previous_synthesis_phase: Vec<f32>,
    magnitude: Vec<f32>,
    joint: Vec<f32>,
    previous_joint: Vec<f32>,
    phase_work: PhaseWork,
    previous_center: Option<i64>,
    detected: Vec<u64>,  // the event detector's partials at the frame, over the band's bins (a bit a bin)
    gain: Vec<f32>,      // per bin: its share of the crossover
    noise: NoiseBins,
    two: TwoTones,
    /// (Config::attack_reset) the next frame an attack's: its analysis phases kept
    reset_next: bool,
}

impl Clone for UpperVocoder {
    fn clone(&self) -> UpperVocoder {
        UpperVocoder {
            window: self.window.clone(),
            n_fft: self.n_fft,
            bins: self.bins,
            fft: self.fft.clone(),
            ifft: self.ifft.clone(),
            scratch: self.scratch.clone(),
            input: self.input.clone(),
            coeff: self.coeff.clone(),
            analysis_phase: self.analysis_phase.clone(),
            synthesis_phase: self.synthesis_phase.clone(),
            previous_analysis_phase: self.previous_analysis_phase.clone(),
            previous_synthesis_phase: self.previous_synthesis_phase.clone(),
            magnitude: self.magnitude.clone(),
            joint: self.joint.clone(),
            previous_joint: self.previous_joint.clone(),
            phase_work: self.phase_work.clone(),
            previous_center: self.previous_center,
            detected: self.detected.clone(),
            gain: self.gain.clone(),
            noise: self.noise.clone(),
            two: self.two.clone(),
            reset_next: self.reset_next,
        }
    }

    /// Into this one's buffers (the same shape), nothing allocated: its window and FFTs are the same.
    fn clone_from(&mut self, source: &UpperVocoder) {
        let UpperVocoder {
            window: _, n_fft, bins, fft: _, ifft: _, scratch: _, input, coeff, analysis_phase, synthesis_phase,
            previous_analysis_phase, previous_synthesis_phase, magnitude, joint, previous_joint, phase_work,
            previous_center, detected, gain, noise, two, reset_next,
        } = source;
        self.n_fft = *n_fft;
        self.bins = *bins;
        self.input.clone_from(input);
        self.coeff.clone_from(coeff);
        self.analysis_phase.clone_from(analysis_phase);
        self.synthesis_phase.clone_from(synthesis_phase);
        self.previous_analysis_phase.clone_from(previous_analysis_phase);
        self.previous_synthesis_phase.clone_from(previous_synthesis_phase);
        self.magnitude.clone_from(magnitude);
        self.joint.clone_from(joint);
        self.previous_joint.clone_from(previous_joint);
        self.phase_work.clone_from(phase_work);
        self.previous_center = *previous_center;
        self.detected.clone_from(detected);
        self.gain.clone_from(gain);
        self.noise.clone_from(noise);
        self.two.clone_from(two);
        self.reset_next = *reset_next;
    }
}

/// The upper band's bins that hold two steady tones. The band's window resolves partials 93 Hz apart; closer ones (a
/// distorted chord's, on the two notes' common fundamental: 40 Hz apart) share a bin, whose one phase advance then
/// plays their beating slowed with the music (a 41 Hz grit a 12 Hz flutter at -70 %). Along the frames such a bin is
/// the sum of two turning phasors, a1 z1^n + a2 z2^n: found by a linear prediction of order 2 over its last frames
/// (Prony's method; the frames ``Config::two_tone_span_ms`` apart, demodulated by the bin's own frequency at each
/// frame's centre so the hop's rounding to a sample does not count; least squares over both channels), and each tone
/// given its own phase advance in the synthesis, so the beat keeps its rate. Slowed down only (the frames closer
/// than the synthesis's), from the crossover's lowest place to ``Config::two_tone_top_hz``; a bin is taken once its
/// fit has held (``Config::two_tone_hold``), else it is the vocoder's as before.
struct TwoTones {
    on: bool,
    lo: usize, // the band's bins, lo ..= hi
    hi: usize,
    n_fft: usize,
    rate: f64,
    span: f64, // the prediction's step (samples)
    step_frames: usize, // and in frames, as last chosen (0: not yet)
    max_residual: f64,
    min_ratio: f64,
    apart_hz: f64,
    max_modulus: f64,
    drift_hz: f64,
    hold: u32,
    floor: f32,
    table: Vec<Complex32>,        // e^{-j 2 pi i / n_fft}
    history: Vec<Vec<Complex32>>, // a ring of the last frames' demodulated bins, [ch][band]; ``head`` the newest
    head: usize,
    // per frame of the ring and bin, summed over the channels: |u(n)|^2, u(n) u*(n - d), u(n) u*(n - 2 d), and the
    // step d they were made with (0: none): the least squares' sums are sums of these over the equations' frames,
    // so a frame's products are made once, not once per equation it is in
    p0: Vec<Vec<f64>>,
    p1: Vec<Vec<Complex64>>,
    p2: Vec<Vec<Complex64>>,
    steps: [usize; Self::FRAMES],
    centers: VecDeque<i64>,       // the frames' centres before this one, newest first
    xa: Vec<Complex32>,           // this frame's analysis bins, [ch][band]
    last_xa: Vec<Complex32>,      // the last frame's, channel 0, and its synthesis bins: a bin's rotation when taken
    last_y: Vec<Complex32>,
    psi: Vec<[f64; 2]>,           // per bin: each tone's rotation (its synthesis phase less its analysis phase)
    active: Vec<bool>,
    last_arg: Vec<[f64; 2]>,      // per bin: the roots' angles of the last frame's fit (NaN: not found yet, or none)
    last_fit: Vec<[Complex64; 2]>, // per bin: that fit's p1 and p2 (NaN: no fit the frame before)
    run: Vec<u32>,                // per bin: the frames in a row its fit held still
    forgotten: bool,              // no bin's hold kept (forget() done since): forget() has nothing to do
}

impl Clone for TwoTones {
    fn clone(&self) -> TwoTones {
        TwoTones {
            on: self.on,
            lo: self.lo,
            hi: self.hi,
            n_fft: self.n_fft,
            rate: self.rate,
            span: self.span,
            step_frames: self.step_frames,
            max_residual: self.max_residual,
            min_ratio: self.min_ratio,
            apart_hz: self.apart_hz,
            max_modulus: self.max_modulus,
            drift_hz: self.drift_hz,
            hold: self.hold,
            floor: self.floor,
            table: self.table.clone(),
            history: self.history.clone(),
            head: self.head,
            p0: self.p0.clone(),
            p1: self.p1.clone(),
            p2: self.p2.clone(),
            steps: self.steps,
            centers: self.centers.with_room(),
            xa: self.xa.clone(),
            last_xa: self.last_xa.clone(),
            last_y: self.last_y.clone(),
            psi: self.psi.clone(),
            active: self.active.clone(),
            last_arg: self.last_arg.clone(),
            last_fit: self.last_fit.clone(),
            run: self.run.clone(),
            forgotten: self.forgotten,
        }
    }

    /// Into this one's buffers (the same shape), nothing allocated: its table is the same.
    fn clone_from(&mut self, source: &TwoTones) {
        let TwoTones {
            on, lo, hi, n_fft, rate, span, step_frames, max_residual, min_ratio, apart_hz, max_modulus, drift_hz, hold,
            floor, table: _, history, head, p0, p1, p2, steps, centers, xa, last_xa, last_y, psi, active, last_arg,
            last_fit, run, forgotten,
        } = source;
        self.on = *on;
        self.lo = *lo;
        self.hi = *hi;
        self.n_fft = *n_fft;
        self.rate = *rate;
        self.span = *span;
        self.step_frames = *step_frames;
        self.max_residual = *max_residual;
        self.min_ratio = *min_ratio;
        self.apart_hz = *apart_hz;
        self.max_modulus = *max_modulus;
        self.drift_hz = *drift_hz;
        self.hold = *hold;
        self.floor = *floor;
        self.history.clone_from(history);
        self.head = *head;
        self.p0.clone_from(p0);
        self.p1.clone_from(p1);
        self.p2.clone_from(p2);
        self.steps = *steps;
        self.centers.clone_from(centers);
        self.xa.clone_from(xa);
        self.last_xa.clone_from(last_xa);
        self.last_y.clone_from(last_y);
        self.psi.clone_from(psi);
        self.active.clone_from(active);
        self.last_arg.clone_from(last_arg);
        self.last_fit.clone_from(last_fit);
        self.run.clone_from(run);
        self.forgotten = *forgotten;
    }
}

impl TwoTones {
    /// The frames kept: the oldest read is ``rows - 1 + 2 d`` back, d up to 6.
    const FRAMES: usize = 24;

    fn new(ch: usize, bins: usize, n_fft: usize, rate: f64, cfg: &Config) -> TwoTones {
        let zc = Complex32::new(0.0, 0.0);
        let bin = |hz: f64| ((hz * n_fft as f64 / rate) as usize).min(bins - 1);
        let lo = bin(cfg.mid_hz - cfg.crossover_range_hz - cfg.crossover_width_hz).max(1);
        let hi = bin(cfg.two_tone_top_hz).max(lo);
        let band = hi - lo + 1;
        TwoTones {
            on: cfg.two_tones,
            lo,
            hi,
            n_fft,
            rate,
            span: cfg.two_tone_span_ms * rate / 1000.0,
            step_frames: 0,
            max_residual: cfg.two_tone_residual,
            min_ratio: cfg.two_tone_ratio,
            apart_hz: cfg.two_tone_apart_hz,
            max_modulus: cfg.two_tone_modulus,
            drift_hz: cfg.two_tone_drift_hz,
            hold: cfg.two_tone_hold,
            floor: cfg.two_tone_floor as f32,
            table: (0..n_fft)
                .map(|i| {
                    let a = -TWO_PI * i as f64 / n_fft as f64;
                    Complex32::new(a.cos() as f32, a.sin() as f32)
                })
                .collect(),
            history: vec![vec![zc; ch * band]; Self::FRAMES],
            head: 0,
            p0: vec![vec![0.0; band]; Self::FRAMES],
            p1: vec![vec![Complex64::new(0.0, 0.0); band]; Self::FRAMES],
            p2: vec![vec![Complex64::new(0.0, 0.0); band]; Self::FRAMES],
            steps: [0; Self::FRAMES],
            centers: VecDeque::with_capacity(Self::FRAMES + 1),
            xa: vec![zc; ch * band],
            last_xa: vec![zc; band],
            last_y: vec![zc; band],
            psi: vec![[0.0; 2]; band],
            active: vec![false; band],
            last_arg: vec![[f64::NAN; 2]; band],
            last_fit: vec![[Complex64::new(f64::NAN, f64::NAN); 2]; band],
            run: vec![0; band],
            forgotten: true,
        }
    }

    /// The two roots of z^2 = p1 z + p2 (the prediction's two tones, a step of it each), the one of the greater
    /// angle first.
    fn roots(p1: Complex64, p2: Complex64) -> (Complex64, Complex64) {
        let root = (p1 * p1 + p2 * 4.0).sqrt();
        let (z1, z2) = ((p1 + root) * 0.5, (p1 - root) * 0.5);
        if z1.arg() < z2.arg() { (z2, z1) } else { (z1, z2) }
    }

    /// A new stream: no frames before its first.
    fn restart(&mut self) {
        self.centers.clear();
        self.steps = [0; Self::FRAMES];
        self.forget();
    }

    /// No bin a fit's: each hold starts anew (its frames in a row, none before a gap counted).
    fn forget(&mut self) {
        if self.forgotten {
            return;
        }
        self.forgotten = true;
        self.active.iter_mut().for_each(|a| *a = false);
        self.run.iter_mut().for_each(|r| *r = 0);
        self.last_arg.iter_mut().for_each(|a| *a = [f64::NAN; 2]);
        self.last_fit.iter_mut().for_each(|p| *p = [Complex64::new(f64::NAN, f64::NAN); 2]);
    }

    /// This frame's analysis bins of one channel (``spec``, the vocoder's, its crossover's gain on).
    fn analysis(&mut self, spec: &[Complex32], c: usize) {
        if self.on {
            let band = self.hi - self.lo + 1;
            self.xa[c * band..(c + 1) * band].copy_from_slice(&spec[self.lo..=self.hi]);
        }
    }

    /// The frame (centred on ``center`` of the source) after the vocoder's: the synthesis coefficients (``coeff``,
    /// [ch, bins]) of the bins that are two tones set again, ``phase`` (the synthesis phases the next frame goes on
    /// from) with them. ``gain`` the crossover's, ``peak`` the frame's loudest joint magnitude.
    #[allow(clippy::too_many_arguments)]
    fn frame(&mut self, coeff: &mut [Complex32], phase: &mut [f32], gain: &[f32], ch: usize, bins: usize, center: i64,
             synthesis_hop: i64, peak: f32) {
        if !self.on {
            return;
        }
        let (lo, band) = (self.lo, self.hi - self.lo + 1);
        let nf = self.n_fft as i64;
        let h0 = self.predict_step(center);
        let d = self.step_frames.max(1);
        let rows = d.max(2);
        let need = rows - 1 + 2 * d; // the oldest frame read
        // the frames evenly apart (the time map's hop, to a sample), and closer than the synthesis's
        let even = h0 > 0
            && h0 < synthesis_hop
            && self.centers.len() >= need
            && (0..need - 1).all(|i| ((self.centers[i] - self.centers[i + 1]) - h0).abs() <= 1);
        // this frame demodulated (u = x e^{-j w_k t}) into the ring. A frame paired alone (below): an
        // even frame's equations read the frames of its span, all paired (``steps``), so an unpaired frame's bins
        // are never read into a fit (sped up, no frame is: the table's reads and the ring's writes saved)
        self.head = (self.head + Self::FRAMES - 1) % Self::FRAMES;
        let paired = h0 > 0 && h0 < synthesis_hop && self.centers.len() >= 2 * d;
        if paired {
            self.demodulate(ch, lo, band, center, nf);
        }
        // this frame's products with the frames d and 2 d before it
        self.steps[self.head] = if paired { d } else { 0 };
        if paired {
            self.products(ch, band, d);
        }
        // every frame the equations read made with this step
        let at = |f: usize| (self.head + f) % Self::FRAMES;
        let even = even && (0..rows + 2 * d).all(|f| self.steps[at(f)] == d);
        if even {
            let fit = self.fit_of(center, d, rows, h0, synthesis_hop, peak, ch, bins, nf);
            self.forgotten = false;
            for i in 0..band {
                self.fit_bin(i, &fit, gain, coeff, phase);
            }
        } else {
            self.forget(); // frames not evenly apart (or too few): no hold runs across them
        }
        self.last_xa.copy_from_slice(&self.xa[..band]);
        self.last_y.copy_from_slice(&coeff[lo..=self.hi]);
        self.centers.push_front(center);
        self.centers.truncate(Self::FRAMES);
    }

    /// The span from the last frame's centre to ``center`` (0: none before), the prediction's step in frames
    /// (``step_frames``) chosen again when it moved (frame's).
    fn predict_step(&mut self, center: i64) -> i64 {
        // the prediction's step: d frames, about the span. Kept while the span is within 0.6 of it in frames: the
        // hop is the time map's rounded to a sample, and where the span is a whole number and a half of them (-55 %:
        // 2.5) the nearest whole number changed from frame to frame, so no run of frames ever shared a step and no
        // bin was fitted at that tempo
        let h0 = self.centers.front().map_or(0, |&p| center - p);
        if h0 > 0 {
            let frames = self.span / h0 as f64;
            if self.step_frames == 0 || (frames - self.step_frames as f64).abs() > 0.6 {
                self.step_frames = (frames.round() as usize).clamp(1, 6);
            }
        }
        h0
    }

    /// This frame (centred on ``center``) demodulated into the ring's newest (frame's).
    fn demodulate(&mut self, ch: usize, lo: usize, band: usize, center: i64, nf: i64) {
        let now = &mut self.history[self.head];
        // the table's index, k t mod n_fft, a bin on: one addition (no division a bin)
        let turn = center.rem_euclid(nf) as usize;
        let mut index = ((lo as i64 * center).rem_euclid(nf)) as usize;
        for i in 0..band {
            let w = self.table[index];
            for c in 0..ch {
                now[c * band + i] = self.xa[c * band + i] * w;
            }
            index += turn;
            if index >= self.n_fft {
                index -= self.n_fft;
            }
        }
    }

    /// The ring's newest frame's products with the frames ``d`` and 2 ``d`` before it (frame's).
    fn products(&mut self, ch: usize, band: usize, d: usize) {
        let at = |f: usize| (self.head + f) % Self::FRAMES;
        let (now, one, two) = (&self.history[at(0)], &self.history[at(d)], &self.history[at(2 * d)]);
        let wide = |v: Complex32| Complex64::new(v.re as f64, v.im as f64);
        for i in 0..band {
            let (mut q0, mut q1, mut q2) = (0f64, Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
            for c in 0..ch {
                let u = wide(now[c * band + i]);
                q0 += u.norm_sqr();
                q1 += u * wide(one[c * band + i]).conj();
                q2 += u * wide(two[c * band + i]).conj();
            }
            self.p0[self.head][i] = q0;
            self.p1[self.head][i] = q1;
            self.p2[self.head][i] = q2;
        }
    }

    /// An even frame's fit (centred on ``center``, ``d`` frames a step, ``rows`` equations, ``h0`` its hop) (frame's).
    #[allow(clippy::too_many_arguments)]
    fn fit_of(&self, center: i64, d: usize, rows: usize, h0: i64, synthesis_hop: i64, peak: f32, ch: usize, bins: usize,
              nf: i64) -> TwoTonesFit {
        let step = (center - self.centers[2 * d - 1]) as f64 / 2.0; // d frames (samples)
        let ha_now = h0 as f64;
        let hs = synthesis_hop as f64;
        let apart = TWO_PI * self.apart_hz * step / self.rate;
        let drift = TWO_PI * self.drift_hz * step / self.rate;
        let floor = self.floor * peak;
        // each equation's frames in the ring: y's, x1's, x2's (the rows: d <= 6)
        let mut rows_at = [(0usize, 0usize, 0usize); 6];
        for (r, f) in rows_at.iter_mut().enumerate().take(rows) {
            *f = ((self.head + r) % Self::FRAMES, (self.head + r + d) % Self::FRAMES,
                  (self.head + r + 2 * d) % Self::FRAMES);
        }
        TwoTonesFit { ch, bins, d, rows, rows_at, center, nf, step, ha_now, hs, apart, drift, floor }
    }

    /// Bin ``i``'s fit in an even frame (``f``): its two tones set again where they hold (frame's).
    fn fit_bin(&mut self, i: usize, f: &TwoTonesFit, gain: &[f32], coeff: &mut [Complex32], phase: &mut [f32]) {
        type C = Complex64;
        let TwoTonesFit { rows, rows_at, apart, drift, floor, .. } = *f;
        let at = |f: usize| (self.head + f) % Self::FRAMES;
        let z0 = C::new(0.0, 0.0);
        let k = self.lo + i;
        let mut fitted = false;
        let mut judged = false; // fitted at all this frame (else its hold starts anew)
        let e_now = self.p0[at(0)][i];
        if gain[k] > 0.5 && e_now.sqrt() as f32 > floor {
            // the least squares of u(n) = p1 u(n - d) + p2 u(n - 2 d), ``rows`` equations a channel: with
            // y = u(n - r), x1 = u(n - r - d), x2 = u(n - r - 2 d), the sums of |x1|^2, |x2|^2, x1* x2,
            // x1* y, x2* y and |y|^2 over them. The bin's own sums over its rows, in their
            // order (as the band's six sums vectors were made, a row at a time), where they are read
            let (mut bb, mut a11, mut a22) = (0f64, 0f64, 0f64);
            let (mut b1, mut b2, mut a12) = (z0, z0, z0);
            for &(f0, f1, f2) in &rows_at[..rows] {
                bb += self.p0[f0][i];
                a11 += self.p0[f1][i];
                a22 += self.p0[f2][i];
                b1 += self.p1[f0][i];
                b2 += self.p2[f0][i];
                a12 += self.p1[f1][i];
            }
            let a12 = a12.conj();
            let det = a11 * a22 - a12.norm_sqr();
            if det > 1e-9 * a11 * a22 && bb > 0.0 {
                judged = true;
                let p1 = (b1 * a22 - a12 * b2) / det;
                let p2 = (b2 * a11 - a12.conj() * b1) / det;
                // the residual, |b|^2 - p^H A^H b, before the roots: most bins end here
                let residual = ((bb - (p1.conj() * b1 + p2.conj() * b2).re) / bb).max(0.0);
                let (still, angles, roots) = self.fit_roots(i, (p1, p2), residual, apart, drift);
                self.run[i] = if still { self.run[i] + 1 } else { 0 };
                self.last_arg[i] = angles;
                self.last_fit[i] = [p1, p2];
                if let Some((z1, z2)) = roots.filter(|_| self.run[i] >= self.hold) {
                    fitted = self.set_two_tones(i, f, (z1, z2), e_now, bb, coeff, phase);
                }
            }
        }
        if !judged {
            // too quiet, outside the band or no fit: the frames in a row end here
            self.run[i] = 0;
            self.last_arg[i] = [f64::NAN; 2];
            self.last_fit[i] = [Complex64::new(f64::NAN, f64::NAN); 2];
        }
        self.active[i] = fitted;
    }

    /// Bin ``i``'s fit (``p1``, ``p2``; its ``residual``): (its roots held still, their angles, the roots: two steady
    /// tones further ``apart`` than the least) (fit_bin's).
    fn fit_roots(&mut self, i: usize, (p1, p2): (Complex64, Complex64), residual: f64, apart: f64, drift: f64)
                 -> (bool, [f64; 2], Option<(Complex64, Complex64)>) {
        type C = Complex64;
        let mut still = false;
        let mut angles = [f64::NAN; 2];
        let mut roots = None;
        if residual < self.max_residual {
            let (z1, z2) = Self::roots(p1, p2);
            let steady = |z: C| (z.norm() - 1.0).abs() < self.max_modulus;
            if steady(z1) && steady(z2) {
                angles = [z1.arg(), z2.arg()];
                if wrap(angles[0] - angles[1]).abs() > apart {
                    // held still: both tones where the last frame's fit had them, whatever that fit
                    // was worth (its roots found only now, when asked for: a fit that ended at its
                    // residual left none)
                    if self.last_arg[i][0].is_nan() {
                        let (l1, l2) = Self::roots(self.last_fit[i][0], self.last_fit[i][1]);
                        self.last_arg[i] = [l1.arg(), l2.arg()];
                    }
                    still = wrap(angles[0] - self.last_arg[i][0]).abs() < drift
                        && wrap(angles[1] - self.last_arg[i][1]).abs() < drift;
                    roots = Some((z1, z2));
                }
            }
        }
        (still, angles, roots)
    }

    /// Bin ``i``'s two tones (the roots ``z1``, ``z2``) set again in ``coeff`` and ``phase``, where neither is far
    /// louder than the bin (``e_now``, ``bb``: its energies); true: set (fit_bin's).
    #[allow(clippy::too_many_arguments)]
    fn set_two_tones(&mut self, i: usize, f: &TwoTonesFit, (z1, z2): (Complex64, Complex64), e_now: f64, bb: f64,
                     coeff: &mut [Complex32], phase: &mut [f32]) -> bool {
        type C = Complex64;
        let TwoTonesFit { ch, bins, d, center, nf, step, ha_now, hs, .. } = *f;
        let band = self.hi - self.lo + 1;
        let get =|f: usize, c: usize| -> C {
            let v = self.history[(self.head + f) % Self::FRAMES][c * band + i];
            C::new(v.re as f64, v.im as f64)
        };
        let z0 = C::new(0.0, 0.0);
        let k = self.lo + i;
        let mut fitted = false;
        // each channel's two amplitudes at this frame, from u(n) and u(n - d)
        let (i1, i2) = (z1.inv(), z2.inv());
        let mut amps = [[z0; 2]; 2];
        let (mut e1, mut e2) = (0f64, 0f64);
        for c in 0..ch.min(2) {
            let (u0, u1) = (get(0, c), get(d, c));
            let a2 = (u1 - u0 * i1) / (i2 - i1);
            let a1 = u0 - a2;
            amps[c] = [a1, a2];
            e1 += a1.norm_sqr();
            e2 += a2.norm_sqr();
        }
        let ratio = (e1.min(e2) / e1.max(e2).max(1e-30)).sqrt();
        // neither tone far louder than the bin (two near roots: a difference of large numbers)
        if ratio > self.min_ratio && e1 + e2 < 4.0 * e_now.max(1e-30) + 4.0 * bb / (2 * ch) as f64 {
            if !self.active[i] {
                // from the vocoder's rotation of the bin's last frame
                let rot = (self.last_y[i] * self.last_xa[i].conj()).arg() as f64;
                self.psi[i] = [rot; 2];
            }
            let wk = TWO_PI * k as f64 / self.n_fft as f64;
            for (t, z) in [z1, z2].iter().enumerate() {
                let w = wk + z.arg() / step;
                self.psi[i][t] = wrap(self.psi[i][t] + w * (hs - ha_now));
            }
            let back = self.table[((k as i64 * center).rem_euclid(nf)) as usize].conj();
            let back = C::new(back.re as f64, back.im as f64);
            for c in 0..ch.min(2) {
                let y = (amps[c][0] * C::from_polar(1.0, self.psi[i][0])
                    + amps[c][1] * C::from_polar(1.0, self.psi[i][1]))
                    * back;
                coeff[c * bins + k] = Complex32::new(y.re as f32, y.im as f32);
                phase[c * bins + k] = y.arg() as f32;
            }
            fitted = true;
        }
        fitted
    }
}

/// An even frame's fit (TwoTones::frame's): what each bin's reads (its step ``d`` frames, its ``rows``
/// equations' frames in the ring, its hops, its limits).
#[derive(Clone, Copy)]
struct TwoTonesFit {
    ch: usize,
    bins: usize,
    d: usize,
    rows: usize,
    rows_at: [(usize, usize, usize); 6],
    center: i64,
    nf: i64,
    step: f64,
    ha_now: f64,
    hs: f64,
    apart: f64,
    drift: f64,
    floor: f32,
}

/// The noise's bins of the upper band (``Config::noise_peak_db``): what tells them from a partial's, and the frame's
/// work.
struct NoiseBins {
    peak_ratio: f64,          // a partial's peak over its neighbourhood's background
    reach: usize,             // the neighbourhood, either side
    lobe: usize,              // a partial's bins, either side of its peak
    to_detector: Vec<u32>,    // per bin: the event detector's bin at its frequency
    rng: u64,                 // xorshift64
    level: Vec<f32>,          // per bin: 1, or a noise's bin's level kept
    partial: Vec<bool>,
    logs: Vec<f32>,           // mark_partials's
}

impl Clone for NoiseBins {
    fn clone(&self) -> NoiseBins {
        NoiseBins {
            peak_ratio: self.peak_ratio,
            reach: self.reach,
            lobe: self.lobe,
            to_detector: self.to_detector.clone(),
            rng: self.rng,
            level: self.level.clone(),
            partial: self.partial.clone(),
            logs: self.logs.with_room(),
        }
    }

    /// Into this one's buffers (the same shape), nothing allocated.
    fn clone_from(&mut self, source: &NoiseBins) {
        let NoiseBins { peak_ratio, reach, lobe, to_detector, rng, level, partial, logs: _ } = source;
        self.peak_ratio = *peak_ratio;
        self.reach = *reach;
        self.lobe = *lobe;
        self.to_detector.clone_from(to_detector);
        self.rng = *rng;
        self.level.clone_from(level);
        self.partial.clone_from(partial);
    }
}

impl NoiseBins {
    /// The share of a frame's level a fully turned (random) bin keeps overlap-added with its neighbours, measured on
    /// pink noise: four hops of a periodic Hann, not zero-padded (a turned spectrum spreads past the window, cut by
    /// it; 0.19 at 1.5 times zero padding).
    const UNRELATED: f64 = 0.26;

    /// A frame's partials (``joint``: its joint magnitude): those of the event detector's frame (``detected``: over
    /// this band's bins, ``Detector::band_partials``) and those this frame's own spectrum shows.
    fn classify(&mut self, joint: &[f32], detected: Option<&[u64]>) {
        match detected {
            Some(d) => {
                for (m, t) in self.partial.iter_mut().enumerate() {
                    *t = (d[m >> 6] >> (m & 63)) & 1 != 0;
                }
            }
            None => self.partial.iter_mut().for_each(|t| *t = false),
        }
        let partial = &mut self.partial;
        mark_partials(joint, 0, self.peak_ratio, self.reach, self.lobe, &mut self.logs,
                      |a, b| partial[a..b].fill(true));
    }

    /// The noise's bins of a frame (``joint``: its joint magnitude) turned by up to ``jitter`` of a turn at random,
    /// every channel alike (the stereo image kept), and their level kept: a turn of up to j turns keeps sinc(j) of
    /// a bin's relation to the next frame (rho), and the level is 1 / sqrt(rho^2 + (1 - rho^2) UNRELATED). The
    /// partials are ``classify``'s.
    fn turn(&mut self, synthesis_phase: &mut [f32], ch: usize, jitter: f64) {
        let bins = self.partial.len();
        let rho = (PI * jitter).sin() / (PI * jitter);
        let level = (1.0 / (rho * rho + (1.0 - rho * rho) * Self::UNRELATED).sqrt()) as f32;
        self.level.iter_mut().for_each(|g| *g = 1.0);
        for m in 0..bins {
            if self.partial[m] {
                continue;
            }
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            let u = (self.rng >> 11) as f64 / (1u64 << 53) as f64;
            let turn = (jitter * (u - 0.5) * TWO_PI) as f32;
            for c in 0..ch {
                synthesis_phase[c * bins + m] = wrap32(synthesis_phase[c * bins + m] + turn);
            }
            self.level[m] = level;
        }
    }
}

/// A crossover between two vocoders, per bin of an ``n_fft`` grid at ``rate``: 0 below ``hz - width / 2``,
/// 1 above ``hz + width / 2``, sin^2 between (``high``; else its complement).
fn crossover_gain(n_fft: usize, rate: f64, hz: f64, width: f64, high: bool) -> Vec<f32> {
    (0..n_fft / 2 + 1).map(|k| crossover_at(k as f64 * rate / n_fft as f64, hz, width, high)).collect()
}

fn crossover_at(f: f64, hz: f64, width: f64, high: bool) -> f32 {
    let t = ((f - (hz - 0.5 * width)) / width).clamp(0.0, 1.0);
    let g = (0.5 * PI * t).sin().powi(2);
    (if high { g } else { 1.0 - g }) as f32
}

/// ``gain`` (``crossover_gain``'s, its bins ``bin_hz`` apart) moved from ``from_hz`` to ``to_hz``: only the bins
/// either ramp covers set again.
fn move_crossover(gain: &mut [f32], bin_hz: f64, from_hz: f64, to_hz: f64, width: f64, high: bool) {
    let a = ((from_hz.min(to_hz) - 0.5 * width) / bin_hz).floor().max(0.0) as usize;
    let b = (((from_hz.max(to_hz) + 0.5 * width) / bin_hz).ceil() as usize + 1).min(gain.len());
    for (k, g) in gain.iter_mut().enumerate().take(b).skip(a) {
        *g = crossover_at(k as f64 * bin_hz, to_hz, width, high);
    }
}

/// The crossover's frequency this frame: from ``hz`` (the last frame's), downhill on
/// ``joint`` (the low band's joint magnitude, bins ``bin_hz`` apart, summed over 3 bins) by ``slew_hz`` at most, to
/// the valley nearest it, inside ``default_hz`` +- ``range_hz``. A voice's partial gliding across a fixed crossover
/// was the sum of two vocoders' unrelated phases, its level beating (a vibrato's harmonic there trembled at -50 %);
/// between the partials a valley is moved through by none.
fn valley(joint: &[f32], bin_hz: f64, hz: f64, default_hz: f64, range_hz: f64, slew_hz: f64) -> f64 {
    let lo = (((default_hz - range_hz) / bin_hz).ceil() as usize).max(2);
    let hi = (((default_hz + range_hz) / bin_hz).floor() as usize).min(joint.len().saturating_sub(3));
    if hi <= lo {
        return default_hz;
    }
    let level = |m: usize| joint[m - 1] + joint[m] + joint[m + 1];
    let mut k = ((hz / bin_hz).round() as usize).clamp(lo, hi);
    for _ in 0..(slew_hz / bin_hz).round() as usize {
        let (down, here, up) = (level(k - 1), level(k), level(k + 1));
        if down < here && down <= up && k > lo {
            k -= 1;
        } else if up < here && k < hi {
            k += 1;
        } else {
            break;
        }
    }
    k as f64 * bin_hz
}

impl UpperVocoder {
    /// The band from ``Config::mid_hz`` up, a window of ``length``; the event detector's bins ``detector_bin_hz``
    /// wide.
    fn new(ch: usize, length: usize, rate: f64, cfg: &Config, detector_bin_hz: f64,
           planner: &mut RealFftPlanner<f32>) -> UpperVocoder {
        let oversampling = cfg.upper_oversampling;
        let n_fft = fast_even_length((length as f64 * oversampling).ceil() as usize);
        let bins = n_fft / 2 + 1;
        let zc = Complex32::new(0.0, 0.0);
        let fft = planner.plan_fft_forward(n_fft);
        let ifft = planner.plan_fft_inverse(n_fft);
        let gain = crossover_gain(n_fft, rate, cfg.mid_hz, cfg.crossover_width_hz, true);
        let bin_hz = rate / n_fft as f64;
        let noise = NoiseBins {
            peak_ratio: 10f64.powf(cfg.noise_peak_db / 10.0),
            reach: 1.max((cfg.noise_median_hz / bin_hz).round() as usize),
            lobe: (cfg.noise_lobe_hz / bin_hz).round() as usize,
            to_detector: (0..bins).map(|m| (m as f64 * bin_hz / detector_bin_hz).round() as u32).collect(),
            rng: 0x9E37_79B9_7F4A_7C15,
            level: vec![1.0; bins],
            partial: vec![false; bins],
            logs: vec![0.0; bins],
        };
        UpperVocoder {
            window: periodic_hann(length),
            n_fft,
            bins,
            scratch: vec![zc; fft.get_scratch_len().max(ifft.get_scratch_len())],
            fft,
            ifft,
            input: vec![0.0; n_fft],
            coeff: vec![zc; ch * bins],
            analysis_phase: vec![0.0; ch * bins],
            synthesis_phase: vec![0.0; ch * bins],
            previous_analysis_phase: vec![0.0; ch * bins],
            previous_synthesis_phase: vec![0.0; ch * bins],
            magnitude: vec![0.0; ch * bins],
            joint: vec![0.0; bins],
            previous_joint: vec![0.0; bins],
            phase_work: PhaseWork::new(ch, bins),
            previous_center: None,
            detected: vec![0; bins.div_ceil(64)],
            gain,
            noise,
            two: TwoTones::new(ch, bins, n_fft, rate, cfg),
            reset_next: false,
        }
    }

    /// The frame about input ``center`` of the source, synthesised for an output hop of ``synthesis_hop`` into
    /// ``frames``; its noise's bins turned by up to ``jitter`` of a turn, the event detector's partials (in
    /// ``self.detected`` where ``detected``) kept.
    #[allow(clippy::too_many_arguments)]
    fn frame(&mut self, source: Src, ch: usize, center: i64, synthesis_hop: i64, tolerance: f64,
             lock_strength: f64, stereo: bool, jitter: f64, detected: bool) {
        let wl = self.window.len();
        let bins = self.bins;
        let left = center - (wl / 2) as i64;
        let frames = (source.len() / ch) as i64;
        let mut lap = frame_stats::start();
        let (two_an, polar) = self.analyse_channels(source, ch, wl, bins, left, frames, lap);
        if lap.is_some() {
            frame_stats::stage(11, &mut lap);
            frame_stats::add(11, -((two_an + polar) as i64));
            frame_stats::add(12, two_an as i64);
            frame_stats::add(13, polar as i64);
        }
        for m in 0..bins {
            let mut p = 0f64;
            for c in 0..ch {
                let v = self.magnitude[c * bins + m] as f64;
                p += v * v;
            }
            self.joint[m] = p.sqrt() as f32;
        }
        if self.previous_center.is_none() {
            self.two.restart();
        }
        frame_stats::stage(13, &mut lap);
        // (attack_reset) an attack's frame: its analysis phases (the source's frame as it is)
        let reset = std::mem::take(&mut self.reset_next);
        if let Some(previous) = self.previous_center.filter(|_| !reset) {
            self.synthesis_phases(ch, center, previous, synthesis_hop, tolerance, lock_strength, stereo, jitter,
                                  detected, &mut lap);
        } else {
            self.synthesis_phase.copy_from_slice(&self.analysis_phase);
        }
        frame_stats::stage(17, &mut lap);
        // the bins that are two tones, each tone at its own phase advance
        let peak = self.joint.iter().fold(0f32, |m, &v| m.max(v));
        self.two.frame(&mut self.coeff, &mut self.synthesis_phase, &self.gain, ch, bins, center, synthesis_hop, peak);
        frame_stats::stage(18, &mut lap);
        std::mem::swap(&mut self.previous_analysis_phase, &mut self.analysis_phase);
        std::mem::swap(&mut self.previous_synthesis_phase, &mut self.synthesis_phase);
        self.previous_joint.copy_from_slice(&self.joint);
        self.previous_center = Some(center);
    }

    /// Each channel's window about ``left`` analysed (frame's): its spectrum in the coefficients, the two tones', its
    /// magnitudes and phases; (the two tones' time, the polar's: ns, while ``lap`` times the stages).
    #[allow(clippy::too_many_arguments)]
    fn analyse_channels(&mut self, source: Src, ch: usize, wl: usize, bins: usize, left: i64, frames: i64,
                        lap: Option<std::time::Instant>) -> (u64, u64) {
        let mut two_an = 0u64;
        let mut polar = 0u64;
        // each channel's window read from the source straight into the FFT's input, centred
        // (``put_centred``; 0 outside the source), its spectrum straight into the coefficients
        let (k0, k1) = ((-left).clamp(0, wl as i64) as usize, (frames - left).clamp(0, wl as i64) as usize);
        // the window's samples read once (a stems' mix made there first: stems.rs Src)
        let seg = if k0 < k1 {
            source.read((left + k0 as i64) as usize * ch, (left + k1 as i64) as usize * ch)
        } else {
            Span::EMPTY
        };
        for c in 0..ch {
            let window = &self.window;
            put_centred(&mut self.input, wl, k0, k1, |k| seg[(k - k0) * ch + c] * window[k]);
            let spec = &mut self.coeff[c * bins..(c + 1) * bins];
            self.fft.process_with_scratch(&mut self.input, spec, &mut self.scratch).ok();
            for (v, g) in spec.iter_mut().zip(self.gain.iter()) {
                *v *= *g;
            }
            let t0 = lap.map(|_| std::time::Instant::now());
            self.two.analysis(spec, c);
            let t1 = lap.map(|_| std::time::Instant::now());
            vk::magnitude(&mut self.magnitude[c * bins..(c + 1) * bins], spec);
            vk::phase(&mut self.analysis_phase[c * bins..(c + 1) * bins], spec);
            if let (Some(t0), Some(t1)) = (t0, t1) {
                two_an += (t1 - t0).as_nanos() as u64;
                polar += t1.elapsed().as_nanos() as u64;
            }
        }
        (two_an, polar)
    }

    /// The synthesis phases and coefficients of the frame about ``center`` (``previous`` the last one's) (frame's).
    #[allow(clippy::too_many_arguments)]
    fn synthesis_phases(&mut self, ch: usize, center: i64, previous: i64, synthesis_hop: i64, tolerance: f64,
                        lock_strength: f64, stereo: bool, jitter: f64, detected: bool,
                        lap: &mut Option<std::time::Instant>) {
        let bins = self.bins;
        if jitter > 0.0 {
            self.noise.classify(&self.joint, detected.then_some(&self.detected[..]));
        }
        frame_stats::stage(14, lap);
        // turned a whole turn at random, the noise's phases are random whatever RTPGHI gives them (the phase
        // locking sets every other bin's from its peak's): only the partials' integrated
        let only = (jitter >= 1.0).then_some(self.noise.partial.as_slice());
        rtpghi_frame(
            &mut self.synthesis_phase,
            &self.analysis_phase,
            &self.joint,
            &self.previous_analysis_phase,
            &self.previous_synthesis_phase,
            &self.previous_joint,
            ch,
            bins,
            1.max(center - previous),
            synthesis_hop,
            self.n_fft,
            tolerance,
            lock_strength,
            only,
            &mut self.phase_work,
        );
        frame_stats::stage(15, lap);
        if jitter > 0.0 {
            self.noise.turn(&mut self.synthesis_phase, ch, jitter);
        }
        frame_stats::stage(16, lap);
        if stereo && ch > 1 {
            coherent_synthesis(&mut self.synthesis_phase, &self.analysis_phase, &self.magnitude, &mut self.coeff, ch,
                               bins);
        } else {
            for i in 0..ch * bins {
                let (s, c) = self.synthesis_phase[i].sin_cos();
                let mag = self.magnitude[i];
                self.coeff[i] = Complex32::new(mag * c, mag * s);
            }
        }
        if jitter > 0.0 {
            for c in 0..ch {
                for (v, g) in self.coeff[c * bins..(c + 1) * bins].iter_mut().zip(self.noise.level.iter()) {
                    *v *= *g;
                }
            }
        }
    }

    /// The frame's synthesis (``frame``'s coefficients, consumed: the inverse works in place on them) overlap-added
    /// into ``ola`` ([len, ch]): its samples from ``offset`` on, ``n`` of them, at ``base``. Straight
    /// from the inverse into the output (no frame kept apart), none where the frame falls before the output kept.
    fn overlap_add(&mut self, ola: &mut [f32], ch: usize, synthesis_hop: i64, offset: usize, base: usize, n: usize) {
        let mut lap = frame_stats::start();
        let (wl, bins) = (self.window.len(), self.bins);
        // the inverse unscaled (1 / n_fft) and the Hann^2 overlap (3/8 of the window over the hop)
        let scale = 1.0 / (self.n_fft as f32 * 0.375 * wl as f32 / synthesis_hop as f32);
        for c in 0..ch {
            let spec = &mut self.coeff[c * bins..(c + 1) * bins];
            spec[0].im = 0.0;
            spec[bins - 1].im = 0.0;
            self.ifft.process_with_scratch(spec, &mut self.input, &mut self.scratch).ok();
            let out = ola[base * ch..(base + n) * ch].chunks_exact_mut(ch);
            for ((o, j), &w) in out.zip(offset..offset + n).zip(&self.window[offset..offset + n]) {
                o[c] += centred(&self.input, wl, j) * w * scale;
            }
        }
        frame_stats::stage(19, &mut lap);
    }
}

/// The two vocoders, each bin one's (the crossover 100 Hz wide, each frame at a spectral valley within 300 Hz of
/// 1.5 kHz: ``valley``), on the same frames: one time map. The low band's below it (``Config::mid_hz``), on the
/// source decimated by ``d`` (split.rs: 8 at 48 kHz, its RTPGHI's queue a bucket queue: ``rtpghi_frame``), a long window (a voice's resolved harmonics, the bass), synthesised at its own rate
/// (its bins above the crossover dropped: ``low_gain``) and brought to the full rate by the split's lowpass where no
/// later frame reaches (``upsample_low``). The upper band's (``UpperVocoder``) on the source itself, a short window
/// every frame (a voice's unresolved harmonics: the period's shape, a vibrato followed), its noise's bins turned at
/// random as the stretch slows. A third vocoder above 6.5 kHz with a window three times as long, every third frame,
/// kept the air a little noisier, at a quarter more of the work. The windows' smear before an attack is gated, bin by
/// bin, and the attack is the source's (``restore_attack``).
struct Light {
    split: BandSplit,
    rate: f64,
    hop_low: i64,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    fft_scratch: Vec<Complex32>,
    ifft_scratch: Vec<Complex32>,
    fft_in: Vec<f32>,
    synth_out: Vec<f32>,
    window: LightWindow,
    previous_center: Option<i64>,
    low_gain: Vec<f32>, // per bin of the low band's: its share of the crossover
    upper: UpperVocoder,
    attack: AttackSpectra,
    // the low band overlap-added at its rate (from ``low_base``), and how far it is brought to the full rate.
    // In rooms made for the output's (``Stretcher::new``)
    ola_low: Vec<f32>, // [len, ch]
    weight_low: Vec<f32>,
    low_base: i64,
    up_done: i64,
    lows: Vec<Vec<f32>>, // per channel: the normalised low samples an interpolation reads (a frame's)
    cross_hz: f64,       // the crossover this frame (``valley``), and where a new stream starts it
    cross_default_hz: f64,
    cross_width_hz: f64,
}

impl Clone for Light {
    fn clone(&self) -> Light {
        Light {
            split: self.split.clone(),
            rate: self.rate,
            hop_low: self.hop_low,
            fft: self.fft.clone(),
            ifft: self.ifft.clone(),
            fft_scratch: self.fft_scratch.clone(),
            ifft_scratch: self.ifft_scratch.clone(),
            fft_in: self.fft_in.clone(),
            synth_out: self.synth_out.clone(),
            window: self.window.clone(),
            previous_center: self.previous_center,
            low_gain: self.low_gain.clone(),
            upper: self.upper.clone(),
            attack: self.attack.clone(),
            ola_low: self.ola_low.with_room(),
            weight_low: self.weight_low.with_room(),
            low_base: self.low_base,
            up_done: self.up_done,
            lows: self.lows.iter().map(Room::with_room).collect(),
            cross_hz: self.cross_hz,
            cross_default_hz: self.cross_default_hz,
            cross_width_hz: self.cross_width_hz,
        }
    }

    /// Into this one's buffers (the same shape: ``Stretcher::clone_from``), nothing allocated: its
    /// window and FFTs are the same, a frame's FFT buffers and low samples written before they are read.
    fn clone_from(&mut self, source: &Light) {
        let Light {
            split, rate, hop_low, fft: _, ifft: _, fft_scratch: _, ifft_scratch: _, fft_in: _, synth_out: _,
            window: _, previous_center, low_gain, upper, attack, ola_low, weight_low, low_base, up_done, lows: _,
            cross_hz, cross_default_hz, cross_width_hz,
        } = source;
        self.split.clone_from(split);
        self.rate = *rate;
        self.hop_low = *hop_low;
        self.previous_center = *previous_center;
        self.low_gain.clone_from(low_gain);
        self.upper.clone_from(upper);
        self.attack.clone_from(attack);
        self.ola_low.clone_from(ola_low);
        self.weight_low.clone_from(weight_low);
        self.low_base = *low_base;
        self.up_done = *up_done;
        self.cross_hz = *cross_hz;
        self.cross_default_hz = *cross_default_hz;
        self.cross_width_hz = *cross_width_hz;
    }
}

/// The event detector's FFT length: the 2^k or 3 x 2^k nearest ``n`` (the window times the
/// oversampling). The next power of two made it 8192 at 44.1 and 48 kHz (4102 and 4464 samples), 2 and 1.83
/// times the window; 6144 is 1.5 and 1.38 times it, realfft's 234 us on the A55 at 1104 MHz against 379
/// (2 x 3^3 x 5^3's and 2^8 x 3^3's, the next fast sizes, 724 and 514).
fn detector_length(n: f64) -> usize {
    let mut best = 2usize;
    let mut p = 2usize;
    while p < (4.0 * n) as usize {
        for c in [p, 3 * p] {
            if (c as f64 - n).abs() < (best as f64 - n).abs() {
                best = c;
            }
        }
        p *= 2;
    }
    best
}

/// The smallest even length of the factors 2, 3 and 5 from ``n`` up (a fast size for rustfft).
fn fast_even_length(n: usize) -> usize {
    let mut m = n.max(2) + (n & 1);
    loop {
        let mut r = m;
        for f in [2, 3, 5] {
            while r % f == 0 {
                r /= f;
            }
        }
        if r == 1 {
            return m;
        }
        m += 2;
    }
}

pub struct Stretcher {
    ch: usize,
    cfg: Config,
    low_window: usize, // the low band's vocoder's window (full-rate samples)
    reach: usize,      // the longest window of either band's
    hop: i64,
    n_fft: usize,
    bins: usize,
    detector: Detector,
    event_reach: i64,
    handover_timeout: i64,
    envelope_window: usize,
    // an attack's restoration reaches this far after its destination (and, before it, the vocoders' smear and the
    // spectra's whole window): the output is finalized the two ahead of its reading
    attack_after: i64,
    attack_ahead: i64,
    attack_lead: i64,

    source_token: Option<u64>, // the track of the stream's source (SourceId::track)
    factor: Option<f64>,
    expected_pos: Option<f64>,
    next_analysis_center: f64,
    next_synthesis_center: i64,
    previous_analysis_phase: Vec<f32>,
    previous_synthesis_phase: Vec<f32>,
    previous_joint: Vec<f32>,
    has_previous: bool,

    output_read: i64,
    finalized_until: i64,
    ola_base: i64,
    /// [len, ch]: the output overlap-added, the upper band's frames and the low band's samples once finished (no
    /// frame of the upper band reaches them after: ``upsample_low``). One buffer for the two bands (the
    /// low band's own and its weight, 1 wherever read, were two more a frame streamed through). In a
    /// room made for what is kept until it is compacted and what is made ahead (``new``), never grown past it
    /// (``process_frame``)
    ola: Vec<f32>,
    correction: Vec<f32>, // [len, ch]

    frame_map: VecDeque<(i64, i64)>,
    next_event_frame: i64,
    pending_events: VecDeque<(i64, i64, Event)>, // (destination, the input sample aligned to it, the event)

    streaming: bool,
    stream_gain: f64,
    gain_target: f64,
    unity_frames: i64,
    handover_at: Option<i64>,
    anchor_in: f64,
    anchor_out: i64,
    warming: bool,
    /// the input positions the last render's output came from, its first frame and after its last
    /// (the frame map's, where the stream is heard; the original's where it is read directly): what is heard, not
    /// a schedule of the tempos asked, which the stream's content stays behind or ahead of after a tempo change (the
    /// frames made ahead at the old one, a delay never caught up); the next call's place (expected_pos) is it
    content: Option<(f64, f64)>,
    /// the warm-up's output read from the original so far, and whether anything worked ahead during it
    /// (render_warming: its pace raised past WARM_ESCALATE_HOPS where nothing does)
    warm_out: i64,
    warm_carried: bool,
    /// (the trace) the part of the last render that took 3 ms or more (Engine::render notes it)
    pub slow: Option<&'static str>,
    /// an attack's restoration under way, and how many of its frames a render makes beyond those the
    /// render reads (usize::MAX: all at once, as Mixlyzer's; the device's engine sets a few: restore_attack)
    restoring: Option<Restoring>,
    pub restore_frames: usize,
    /// the attacks' restoration now (Config::restore_from) and its look-ahead as it is
    steer: Steer,
    /// the stream kept at unity too (MT on: the engine's): never handed over to the original, begun
    /// there warmed up (a discontinuity at unity: from the original while it warms, at the very tempo), so a bend
    /// from 0 % is the stream's at once (it warmed up first, the original at unity meanwhile: the bend came late)
    pub keep_streaming: bool,
    /// its source a deck's stems' mix off the track's levels (Engine::keep_stems): its attacks' frames'
    /// phases reset, none restored (the restoration for the track as it is only: the user's, 2026-11-24)
    stems_mixed: bool,

    // per-frame work
    coeff: Vec<Complex32>,       // [ch, bins]
    analysis_phase: Vec<f32>,    // [ch, bins]
    synthesis_phase: Vec<f32>,   // [ch, bins]
    magnitude: Vec<f32>,         // [ch, bins]
    joint: Vec<f32>,             // [bins]
    phase_work: PhaseWork,
    light: Option<Box<Light>>, // always there: taken out while a frame works on it beside the rest
    onset_energy: Vec<f64>,    // onset's: the first difference's energy and its running sums
    onset_sums: Vec<f64>,
}

impl Clone for Stretcher {
    fn clone(&self) -> Stretcher {
        Stretcher {
            ch: self.ch,
            cfg: self.cfg,
            low_window: self.low_window,
            reach: self.reach,
            hop: self.hop,
            n_fft: self.n_fft,
            bins: self.bins,
            detector: self.detector.clone(),
            event_reach: self.event_reach,
            handover_timeout: self.handover_timeout,
            envelope_window: self.envelope_window,
            attack_after: self.attack_after,
            attack_ahead: self.attack_ahead,
            attack_lead: self.attack_lead,
            source_token: self.source_token,
            factor: self.factor,
            expected_pos: self.expected_pos,
            next_analysis_center: self.next_analysis_center,
            next_synthesis_center: self.next_synthesis_center,
            previous_analysis_phase: self.previous_analysis_phase.clone(),
            previous_synthesis_phase: self.previous_synthesis_phase.clone(),
            previous_joint: self.previous_joint.clone(),
            has_previous: self.has_previous,
            output_read: self.output_read,
            finalized_until: self.finalized_until,
            ola_base: self.ola_base,
            ola: self.ola.with_room(),
            correction: self.correction.with_room(),
            frame_map: self.frame_map.with_room(),
            next_event_frame: self.next_event_frame,
            pending_events: self.pending_events.with_room(),
            streaming: self.streaming,
            stream_gain: self.stream_gain,
            gain_target: self.gain_target,
            unity_frames: self.unity_frames,
            handover_at: self.handover_at,
            anchor_in: self.anchor_in,
            anchor_out: self.anchor_out,
            warming: self.warming,
            content: self.content,
            warm_out: self.warm_out,
            warm_carried: self.warm_carried,
            slow: self.slow,
            restoring: self.restoring,
            restore_frames: self.restore_frames,
            steer: self.steer,
            keep_streaming: self.keep_streaming, stems_mixed: self.stems_mixed,
            coeff: self.coeff.clone(),
            analysis_phase: self.analysis_phase.clone(),
            synthesis_phase: self.synthesis_phase.clone(),
            magnitude: self.magnitude.clone(),
            joint: self.joint.clone(),
            phase_work: self.phase_work.clone(),
            light: self.light.clone(),
            onset_energy: self.onset_energy.with_room(),
            onset_sums: self.onset_sums.with_room(),
        }
    }

    /// The stream's state into this one's buffers, nothing allocated where both are of the same shape
    /// (channels, rate, configuration: the engine's stretchers of a deck); else a copy made. Its windows, FFTs and
    /// tables are the same then, a frame's work buffers written before they are read.
    fn clone_from(&mut self, source: &Stretcher) {
        let same = self.ch == source.ch && self.cfg == source.cfg && self.n_fft == source.n_fft
            && self.light.as_ref().map(|l| l.rate) == source.light.as_ref().map(|l| l.rate);
        if !same {
            *self = source.clone();
            return;
        }
        let Stretcher {
            ch, cfg, low_window, reach, hop, n_fft, bins, detector, event_reach, handover_timeout, envelope_window,
            attack_after, attack_ahead, attack_lead, source_token, factor, expected_pos, next_analysis_center,
            next_synthesis_center, previous_analysis_phase, previous_synthesis_phase, previous_joint, has_previous,
            output_read, finalized_until, ola_base, ola, correction, frame_map, next_event_frame, pending_events,
            streaming: _, stream_gain: _, gain_target: _, unity_frames: _, handover_at: _, anchor_in: _, anchor_out: _,
            warming: _, content: _, warm_out: _, warm_carried: _, slow: _, restoring: _, restore_frames: _,
            steer: _,
            keep_streaming: _, stems_mixed: _, coeff: _, analysis_phase: _, synthesis_phase: _, magnitude: _, joint: _,
            phase_work: _, light: _, onset_energy: _, onset_sums: _,
        } = source;
        self.ch = *ch;
        self.cfg = *cfg;
        self.low_window = *low_window;
        self.reach = *reach;
        self.hop = *hop;
        self.n_fft = *n_fft;
        self.bins = *bins;
        self.detector.clone_from(detector);
        self.event_reach = *event_reach;
        self.handover_timeout = *handover_timeout;
        self.envelope_window = *envelope_window;
        self.attack_after = *attack_after;
        self.attack_ahead = *attack_ahead;
        self.attack_lead = *attack_lead;
        self.source_token = *source_token;
        self.factor = *factor;
        self.expected_pos = *expected_pos;
        self.next_analysis_center = *next_analysis_center;
        self.next_synthesis_center = *next_synthesis_center;
        self.previous_analysis_phase.clone_from(previous_analysis_phase);
        self.previous_synthesis_phase.clone_from(previous_synthesis_phase);
        self.previous_joint.clone_from(previous_joint);
        self.has_previous = *has_previous;
        self.output_read = *output_read;
        self.finalized_until = *finalized_until;
        self.ola_base = *ola_base;
        self.ola.clone_from(ola);
        self.correction.clone_from(correction);
        self.frame_map.clone_from(frame_map);
        self.next_event_frame = *next_event_frame;
        self.pending_events.clone_from(pending_events);
        self.clone_stream_from(source);
    }
}

impl Stretcher {
    /// Clone_from's rest: the stream's state, its phase work, its light stretch.
    fn clone_stream_from(&mut self, source: &Stretcher) {
        let Stretcher {
            streaming, stream_gain, gain_target, unity_frames, handover_at, anchor_in, anchor_out, warming, content,
            warm_out, warm_carried, slow, restoring, restore_frames, steer, keep_streaming, stems_mixed, phase_work, light,
            ..
        } = source;
        self.streaming = *streaming;
        self.stream_gain = *stream_gain;
        self.gain_target = *gain_target;
        self.unity_frames = *unity_frames;
        self.handover_at = *handover_at;
        self.anchor_in = *anchor_in;
        self.anchor_out = *anchor_out;
        self.warming = *warming;
        self.content = *content;
        self.warm_out = *warm_out;
        self.warm_carried = *warm_carried;
        self.slow = *slow;
        self.restoring = *restoring;
        self.restore_frames = *restore_frames;
        self.steer = *steer;
        self.keep_streaming = *keep_streaming;
        self.stems_mixed = *stems_mixed;
        self.phase_work.clone_from(phase_work);
        self.light.clone_from(light);
    }
}

/// The attacks' restoration as steered (Stretcher::steer_restoration): on, and its look-ahead as it is
/// (output frames: to attack_ahead a hop a call, so its frames come no more at once; at once to none).
#[derive(Clone, Copy, Default)]
struct Steer {
    on: bool,
    ahead: i64,
}

/// An attack's restoration under way (Stretcher::restore_attack): what it was begun with, the next of
/// its frames to make, and the output frame up to which its sum is in the correction.
#[derive(Clone, Copy)]
struct Restoring {
    at: i64,
    destination: i64,
    amount_low: f64,
    factor: f64,
    lo: i64,
    fin: i64,
    t0: i64,
    first: i64,
    last: i64,
    next: i64,
    flushed: i64,
}

/// An attack's restoration's frames' constants (Stretcher::restore_attack's): the attack's place, its
/// frames' length and bins, its fades' boundaries, where its addition begins, the smoothing's spread, the output's
/// copy's start.
#[derive(Clone, Copy)]
struct AttackSpan {
    at: i64,
    destination: i64,
    factor: f64,
    ch: usize,
    n: usize,
    bins: usize,
    half: i64,
    fade: i64,
    boundary: i64,
    src_boundary: i64,
    add_from: i64,
    spread: usize,
    t0: i64,
}

/// (attack_powers') ``n`` frames of a source from ``lo`` read once (its frames within it; 0 outside the source).
struct Frames<'a> {
    a: i64,
    b: i64,
    ch: usize,
    s: Span<'a>,
}

impl<'a> Frames<'a> {
    fn of(source: Src<'a>, ch: usize, lo: i64, n: usize) -> Frames<'a> {
        let frames = (source.len() / ch) as i64;
        let (a, b) = (lo.clamp(0, frames), (lo + n as i64).clamp(0, frames));
        Frames { a, b, ch, s: source.read(a as usize * ch, b as usize * ch) }
    }

    fn at(&self, i: i64, k: usize) -> f32 {
        if i >= self.a && i < self.b { self.s[(i - self.a) as usize * self.ch + k] } else { 0.0 }
    }
}

/// (Stretcher::restore_attack's) 1 up to ``fade`` before ``edge``, a sin^2 fade to 0 at it.
#[inline(always)]
fn fade_before(fade: i64, t: i64, edge: i64) -> f32 {
    if t >= edge {
        0.0
    } else if t + fade <= edge {
        1.0
    } else {
        (0.5 * std::f32::consts::PI * (edge - t) as f32 / fade as f32).sin().powi(2)
    }
}

#[cfg(any(test, feature = "testing"))]
thread_local! {
    /// (the tests') the most frames of attacks' restorations made in one render (each a part of a ms of the device's
    /// work: all of an attack's at once were 8 - 21 ms)
    pub static RESTORE_FRAMES_AT_ONCE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "testing"))]
thread_local! {
    /// (the tests') the renders in which a warm-up was taken at Mixlyzer's pace (its burst: tens of ms of a tick on
    /// the device)
    pub static WARM_BURSTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "testing"))]
thread_local! {
    /// (the tests') the streams started whole in a render (off unity, away from where the last one ended): a tick's
    /// 24 - 48 ms of work on the device, a dropout; every path there prepares its stream ahead or warms it up
    pub static COLD_STARTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// (the tests') the streams begun warming up (each a few ms of the device's work)
    pub static WARM_BEGINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Stretcher {
    const UNITY_EPS: f64 = 1e-8;
    const POSITION_EPS: f64 = 1e-4;
    const COMPACT_AFTER: i64 = 32_768;
    const XFADE_FRAMES: f64 = 256.0;
    // the time map's frame held this near the last frame's step (its rounding only: retime anchors it where the
    // stream is, so a tempo change is never caught up)
    const CATCHUP_RATIO: f64 = 0.02;
    const ONSET_FLUX: f64 = 0.2;
    const HANDOVER_TIMEOUT_SEC: f64 = 1.0;
    const KICK_CONFIDENCE_FROM: f64 = 0.70;
    const KICK_CONFIDENCE_SPAN: f64 = 0.25;
    const WARM_EXTRA_FRAMES: i64 = 0;
    const WARM_DETECTOR_FRAMES: usize = 2;
    // Mixlyzer's (its warm-up done within its render calls) and when to take it up (~0.3 s at 10.7 ms hops)
    const MIXLYZER_WARM_EXTRA: i64 = 1;
    const MIXLYZER_WARM_DETECTOR: usize = 8;
    const WARM_ESCALATE_HOPS: i64 = 28;
    /// The events queued at most without a new room: they are restored as the output reaches them, but
    /// none while a stream is prepared or warms up (the frames made, the events queued): seconds of hits two
    /// detector frames apart, the closest the detector finds them.
    const PENDING_ROOM: usize = 256;

    /// The warm-up's frames a render call makes beyond what it reads, and the detector's (DEVICE.md 4: 0 and 2;
    /// Mixlyzer's 1 and 8), unless MIXLYZER_WARM=extra,detector says otherwise (the device's tests).
    fn warm_budget() -> (i64, usize) {
        static B: std::sync::OnceLock<(i64, usize)> = std::sync::OnceLock::new();
        *B.get_or_init(|| {
            std::env::var("MIXLYZER_WARM").ok().and_then(|v| {
                let (a, b) = v.split_once(',')?;
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            }).unwrap_or((Self::WARM_EXTRA_FRAMES, Self::WARM_DETECTOR_FRAMES))
        })
    }

    /// (The device's measurements) the configuration with MIXLYZER_STRETCH_CFG's values over ``cfg``
    /// ("low_window_ms=64,attack_window_ms=10"): the stream's own (its look-ahead, its low band's window), none the
    /// detector's table shares with it (its window, its hop, the oversampling).
    pub(crate) fn config_over(mut cfg: Config) -> Config {
        if let Ok(v) = std::env::var("MIXLYZER_STRETCH_CFG") {
            for kv in v.split(',').filter(|s| !s.is_empty()) {
                let Some((k, val)) = kv.split_once('=') else { continue };
                let Ok(x) = val.trim().parse::<f64>() else { continue };
                match k.trim() {
                    "low_window_ms" => cfg.low_window_ms = x,
                    "mid_window_hops" => cfg.mid_window_hops = x.max(1.0) as usize,
                    "attack_window_ms" => cfg.attack_window_ms = x,
                    "attack_after_ms" => cfg.attack_after_ms = x,
                    "attack_reset" => cfg.attack_reset = x != 0.0,
                    "restore_from" => cfg.restore_from = x,
                    "restore_off" => cfg.restore_off = x,
                    _ => eprintln!("[stretch] MIXLYZER_STRETCH_CFG: {k} not taken"),
                }
            }
        }
        cfg
    }

    /// The stretcher at ``sample_rate``, 44.1 kHz or more (ipc::MIN_RATE: the engine plays at no less).
    pub fn new(channels: usize, sample_rate: u32) -> Stretcher {
        Self::with_config(channels, sample_rate, Self::config_over(Config::default()))
    }

    /// The stretcher at ``sample_rate`` with ``cfg`` (Config::default: Hq's;
    /// Config::of a profile's).
    pub fn with_config(channels: usize, sample_rate: u32, cfg: Config) -> Stretcher {
        // the settings the environment gives read here, once (a first read allocates: never on a
        // real-time path, where a render would read them first)
        frame_stats::on();
        Self::warm_budget();
        #[cfg(any(test, feature = "testing"))]
        cold_trace();
        let rate = sample_rate as f64;
        // the low band decimated to keep the crossover and its transition (and a margin) in its passband
        let mut split = BandSplit::new(channels, sample_rate, cfg.mid_hz + cfg.crossover_width_hz + 50.0)
            .expect("the time stretch at 44.1 kHz or more");
        let d = split.d;
        let (full_window, full_hop, detector_fft) = Self::detector_grid(rate, &cfg);
        let mut planner = RealFftPlanner::<f32>::new();
        let detector = Detector::new(rate, full_window, full_hop, detector_fft, &cfg, &mut planner);
        let event_reach = (full_window as f64 / (2.0 * full_hop as f64)).ceil() as i64;
        let handover_timeout = 1.max((rate * Self::HANDOVER_TIMEOUT_SEC / full_hop as f64).round_ties_even() as i64);
        let ms = |v: f64| 1.max((v * rate / 1000.0).round_ties_even() as i64);
        let envelope_window = 3.max(ms(1.0) as usize);
        // the gate and the attack's crossfade end this far before the attack's onset
        let attack_lead = ms(1.0);
        let (hop_low, hop, wl_low, low_window, upper_window, reach, n_fft, bins) =
            Self::low_frames(rate, &cfg, d, full_hop);
        let zc = Complex32::new(0.0, 0.0);
        let fft = planner.plan_fft_forward(n_fft);
        let ifft = planner.plan_fft_inverse(n_fft);
        let (attack_n, attack_after, attack_ahead) = Self::attack_reach(rate, &cfg, reach);
        let (ola_room, taps, low_room, attack_span) =
            Self::rooms(rate, &cfg, &split, attack_lead, attack_ahead, reach, hop, wl_low, attack_n);
        split.reserve(wl_low);
        let light = Light {
            hop_low, fft_scratch: fft.make_scratch_vec(), ifft_scratch: ifft.make_scratch_vec(), fft_in: vec![0.0; n_fft],
            synth_out: vec![0.0; n_fft], fft, ifft, window: LightWindow::new(wl_low), previous_center: None, rate, split,
            low_gain: crossover_gain(n_fft, rate / d as f64, cfg.mid_hz, cfg.crossover_width_hz, false),
            upper: UpperVocoder::new(channels, upper_window, rate, &cfg, rate / detector_fft as f64, &mut planner),
            attack: AttackSpectra::new(channels, attack_n, rate, &cfg, attack_span, &mut planner),
            ola_low: Vec::with_capacity(low_room * channels), weight_low: Vec::with_capacity(low_room), low_base: 0,
            up_done: 0,
            // a frame's: the hop's low samples and the taps either side
            lows: (0..channels).map(|_| Vec::with_capacity(hop_low as usize + taps + 4)).collect(),
            cross_hz: cfg.mid_hz, cross_default_hz: cfg.mid_hz, cross_width_hz: cfg.crossover_width_hz,
        };
        let mut s = Stretcher {
            ch: channels, cfg, low_window, reach, hop, n_fft, bins, detector, event_reach, handover_timeout,
            envelope_window, attack_after, attack_ahead, attack_lead, source_token: None, factor: None,
            expected_pos: None, next_analysis_center: 0.0, next_synthesis_center: 0,
            previous_analysis_phase: vec![0.0; channels * bins], previous_synthesis_phase: vec![0.0; channels * bins],
            previous_joint: vec![0.0; bins], has_previous: false, output_read: 0, finalized_until: 0, ola_base: 0,
            ola: Vec::with_capacity(ola_room * channels), correction: Vec::with_capacity(ola_room * channels),
            frame_map: VecDeque::with_capacity(512), next_event_frame: 0, light: Some(Box::new(light)),
            pending_events: VecDeque::with_capacity(Self::PENDING_ROOM), streaming: false, stream_gain: 0.0,
            gain_target: 0.0, unity_frames: 0, handover_at: None, anchor_in: 0.0, anchor_out: 0, warming: false,
            content: None, warm_out: 0, warm_carried: false, slow: None, restoring: None, restore_frames: usize::MAX,
            steer: Steer::default(), keep_streaming: false, stems_mixed: false, coeff: vec![zc; channels * bins],
            analysis_phase: vec![0.0; channels * bins], synthesis_phase: vec![0.0; channels * bins],
            magnitude: vec![0.0; channels * bins], joint: vec![0.0; bins], phase_work: PhaseWork::new(channels, bins),
            // (onset: its window two detector hops either side and two envelopes before)
            onset_energy: Vec::with_capacity(4 * full_hop as usize + 2 * envelope_window + 1),
            onset_sums: Vec::with_capacity(4 * full_hop as usize + 2 * envelope_window + 1),
        };
        let to_detector = s.light.as_ref().map(|l| l.upper.noise.to_detector.clone()).unwrap_or_default();
        s.detector.set_band(&to_detector);
        s.reset();
        s
    }

    /// The detector's grid at ``rate``: (the full window, the full hop, the detector's FFT length) (new's).
    fn detector_grid(rate: f64, cfg: &Config) -> (usize, i64, usize) {
        // the detector's grid and the window lengths as the Python stretcher's at this rate
        let requested = 128.max((rate * cfg.window_ms / 1000.0).round_ties_even() as usize);
        let full_window = requested + (requested & 1);
        let full_hop = 1.max((rate * cfg.synthesis_hop_ms / 1000.0).round_ties_even() as i64);
        let detector_fft = detector_length(full_window as f64 * cfg.frequency_oversampling);
        (full_window, full_hop, detector_fft)
    }

    /// The vocoders' frames at ``rate`` (the low band decimated by ``d``, the full hop ``full_hop``): (the low band's
    /// hop, the hop, the low window's length, the low window, the upper's, the reach, the FFT's length, its bins)
    /// (new's).
    #[allow(clippy::type_complexity)]
    fn low_frames(rate: f64, cfg: &Config, d: usize, full_hop: i64)
                  -> (i64, i64, usize, usize, usize, usize, usize, usize) {
        // the vocoders' frames: the low band's rate (1 / d), its hop a whole number of low-rate samples
        let hop_low = 1.max((full_hop as f64 / d as f64).round_ties_even() as i64);
        let hop = d as i64 * hop_low;
        let wl_low = Self::low_length(d, (rate * cfg.low_window_ms / 1000.0).round() as usize);
        let low_window = d * wl_low;
        let upper_window = cfg.mid_window_hops * hop as usize;
        let reach = low_window.max(upper_window);
        let n_fft = fast_even_length((wl_low as f64 * cfg.frequency_oversampling).ceil() as usize);
        let bins = n_fft / 2 + 1;
        (hop_low, hop, wl_low, low_window, upper_window, reach, n_fft, bins)
    }

    /// The attacks' transform's length and reach at ``rate`` (``reach`` the vocoders'): (its length, the frames
    /// looked at after an attack, those looked ahead for one), the look-ahead said with MIXLYZER_STRETCH_CFG (new's).
    fn attack_reach(rate: f64, cfg: &Config, reach: usize) -> (usize, i64, i64) {
        let ms = |v: f64| 1.max((v * rate / 1000.0).round_ties_even() as i64);
        let attack_n = ((rate * cfg.attack_window_ms / 1000.0) as usize).next_power_of_two();
        let attack_half = (attack_n / 2) as i64;
        // (attack_reset: no attack restored, none looked ahead for)
        let attack_before = if cfg.attack_reset { 0 } else { (reach / 2) as i64 + 2 * attack_half };
        let attack_after = if cfg.attack_reset { 0 } else { ms(cfg.attack_after_ms) + attack_half + 1 };
        let attack_ahead = attack_before + attack_after;
        if std::env::var_os("MIXLYZER_STRETCH_CFG").is_some() {
            eprintln!("[stretch] look-ahead {:.1} ms (attacks {:.1}, half the window {:.1})",
                      (attack_ahead + (reach / 2) as i64) as f64 / rate * 1000.0, attack_ahead as f64 / rate * 1000.0,
                      (reach / 2) as f64 / rate * 1000.0);
        }
        (attack_n, attack_after, attack_ahead)
    }

    /// The rooms the stream's buffers are made in (new's): (the output's, the interpolation's taps, the
    /// low band's, an attack's restoration's).
    #[allow(clippy::too_many_arguments)]
    fn rooms(rate: f64, cfg: &Config, split: &BandSplit, attack_lead: i64, attack_ahead: i64, reach: usize, hop: i64,
             wl_low: usize, attack_n: usize) -> (usize, usize, usize, usize) {
        let ms = |v: f64| 1.max((v * rate / 1000.0).round_ties_even() as i64);
        let d = split.d;
        // the rooms the stream's buffers are made in, so no frame grows them. The output's: what is kept
        // read until it is compacted (COMPACT_AFTER, the attacks' lead), and ahead of the reading what a call makes
        // (READ_MAX, the attacks' look-ahead, a frame's reach past what is finished: its window, the finishing's
        // margin) and two hops more. The low band's the same at its rate, its window and its interpolation's taps
        // more; an attack's restoration's its frames' span (restore_attack)
        let margin = split.half as usize + 2 * d;
        let ola_room = Self::COMPACT_AFTER as usize + attack_lead as usize + READ_MAX + attack_ahead as usize + reach
            + margin + 2 * hop as usize;
        let taps = split.taps_per_phase;
        let low_room = ola_room / d + wl_low + taps + 8;
        let attack_span = ms(cfg.attack_after_ms) as usize + (reach / 2).max(ms(1.0) as usize) + 3 * attack_n / 2;
        (ola_room, taps, low_room, attack_span)
    }

    /// A full-rate window length's low-rate one (even).
    fn low_length(d: usize, length: usize) -> usize {
        let wl = 16.max((length as f64 / d as f64).round_ties_even() as usize);
        wl + (wl & 1)
    }

    /// The track's detector table (``DetectorTable``): its streams' events and partials read from it
    /// where it is made (a stream of another source detects its own).
    pub fn set_detector_table(&mut self, table: Option<&Table>) {
        self.detector.table = TableRef::of(table);
    }

    /// Its source a deck's stems' mix off the track's levels, or the track again (``stems_mixed``).
    pub fn set_stems_mixed(&mut self, mixed: bool) {
        self.stems_mixed = mixed;
    }

    pub fn expected_input_position(&self) -> Option<f64> {
        self.expected_pos
    }

    /// (The key shift's) the next output frame read, the output frame the frames at the factor now begin at (those
    /// before it made at the one before: a tempo change's frames made ahead), the input frame heard there, and the
    /// factor.
    pub(crate) fn timing(&self) -> (i64, i64, f64, Option<f64>) {
        (self.output_read, self.anchor_out, self.anchor_in, self.factor)
    }

    /// The input positions the last render's output was heard from: its first frame's and after its
    /// last (None: nothing rendered).
    pub fn last_content(&self) -> Option<(f64, f64)> {
        self.content
    }

    /// The input position output frame ``out`` of the stream was made from: the frame map's centres,
    /// between them in proportion (past its ends at the tempo).
    fn content_at(&self, out: f64) -> Option<f64> {
        let factor = self.factor.unwrap_or(1.0);
        let (first, last) = (self.frame_map.front()?, self.frame_map.back()?);
        if out <= first.1 as f64 {
            return Some(first.0 as f64 - (first.1 as f64 - out) * factor);
        }
        if out >= last.1 as f64 {
            return Some(last.0 as f64 + (out - last.1 as f64) * factor);
        }
        let i = self.frame_map.partition_point(|p| (p.1 as f64) <= out);
        let (a, b) = (self.frame_map[i - 1], self.frame_map[i]);
        let f = (out - a.1 as f64) / (b.1 - a.1).max(1) as f64;
        Some(a.0 as f64 + f * (b.0 - a.0) as f64)
    }

    /// The output frames from the next one read until what is heard reaches input frame ``input``
    /// (``content_at`` inverted: the frame map's centres, past its ends at the tempo); None where the original is
    /// heard (not streaming, warming up, faded under it): there the schedule is what is heard. After a tempo change
    /// the frames made ahead at the old one read the track away from a schedule of the tempos asked (a delay kept
    /// after): a loop's jump taken where the schedule reaches its OUT was heard past it (deck.rs
    /// a_loop_slowed_within_it_turns_at_its_out).
    pub fn output_until(&self, input: f64) -> Option<f64> {
        if !self.streaming || self.warming || self.stream_gain < 0.5 || self.gain_target < 0.5 {
            return None;
        }
        let factor = self.factor.unwrap_or(1.0);
        let (first, last) = (self.frame_map.front()?, self.frame_map.back()?);
        let out = if input <= first.0 as f64 {
            first.1 as f64 - (first.0 as f64 - input) / factor
        } else if input >= last.0 as f64 {
            last.1 as f64 + (input - last.0 as f64) / factor
        } else {
            let i = self.frame_map.partition_point(|p| (p.0 as f64) <= input);
            let (a, b) = (self.frame_map[i - 1], self.frame_map[i]);
            let f = (input - a.0 as f64) / (b.0 - a.0).max(1) as f64;
            a.1 as f64 + f * (b.1 - a.1) as f64
        };
        Some(out - self.output_read as f64)
    }

    /// (The tests) streaming, warming up.
    #[cfg(any(test, feature = "testing"))]
    pub fn stream_state(&self) -> (bool, bool) {
        (self.streaming, self.warming)
    }

    /// Input frames per output frame the next call advances: ``factor``, or 1 while a new stream warms up.
    pub fn input_step(&self, factor: f64) -> f64 {
        // a warm-up the next render begins too (the stream followed from the original, not streaming:
        // follow, MT switched on, a scratch let go, a short loop left, 0 % left): it reads the original at unity. Taken
        // at the factor, a 1/64 beat loop's jump was not due before that render read 10 ms at unity, its OUT left
        // behind by more than a turn, the loop left (MT switched on at x0.156)
        let begins = !self.streaming && self.expected_pos.is_some()
            && ((factor - 1.0).abs() > Self::UNITY_EPS || self.keep_streaming);
        if self.warming || begins { 1.0 } else { factor }
    }

    /// The deck has played the original up to input ``pos``: a stretcher made while it plays goes on as if it had
    /// read it at unity, so its first render off unity warms up and crossfades in (no new stream in one tick).
    pub fn follow<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64) {
        let source: Src = source.into();
        self.source_token = Some(self.token(source));
        self.factor = Some(1.0);
        self.expected_pos = Some(pos);
    }

    pub fn reset(&mut self) {
        self.source_token = None;
        self.factor = None;
        self.expected_pos = None;
        self.has_previous = false;
        self.output_read = 0;
        self.finalized_until = 0;
        self.ola_base = 0;
        self.ola.clear();
        self.correction.clear();
        if let Some(light) = &mut self.light {
            light.restart();
        }
        self.frame_map.clear();
        self.pending_events.clear();
        self.restoring = None;
        self.steer.on = false;
        self.steer.ahead = 0;
        self.streaming = false;
        self.stream_gain = 0.0;
        self.gain_target = 0.0;
        self.unity_frames = 0;
        self.handover_at = None;
        self.warming = false;
        self.content = None;
    }

    /// The track a stream of ``source`` is of: a stream goes on reading any source of its track (a deck's stems' mix
    /// read in its track's place), not started again.
    fn token(&self, source: Src) -> u64 {
        source.id().track
    }

    /// One more frame of the stream's work made ahead of its reading (apply.py work-ahead): false when the stream
    /// is ``ahead`` output frames past what was read already, or not streaming (nothing to make ahead).
    pub fn work_ahead<'s>(&mut self, source: impl Into<Src<'s>>, ahead: i64) -> bool {
        let source: Src = source.into();
        if !self.streaming || self.source_token != Some(self.token(source)) {
            return false;
        }
        // the warm-up carried on between the renders: its small pace kept (render_warming)
        self.warm_carried = true;
        if self.warming {
            // the warm-up's (apply.py warm-ahead): the detector's frames two at a time, then the stream's
            let next_center =
                ((self.next_analysis_center + 0.5).floor() / self.detector.hop as f64).round_ties_even() as i64;
            if !self.detector.prepare(source, self.ch, next_center + self.event_reach + 1, 2) {
                return true;
            }
        }
        // back at unity the stream plays on until its handover to the original (an onset, a timeout): its frames
        // made ahead as well, until it stops (streaming false)
        if self.finalized_until >= self.output_read + ahead + self.steer.ahead {
            return false;
        }
        self.process_frame(source);
        true
    }

    /// Up to ``max_out`` frames from input ``pos`` (the next sequential call reads from
    /// ``expected_input_position``).
    #[cfg(test)] // (the device renders into its own buffers: render_into)
    pub fn render<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64, factor: f64, max_out: usize) -> Vec<f32> {
        let source: Src = source.into();
        let mut out = Vec::new();
        self.render_into(source, pos, factor, max_out, &mut out);
        out
    }

    ///  ``render``'s frames into ``out`` (cleared first): nothing allocated while its room holds them.
    pub fn render_into<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64, factor: f64, max_out: usize, out: &mut Vec<f32>) {
        let source: Src = source.into();
        out.clear();
        self.render_append(source, pos, factor, max_out, out);
    }

    ///  ``render``'s frames after those in ``out`` (the key shift's reading's: into its own buffer).
    pub fn render_append<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64, factor: f64, max_out: usize, out: &mut Vec<f32>) {
        let source: Src = source.into();
        let frames = source.len() / self.ch;
        self.content = None;
        if max_out == 0 || pos >= frames as f64 || !(factor > 0.0) || !pos.is_finite() {
            return;
        }
        let available = (frames as f64 - pos) / factor;
        let snap = 32.0 * f64::EPSILON * 1f64.max(frames as f64).max(available.abs());
        let count = (max_out as f64).min((available - snap).ceil());
        if count <= 0.0 {
            return;
        }
        let count = count as usize;
        let token = self.token(source);
        // kept streaming at unity: as off unity (keep_streaming), a stream begun there warmed up
        let at_one = (factor - 1.0).abs() <= Self::UNITY_EPS;
        let unity = at_one && !self.keep_streaming;
        let sequential = self.continues(token, pos, factor);
        self.source_token = Some(token);
        if !sequential {
            self.streaming = false;
            self.warming = false;
            self.stream_gain = if unity { 0.0 } else { 1.0 };
        }
        if self.warming && unity {
            self.streaming = false;
            self.warming = false;
            self.stream_gain = 0.0;
        }
        if self.begin_stream(source, pos, factor, count, token, (unity, sequential, at_one), out) {
            return;
        }
        if self.render_warm(source, pos, count, out) {
            return;
        }
        let current = self.factor.unwrap_or(factor);
        if (factor - current).abs() > (1e-9f64).max(1e-7 * factor.abs().max(current.abs())) {
            self.retime(factor);
        }
        self.steer_restoration(factor);
        if !unity {
            self.unity_frames = 0;
            self.handover_at = None;
            self.gain_target = 1.0;
        }
        let start = self.output_read;
        self.make_frames(source, start, count);
        if unity && self.handover_at.is_some() {
            self.gain_target = 0.0;
        }
        self.read_stream(source, pos, factor, start, count, out);
    }

    /// (render_append's) a stream begun where none is going (``unity``, ``sequential``, ``at_one``: the call's); true:
    /// read from the original at unity, done.
    #[allow(clippy::too_many_arguments)]
    fn begin_stream(&mut self, source: Src, pos: f64, factor: f64, count: usize, token: u64,
                    (unity, sequential, at_one): (bool, bool, bool), out: &mut Vec<f32>) -> bool {
        if !self.streaming {
            if unity {
                self.read_direct(source, pos, count, out);
                self.factor = Some(factor);
                self.expected_pos = Some(pos + factor * count as f64);
                self.content = Some((pos, pos + count as f64));
                return true;
            }
            self.streaming = true;
            if !sequential && !at_one {
                #[cfg(any(test, feature = "testing"))]
                COLD_STARTS.with(|c| c.set(c.get() + 1));
                #[cfg(any(test, feature = "testing"))]
                if cold_trace() {
                    eprintln!("cold start at {pos} x{factor}:
{}", std::backtrace::Backtrace::force_capture());
                }
                let t = std::time::Instant::now();
                self.start_stream(token, source.len() / self.ch, pos, factor);
                if t.elapsed().as_secs_f64() >= 0.003 {
                    self.slow = Some("SLOW stream started whole");
                }
            } else {
                #[cfg(any(test, feature = "testing"))]
                WARM_BEGINS.with(|c| c.set(c.get() + 1));
                let t = std::time::Instant::now();
                self.start_stream(token, source.len() / self.ch, pos, 1.0);
                if t.elapsed().as_secs_f64() >= 0.003 {
                    self.slow = Some("SLOW stream begun (warm-up)");
                }
                self.warming = true;
                self.warm_out = 0;
                self.warm_carried = false;
                self.stream_gain = 0.0;
                self.gain_target = 0.0;
            }
        }
        false
    }

    /// (render_append's) a stream warming up rendered; true: read from the original, done.
    fn render_warm(&mut self, source: Src, pos: f64, count: usize, out: &mut Vec<f32>) -> bool {
        if self.warming {
            let t = std::time::Instant::now();
            let read = self.render_warming(source, pos, count, out);
            if t.elapsed().as_secs_f64() >= 0.003 {
                self.slow = Some("SLOW warm-up render");
            }
            if read {
                return true;
            }
        }
        false
    }

    /// (render_append's) the stream's frames made up to the ``count`` frames from ``start`` and its look-ahead, the
    /// events due applied.
    fn make_frames(&mut self, source: Src, start: i64, count: usize) {
        let t = std::time::Instant::now();
        while self.finalized_until < start + count as i64 + self.steer.ahead {
            self.process_frame(source);
        }
        if t.elapsed().as_secs_f64() >= 0.003 {
            self.slow = Some("SLOW stream frames");
        }
        let t = std::time::Instant::now();
        self.apply_due_events(source, start + count as i64);
        if t.elapsed().as_secs_f64() >= 0.003 {
            self.slow = Some("SLOW due events");
        }
    }

    /// (render_append's) the stream's ``count`` frames from ``start`` read into ``out`` (the original's mixed in under
    /// it at ``pos``), where they came from.
    fn read_stream(&mut self, source: Src, pos: f64, factor: f64, start: i64, count: usize, out: &mut Vec<f32>) {
        // where the stream's frames came from (read before compact_output drops the map's past)
        let stream_content = self.content_at(start as f64).zip(self.content_at((start + count as i64) as f64));
        let first = out.len();
        self.read_output(count, out);
        self.compact_output();
        let mut direct = false;
        if self.stream_gain < 1.0 || self.gain_target < 1.0 {
            self.mix_direct(source, pos, start, &mut out[first..]);
            // the original mostly heard (the stream faded in or out under it): its frames' positions
            direct = self.stream_gain < 0.5;
            if self.stream_gain <= 0.0 && self.gain_target <= 0.0 {
                self.streaming = false;
            }
        }
        self.content = if direct { Some((pos, pos + count as f64)) } else { stream_content };
        // the next call where these frames' music ends (after a tempo change the frames made ahead at the old one are
        // heard: the deck's place is the sound's, not the schedule's)
        self.expected_pos = match stream_content {
            Some((_, end)) if !direct && end.is_finite() => Some(end),
            _ => Some(pos + factor * count as f64),
        };
    }

    /// Starts a stream at input ``pos`` to be read later: ``prepare_step`` does its work a little at a time.
    pub fn prepare<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64, factor: f64) {
        let source: Src = source.into();
        self.warming = false;
        self.streaming = true;
        let token = self.token(source);
        self.start_stream(token, source.len() / self.ch, pos, factor);
        self.stream_gain = 1.0;
        self.gain_target = 1.0;
    }

    /// Some of a prepared stream's work; true once its first ``count`` output frames can be read without more.
    pub fn prepare_step<'s>(&mut self, source: impl Into<Src<'s>>, count: usize) -> bool {
        let source: Src = source.into();
        let need = self.output_read + count as i64 + self.steer.ahead;
        if self.finalized_until >= need {
            return true;
        }
        let next_center = ((self.next_analysis_center + 0.5).floor() / self.detector.hop as f64).round_ties_even() as i64;
        if self.detector.prepare(source, self.ch, next_center + self.event_reach + 1, Self::warm_budget().1) {
            self.process_frame(source);
        }
        self.unity_frames = 0;
        self.handover_at = None;
        self.finalized_until >= need
    }

    /// The warm-up's work for a render; true where the render is the original's (read into ``out``: not warm yet).
    fn render_warming(&mut self, source: Src, pos: f64, count: usize, out: &mut Vec<f32>) -> bool {
        let need = self.output_read + count as i64 + self.steer.ahead;
        // the warm-up in small steps while the engine's work-ahead carries it on between the renders
        // (never a burst: the device's test of two decks' tempos toggled went silent when it took Mixlyzer's pace
        // late); where nothing carries it (an offline render, the tests) and it is not done after
        // WARM_ESCALATE_HOPS of its output, the rest at Mixlyzer's pace, so it ends and the key shift's beat is
        // taken back as Mixlyzer's
        let (extra, detector) = if !self.warm_carried && self.warm_out > Self::WARM_ESCALATE_HOPS * self.hop {
            #[cfg(any(test, feature = "testing"))]
            WARM_BURSTS.with(|c| c.set(c.get() + 1));
            (Self::MIXLYZER_WARM_EXTRA, Self::MIXLYZER_WARM_DETECTOR)
        } else {
            Self::warm_budget()
        };
        let mut budget = (count as f64 / self.hop as f64).ceil() as i64 + extra;
        let next_center = ((self.next_analysis_center + 0.5).floor() / self.detector.hop as f64).round_ties_even() as i64;
        if !self.detector.prepare(source, self.ch, next_center + self.event_reach + 1, detector) {
            budget = 0;
        }
        while self.finalized_until < need && budget > 0 {
            self.process_frame(source);
            budget -= 1;
        }
        self.unity_frames = 0;
        self.handover_at = None;
        if self.finalized_until < need {
            self.read_direct(source, pos, count, out);
            self.output_read += count as i64;
            self.expected_pos = Some(pos + count as f64);
            self.content = Some((pos, pos + count as f64));
            self.warm_out += count as i64;
            return true;
        }
        self.warming = false;
        self.warm_out = 0;
        self.gain_target = 1.0;
        false
    }

    fn continues(&self, token: u64, pos: f64, factor: f64) -> bool {
        match (self.source_token, self.expected_pos) {
            (Some(t), Some(e)) if t == token => {
                (pos - e).abs() <= Self::POSITION_EPS.max(factor * Self::POSITION_EPS)
            }
            _ => false,
        }
    }

    /// Another tempo from the next frame on: the time map goes on from where the stream is (its next frame's
    /// centres), so the frames made ahead at the old tempo are a delay, never taken back by a tempo off.
    fn retime(&mut self, factor: f64) {
        self.factor = Some(factor);
        self.anchor_in = self.next_analysis_center;
        self.anchor_out = self.next_synthesis_center;
    }

    /// The stream's frames (``stream``) mixed with the original's from ``pos`` (read_direct's: silence past the
    /// source's end), in place: crossfaded towards the gain's target from output frame ``start``.
    fn mix_direct(&mut self, source: Src, pos: f64, start: i64, stream: &mut [f32]) {
        let ch = self.ch;
        let count = stream.len() / ch;
        let step = 1.0 / Self::XFADE_FRAMES;
        let direction = if self.gain_target > self.stream_gain { 1.0 } else { -1.0 };
        let mut first = start;
        if direction < 0.0 {
            if let Some(h) = self.handover_at {
                first = start.max(h);
            }
        }
        let from = self.stream_gain;
        let gain_at = |k: usize| {
            let moved = (start + k as i64 - first + 1).max(0) as f64;
            (from + direction * step * moved).clamp(0.0, 1.0)
        };
        // the original read where it is (a copy of it was made each call), its silence after its end
        let frames = source.len() / ch;
        let at = (pos + 0.5).floor() as usize;
        let within = if at < frames { count.min(frames - at) } else { 0 };
        let (heard, after) = stream.split_at_mut(within * ch);
        // (a stems' mix read in pieces: stems.rs SPAN_MAX)
        for (p, part) in heard.chunks_mut(SPAN_MAX * ch).enumerate() {
            let k0 = p * SPAN_MAX;
            let direct = source.read((at + k0) * ch, (at + k0) * ch + part.len());
            for (k, (o, d)) in part.chunks_exact_mut(ch).zip(direct.chunks_exact(ch)).enumerate() {
                let g = gain_at(k0 + k) as f32;
                for (v, &d) in o.iter_mut().zip(d) {
                    *v = d + g * (*v - d);
                }
            }
        }
        for (k, o) in after.chunks_exact_mut(ch).enumerate() {
            let g = gain_at(within + k) as f32;
            let d = 0f32;
            for v in o.iter_mut() {
                *v = d + g * (*v - d);
            }
        }
        if count > 0 {
            self.stream_gain = gain_at(count - 1);
        }
    }

    fn start_stream(&mut self, token: u64, frames: usize, pos: f64, factor: f64) {
        self.source_token = Some(token);
        self.factor = Some(factor);
        self.expected_pos = Some(pos);
        self.has_previous = false;
        self.unity_frames = 0;
        self.handover_at = None;
        self.gain_target = 1.0;
        let pre_roll = ((self.reach / 2) as f64 / self.hop as f64).ceil() as i64;
        self.next_synthesis_center = -pre_roll * self.hop;
        self.next_analysis_center = pos + factor * self.next_synthesis_center as f64;
        self.anchor_in = pos;
        self.anchor_out = 0;
        let first_center = self.next_analysis_center;
        let dh = self.detector.hop as f64;
        let first = (first_center / dh).floor() as i64 - self.event_reach - self.detector.prominence_frames - 2;
        self.detector.start(first, Some((token, frames, self.ch)));
        self.next_event_frame = (first_center / dh).floor() as i64;
        self.frame_map.clear();
        self.pending_events.clear();
        self.restoring = None;
        self.steer.on = !self.stems_mixed && (factor - 1.0).abs() >= self.cfg.restore_from;
        self.steer.ahead = if self.steer.on { self.attack_ahead } else { 0 };
        self.output_read = 0;
        self.finalized_until = 0;
        self.ola_base = 0;
        let initial = self.reach + 2 * self.hop as usize + self.steer.ahead as usize;
        // in their rooms (made anew before)
        self.ola.clear();
        self.ola.resize(initial * self.ch, 0.0);
        self.correction.clear();
        self.correction.resize(initial * self.ch, 0.0);
        if let Some(light) = &mut self.light {
            light.restart();
        }
    }

    fn process_frame(&mut self, source: Src) {
        let timed = frame_stats::start();
        let mut lap = timed;
        self.make_room();
        let factor = self.factor.unwrap_or(1.0);
        let input_center = (self.next_analysis_center + 0.5).floor() as i64;
        let output_center = self.next_synthesis_center;
        self.ensure_events(source, input_center);
        frame_stats::stage(0, &mut lap);
        let (window_length, lock_strength) = (self.low_window, self.cfg.phase_lock_strength);
        let mut light = self.light.take().expect("the stretcher's bands");
        // the vocoder's frame at the low band's rate
        let d = light.split.d as i64;
        let center = (input_center as f64 / d as f64).round_ties_even() as i64;
        let analysis_hop = match light.previous_center {
            Some(p) => 1.max(center - p),
            None => 1.max((factor * light.hop_low as f64).round_ties_even() as i64),
        };
        let synthesis_hop = light.hop_low;
        let window_length = Self::low_length(light.split.d, window_length);
        self.analyze_light(&mut light, source, center, window_length);
        light.previous_center = Some(center);
        frame_stats::stage(1, &mut lap);
        // polar: phases (VOLK's atan2), magnitudes, the joint magnitude over the channels
        let (ch, bins) = (self.ch, self.bins);
        self.polar_joint(ch, bins);
        frame_stats::stage(2, &mut lap);
        // the synthesis spectrum, into coeff. (attack_reset, and wherever the attacks are not restored: near unity, its
        // look-ahead growing back) at an attack the analysis phases themselves: the frame the source's (its attack
        // whole where the source has it; no restoration looked ahead for)
        let reset = (self.cfg.attack_reset || !self.restoring_attacks()) && self.attack_at(input_center, factor);
        self.synthesis_spectrum(reset, analysis_hop, synthesis_hop, lock_strength, ch, bins, &mut lap);
        frame_stats::stage(4, &mut lap);
        self.unity_handover(factor, output_center, bins);
        self.light_crossover(&mut light, d);
        frame_stats::stage(5, &mut lap);
        self.overlap_add_light(&mut light, output_center, window_length);
        frame_stats::stage(6, &mut lap);
        // the upper band's noise turned by up to a turn per octave slowed (a whole one from half speed down);
        // (attack_reset) its phases reset at an attack too
        let jitter = (1.0 / factor).log2().clamp(0.0, 1.0);
        light.upper.reset_next = reset;
        self.vocode_upper(&mut light.upper, source, input_center, output_center, lock_strength, jitter);
        frame_stats::stage(7, &mut lap);
        self.map_frame(source, input_center, output_center);
        self.next_frame(factor, &light);
        frame_stats::stage(8, &mut lap);
        self.upsample_low(&mut light, self.finalized_until);
        frame_stats::stage(9, &mut lap);
        self.light = Some(light);
        if let Some(t) = timed {
            frame_stats::record(t.elapsed().as_micros() as u64);
        }
    }

    /// (process_frame's) room made for the frame's output.
    fn make_room(&mut self) {
        // the frame's output within the room made for it: where it would reach past it (a warm-up
        // behind its reading, which reads the original: compact_output after a read not reached), what is read and
        // finished let go first (the same values: none of it is read or made again)
        let room = self.ola.capacity().min(self.correction.capacity()) / self.ch;
        if self.next_synthesis_center + self.reach as i64 - self.ola_base > room as i64 {
            self.compact_to((self.output_read - self.attack_lead).min(self.finalized_until));
        }
    }

    /// (process_frame's) the events confirmed ahead of the frame at ``input_center``.
    fn ensure_events(&mut self, source: Src, input_center: i64) {
        // the events confirmed ahead of the frame (``queue_events``, the attacks); both vocoders' windows fixed: a
        // window shortened about each event (the Python stretcher's SELEBI) moved held notes by 1 - 2 dB at every hit
        let dh = self.detector.hop;
        let center_frame = (input_center as f64 / dh as f64).round_ties_even() as i64;
        self.detector.ensure(source, self.ch, center_frame + self.event_reach + 1);
    }

    /// (process_frame's) the frame's magnitudes, phases and joint magnitude.
    fn polar_joint(&mut self, ch: usize, bins: usize) {
        for c in 0..ch {
            let spec = &self.coeff[c * bins..(c + 1) * bins];
            vk::magnitude(&mut self.magnitude[c * bins..(c + 1) * bins], spec);
            vk::phase(&mut self.analysis_phase[c * bins..(c + 1) * bins], spec);
        }
        for m in 0..bins {
            let mut p = 0f64;
            for c in 0..ch {
                let v = self.magnitude[c * bins + m] as f64;
                p += v * v;
            }
            self.joint[m] = p.sqrt() as f32;
        }
    }

    /// (process_frame's) the frame's synthesis spectrum, into coeff (``reset``: its analysis phases).
    #[allow(clippy::too_many_arguments)]
    fn synthesis_spectrum(&mut self, reset: bool, analysis_hop: i64, synthesis_hop: i64, lock_strength: f64, ch: usize,
                          bins: usize, lap: &mut Option<std::time::Instant>) {
        if self.has_previous && !reset {
            rtpghi_frame(
                &mut self.synthesis_phase,
                &self.analysis_phase,
                &self.joint,
                &self.previous_analysis_phase,
                &self.previous_synthesis_phase,
                &self.previous_joint,
                ch,
                bins,
                analysis_hop,
                synthesis_hop,
                self.n_fft,
                self.cfg.rtpghi_tolerance,
                lock_strength,
                None,
                &mut self.phase_work,
            );
            frame_stats::stage(3, lap);
            if self.cfg.stereo_coherence && ch > 1 {
                coherent_synthesis(
                    &mut self.synthesis_phase,
                    &self.analysis_phase,
                    &self.magnitude,
                    &mut self.coeff,
                    ch,
                    bins,
                );
            } else {
                for i in 0..ch * bins {
                    let (s, c) = self.synthesis_phase[i].sin_cos();
                    let mag = self.magnitude[i];
                    self.coeff[i] = Complex32::new(mag * c, mag * s);
                }
            }
        } else {
            // the first frame keeps its analysis phases: the coefficients as they are
            self.synthesis_phase.copy_from_slice(&self.analysis_phase);
        }
    }

    /// (process_frame's) at unity, the hand-over to the original: at an onset or after a while.
    fn unity_handover(&mut self, factor: f64, output_center: i64, bins: usize) {
        if (factor - 1.0).abs() <= Self::UNITY_EPS && self.handover_at.is_none() {
            self.unity_frames += 1;
            let mut flux = 0.0;
            if self.has_previous {
                let (mut up, mut total) = (0f64, 0f64);
                for m in 0..bins {
                    up += (self.joint[m] - self.previous_joint[m]).max(0.0) as f64;
                    total += self.joint[m] as f64;
                }
                flux = up / (total + EPS);
            }
            if flux > Self::ONSET_FLUX || self.unity_frames >= self.handover_timeout {
                self.handover_at = Some(output_center.max(self.output_read));
            }
        }
    }

    /// (process_frame's) the crossover of ``light`` (its rate decimated by ``d``) set again.
    fn light_crossover(&self, light: &mut Light, d: i64) {
        // the crossover at the valley nearest it, both bands' gains with it
        let low_bin_hz = light.rate / d as f64 / self.n_fft as f64;
        let cfg = &self.cfg;
        let cross = valley(&self.joint, low_bin_hz, light.cross_hz, cfg.mid_hz, cfg.crossover_range_hz,
                           cfg.crossover_slew_hz);
        light.set_crossover(cross, low_bin_hz);
    }

    /// (process_frame's) the frame's centres kept, the events of its input queued.
    fn map_frame(&mut self, source: Src, input_center: i64, output_center: i64) {
        if self.frame_map.len() == 512 {
            self.frame_map.pop_front();
        }
        self.frame_map.push_back((input_center, output_center));
        // (attack_reset: no restoration)
        if !self.cfg.attack_reset {
            self.queue_events(source, input_center);
        }
    }

    /// (process_frame's) on to the next frame: its centres, what is finished (``light``'s interpolation's reach).
    fn next_frame(&mut self, factor: f64, light: &Light) {
        std::mem::swap(&mut self.previous_analysis_phase, &mut self.analysis_phase);
        std::mem::swap(&mut self.previous_synthesis_phase, &mut self.synthesis_phase);
        self.previous_joint.copy_from_slice(&self.joint);
        self.has_previous = true;
        self.next_synthesis_center += self.hop;
        let nominal = self.next_analysis_center + factor * self.hop as f64;
        let mapped = self.anchor_in + factor * (self.next_synthesis_center - self.anchor_out) as f64;
        let limit = Self::CATCHUP_RATIO * factor * self.hop as f64;
        self.next_analysis_center = nominal + (mapped - nominal).clamp(-limit, limit);
        // finished where no later frame reaches, nor the low band's interpolation from a sample still to be finished
        let margin = light.split.half + 2 * light.split.d as i64;
        self.finalized_until = self.finalized_until.max(self.next_synthesis_center - (self.reach / 2) as i64 - margin);
    }

    /// The low band's windowed frame (``wl`` low-rate samples about ``center``) per channel, centre-referenced
    /// (``put_centred``), into coeff ([ch, bins]).
    fn analyze_light(&mut self, light: &mut Light, source: Src, center: i64, wl: usize) {
        assert_eq!(wl, light.window.analysis.len(), "the low band's window is its stretcher's");
        let left = center - (wl / 2) as i64;
        light.split.ensure_low(source, left, left + wl as i64);
        let bins = self.bins;
        for c in 0..self.ch {
            let (low, wd) = (light.split.low(c, left, left + wl as i64), &light.window);
            put_centred(&mut light.fft_in, wl, 0, wl, |k| low[k] * wd.analysis[k]);
            light.fft.process_with_scratch(&mut light.fft_in, &mut self.coeff[c * bins..(c + 1) * bins],
                                           &mut light.fft_scratch).ok();
        }
    }

    /// The low band's synthesis frame (``center`` at the full rate; coeff consumed: the inverse in place on it) at
    /// the low rate, overlap-added into the low band's buffer; ``upsample_low`` brings what is finished to the full
    /// rate.
    fn overlap_add_light(&mut self, light: &mut Light, center: i64, wl: usize) {
        let ch = self.ch;
        let center = center.div_euclid(light.split.d as i64);
        let mut left = center - (wl / 2) as i64;
        let right = left + wl as i64;
        let mut src_start = 0usize;
        if left < light.low_base {
            src_start = (light.low_base - left) as usize;
            left = light.low_base;
        }
        if right <= left || src_start >= wl {
            return;
        }
        let need = (right - light.low_base) as usize;
        if light.weight_low.len() < need {
            // within the room made for it where it holds what is needed (past the buffer's end: 0)
            let room = light.weight_low.capacity().min(light.ola_low.capacity() / ch);
            let len = if need <= room { (need + 1024).min(room) } else { need + 1024 };
            light.weight_low.resize(len, 0.0);
            light.ola_low.resize(len * ch, 0.0);
        }
        let start = (left - light.low_base) as usize;
        let span = (right - left) as usize;
        let scale = 1.0 / self.n_fft as f32;
        let bins = self.bins;
        let wd = &light.window;
        for c in 0..ch {
            let spec = &mut self.coeff[c * bins..(c + 1) * bins];
            // the bins above the crossover are the upper band's
            for (v, g) in spec.iter_mut().zip(light.low_gain.iter()) {
                *v *= *g;
            }
            spec[0].im = 0.0;
            spec[bins - 1] = Complex32::new(0.0, 0.0); // the low rate's Nyquist bin: the band stops below it
            light.ifft.process_with_scratch(spec, &mut light.synth_out, &mut light.ifft_scratch).ok();
            for k in 0..span {
                let j = src_start + k;
                light.ola_low[(start + k) * ch + c] += centred(&light.synth_out, wl, j) * wd.synthesis[j] * scale;
            }
        }
        vk::add_in(&mut light.weight_low[start..start + span], &wd.synthesis_sq[src_start..src_start + span]);
    }

    /// The low band's finished part, ``[light.up_done, until)``, interpolated to the full rate and added into
    /// ``ola`` (the upper band's frames all there: the finished part is past their reach): the split's lowpass,
    /// polyphase, over the low band normalised by its overlap.
    fn upsample_low(&mut self, light: &mut Light, until: i64) {
        if until <= light.up_done {
            return;
        }
        let ch = self.ch;
        self.ensure_capacity(until);
        let from = light.up_done.max(self.ola_base);
        let d = light.split.d as i64;
        // the low samples the range reads
        let k0 = (from + light.split.half).div_euclid(d) - light.split.taps_per_phase as i64 + 1;
        let k1 = (until - 1 + light.split.half).div_euclid(d) + 1;
        let lows = &mut light.lows;
        for l in lows.iter_mut() {
            l.clear();
        }
        for k in k0..k1 {
            let i = k - light.low_base;
            let w = if i >= 0 && (i as usize) < light.weight_low.len() { light.weight_low[i as usize] } else { 0.0 };
            for (c, l) in lows.iter_mut().enumerate() {
                l.push(if w > 1e-10 { light.ola_low[i as usize * ch + c] / w } else { 0.0 });
            }
        }
        let (a, b) = ((from - self.ola_base) as usize, (until - self.ola_base) as usize);
        light.split.upsample_add(lows, k0, from, until, &mut self.ola[a * ch..b * ch]);
        light.up_done = until;
    }

    /// The upper band's frame about this frame's centres, overlap-added at its output centre.
    #[allow(clippy::too_many_arguments)]
    fn vocode_upper(&mut self, v: &mut UpperVocoder, source: Src, input_center: i64, output_center: i64, lock: f64,
                    jitter: f64) {
        let ch = self.ch;
        let synthesis_hop = self.hop;
        let wl = v.window.len() as i64;
        let cfg = &self.cfg;
        // the event detector's partials at the frame's centre (read only where the noise is turned)
        let j = (input_center as f64 / self.detector.hop as f64).round() as i64;
        let detected = jitter > 0.0 && self.detector.band_partials(j, &mut v.detected);
        v.frame(source, ch, input_center, synthesis_hop, cfg.rtpghi_tolerance, lock, cfg.stereo_coherence, jitter,
                detected);
        let mut left = output_center - wl / 2;
        let right = left + wl;
        let mut offset = 0i64;
        if left < self.ola_base {
            offset = self.ola_base - left;
            left = self.ola_base;
        }
        if right <= left {
            return;
        }
        self.ensure_capacity(right);
        let base = (left - self.ola_base) as usize;
        let n = (right - left) as usize;
        v.overlap_add(&mut self.ola, ch, synthesis_hop, offset as usize, base, n);
    }

    fn ensure_capacity(&mut self, absolute_stop: i64) {
        let required = (absolute_stop - self.ola_base) as usize;
        let have = self.correction.len() / self.ch;
        if required <= have {
            return;
        }
        // within the room made for it where it holds what is asked (past the buffers' ends: 0)
        let room = self.ola.capacity().min(self.correction.capacity()) / self.ch;
        let mut len = have + (required - have).max(self.reach).max(4096);
        if required <= room {
            len = len.min(room);
        }
        self.ola.resize(len * self.ch, 0.0);
        self.correction.resize(len * self.ch, 0.0);
    }

    /// The next ``count`` output frames (the stream's and its attacks' correction), after those in ``out``.
    fn read_output(&mut self, count: usize, out: &mut Vec<f32>) {
        let ch = self.ch;
        let start = (self.output_read - self.ola_base) as usize;
        let first = out.len();
        out.resize(first + count * ch, 0.0);
        let (sum, correction) = (&self.ola[start * ch..], &self.correction[start * ch..]);
        for ((v, &a), &b) in out[first..].iter_mut().zip(sum).zip(correction) {
            *v = a + b;
        }
        self.output_read += count as i64;
    }

    /// (attack_reset) an attack the detector found about ``input_center`` (within half the frame's input hop either
    /// side): the low band's phases reset there.
    fn attack_at(&self, input_center: i64, factor: f64) -> bool {
        let dh = self.detector.hop as f64;
        let half = 0.5 * factor.max(1e-3) * self.hop as f64;
        let a = ((input_center as f64 - half) / dh).ceil() as i64;
        let b = ((input_center as f64 + half) / dh).floor() as i64;
        let cfg = &self.cfg;
        let span = cfg.dry_transient_full_strength - cfg.dry_transient_threshold;
        (a..=b).any(|f| self.detector.event_at(f).is_some_and(|e| {
            let dry = ((e.strength - cfg.dry_transient_threshold) / span).clamp(0.0, 1.0);
            let kick = ((e.kick - Self::KICK_CONFIDENCE_FROM) / Self::KICK_CONFIDENCE_SPAN).clamp(0.0, 1.0);
            dry.max(kick) >= 0.25
        }))
    }

    fn compact_output(&mut self) {
        // the attacks' frames read the output from the frame being read on (``restore_attack``)
        let keep = self.attack_lead;
        let consumed = self.output_read - keep - self.ola_base;
        if consumed < Self::COMPACT_AFTER {
            return;
        }
        self.compact_to(self.output_read - keep);
    }

    /// The output before ``until`` let go (read, and finished: up to the reading's lead at most, and to the low
    /// band's interpolation's), and the low band's no longer read by it.
    fn compact_to(&mut self, until: i64) {
        let consumed = until - self.ola_base;
        if consumed <= 0 {
            return;
        }
        let c = consumed as usize;
        self.ola.drain(..c * self.ch);
        self.correction.drain(..c * self.ch);
        self.ola_base += consumed;
        // the low band's, up to what the interpolation still reads
        if let Some(light) = &mut self.light {
            let d = light.split.d as i64;
            let keep_from = (light.up_done + light.split.half).div_euclid(d) - light.split.taps_per_phase as i64 - 2;
            let drop = (keep_from - light.low_base).clamp(0, light.weight_low.len() as i64) as usize;
            if drop > 0 {
                light.weight_low.drain(..drop);
                light.ola_low.drain(..drop * self.ch);
                light.low_base += drop as i64;
            }
        }
    }

    /// ``count`` frames of the original from the frame nearest ``pos`` (silence past its end), after those in ``out``.
    fn read_direct(&self, source: Src, pos: f64, count: usize, out: &mut Vec<f32>) {
        let ch = self.ch;
        let frames = source.len() / ch;
        let start = (pos + 0.5).floor() as usize;
        let n = if start < frames { count.min(frames - start) } else { 0 };
        // (a stems' mix read in pieces: stems.rs SPAN_MAX)
        let (mut a, b) = (start.min(frames), start.min(frames) + n);
        while a < b {
            let e = (a + SPAN_MAX).min(b);
            out.extend_from_slice(&source.read(a * ch, e * ch));
            a = e;
        }
        out.resize(out.len() + (count - n) * ch, 0.0);
    }

    // Attack preservation
    /// Queues the events the time map reaches, each with its destination: its onset (``onset``) aligned, so every
    /// band's attack lands where the map puts it.
    fn queue_events(&mut self, source: Src, input_center: i64) {
        let dh = self.detector.hop;
        // two and a half frames on: an onset lies up to 2 frames after its frame's centre (``onset``)
        let last = ((input_center + 5 * dh / 2) as f64 / dh as f64).floor() as i64;
        if last < self.next_event_frame {
            return;
        }
        if !self.steer.on {
            // (none restored now: their onsets not looked for)
            self.next_event_frame = last + 1;
            return;
        }
        for frame in self.next_event_frame..=last {
            if let Some(event) = self.detector.event_at(frame) {
                let at = self.onset(source, frame * dh);
                if at > input_center {
                    // the map does not reach it yet
                    self.next_event_frame = frame;
                    return;
                }
                // the map's points in one run, in place (a ring's two: no copy)
                let destination = interp(at as f64, self.frame_map.make_contiguous()).round_ties_even() as i64;
                self.pending_events.push_back((destination, at, event));
            }
            self.next_event_frame = frame + 1;
        }
    }

    /// An event's onset in the source: the steepest rise of the 1 ms energy of the mono signal's first
    /// difference (its highs) within 2 detector frames of the frame's centre (1.5 before: the
    /// detector's events, its frames computed every second one, fall a frame off its peak at times).
    fn onset(&mut self, source: Src, center: i64) -> i64 {
        let ch = self.ch;
        let frames = (source.len() / ch) as i64;
        let dh = self.detector.hop;
        let w = self.envelope_window as i64;
        let (a, b) = (center - 2 * dh, center + 2 * dh);
        let first = a - 2 * w - 1;
        // the span's samples read once (a stems' mix made there first: stems.rs Src)
        let (lo, hi) = ((first - 1).clamp(0, frames), b.clamp(0, frames));
        let seg = source.read(lo as usize * ch, hi.max(lo) as usize * ch);
        let mono = |i: i64| -> f32 {
            if i < lo || i >= hi {
                return 0.0;
            }
            seg[(i - lo) as usize * ch..(i - lo + 1) as usize * ch].iter().sum::<f32>()
        };
        // in the stretcher's buffers (two made each call)
        let energy = &mut self.onset_energy;
        energy.clear();
        energy.extend((first..b).map(|i| ((mono(i) - mono(i - 1)) as f64).powi(2)));
        // running 1 ms sums: sum[k] over energy[k - w + 1 ..= k]
        let sum = &mut self.onset_sums;
        sum.clear();
        sum.resize(energy.len(), 0.0);
        let mut acc = 0.0;
        for k in 0..energy.len() {
            acc += energy[k];
            if k as i64 >= w {
                acc -= energy[k - w as usize];
            }
            sum[k] = acc;
        }
        let (mut best, mut at) = (f64::MIN, center);
        for n in a..b {
            let k = (n - first) as usize;
            let rise = sum[k] - sum[k - w as usize];
            if rise > best {
                best = rise;
                at = n - w / 2;
            }
        }
        at
    }

    /// The attack, by the spectrum: STFT frames (``AttackSpectra``) of the output about the attack's destination,
    /// beside the source's.
    /// - From the attack (the frames over its onset) on, the source's energy the output lacks, bin by bin, is added:
    ///   the source's frame about its attack (at its own speed, its onset at the destination) times
    ///   sqrt(1 - |Y|^2 / |X|^2) (none where the output is as loud). A held note's bins are as loud in both: they
    ///   keep their stretched phase (a crossfade to the source's waveform, unrelated, cancelled them at every hit:
    ///   the held notes trembled at the beat's rate); the hit's own energy is the source's, sharp, on the time map.
    /// - Before it, over the vocoders' smear (half the longer window), each bin louder than the source's there is
    ///   brought down to it: the source's frame where that music is (the time map), at its own speed, both frames
    ///   cut 1 ms before the attack (a frame over the attack still gates what precedes it, to the millisecond), the
    ///   cut kept before it in time too (a bin's gain spreads over its frame). A gate over the whole band ducked the
    ///   held notes with the smear.
    /// - The bins' powers compared averaged over ``Config::attack_smoothing_hz``: a noise's single bins are as
    ///   random as its phase, and compared one by one, half a room's or a reverb's bins were cut before each hit.
    /// - Below the bass cutoff nothing (the bass keeps its phase); below ``Config::attack_whole_hz`` the added attack by
    ///   ``amount_low`` (how sure the event is a dry or a kick attack: a sung syllable keeps its stretched voice),
    ///   above it whole. The gains of all the frames are taken before any is added.
    /// Resumable: ``begin`` takes the output as it is and makes the frames the render reads (their left
    /// edge before ``until``) and ``extra`` more; called again it goes on from there. True: all made. The frames in
    /// their order, each added to the sum once, the sum put into the correction up to the next frame's left edge
    /// (whole there: no later frame reaches it), so what is read is as when all were made at once, bit for bit. All
    /// of an attack's frames in the render it fell due was 8 - 21 ms of the device's work (measured: 102 of them,
    /// 17 over 15 ms), in the render's own time: with the 20 ms buffer a period of silence now and then.
    fn restore_attack(&mut self, light: &mut Light, source: Src, r: &mut Restoring, begin: bool, until: i64,
                      extra: usize) -> bool {
        let (at, destination, amount_low) = (r.at, r.destination, r.amount_low);
        let ch = self.ch;
        let rate = light.rate;
        let factor = if begin { self.factor.unwrap_or(1.0) } else { r.factor };
        let cfg = self.cfg;
        let sr = &mut light.attack;
        let (n, hop) = (sr.n, sr.hop);
        let bins = n / 2 + 1;
        let half = (n / 2) as i64;
        let ms = |v: f64| 1.max((v * rate / 1000.0).round_ties_even() as i64);
        Self::attack_band(sr, &cfg, rate, n, amount_low);
        let spread = (cfg.attack_smoothing_hz / (rate / n as f64)).round() as usize;
        let fade = ms(2.0);
        let boundary = destination - self.attack_lead;
        let src_boundary = at - self.attack_lead;
        let add_from = destination - half - ms(1.0);
        let lo = if begin { self.output_read.max(self.ola_base) } else { r.lo };
        let c_first = (destination - (self.reach / 2) as i64 - half).min(add_from);
        let c_last = destination + ms(cfg.attack_after_ms);
        // the output over all the frames' span, once a sample (the frames overlap four times, each
        // read it twice: a division by the overlap's weight each time)
        let t0 = if begin { lo.max(c_first - half) } else { r.t0 };
        self.attack_outputs(sr, begin, t0, c_last, half, n, ch);
        // the frames: centres hop apart from c_first to c_last, those within the output kept and finished
        let fin = if begin { self.finalized_until } else { r.fin };
        let lefts = move || {
            (0..).map(move |j: i64| c_first + j * hop as i64).take_while(move |&c| c <= c_last).map(move |c| c - half)
                .filter(move |&left| left >= lo && left + n as i64 <= fin)
        };
        if begin {
            let Some(first) = lefts().next() else { return true };
            let last = lefts().last().unwrap_or(first) + n as i64;
            sr.added.clear();
            sr.added.resize((last - first) as usize * ch, 0.0);
            *r = Restoring { factor, lo, fin, t0, first, last, next: first, flushed: first, ..*r };
        }
        let span =
            AttackSpan { at, destination, factor, ch, n, bins, half, fade, boundary, src_boundary, add_from, spread, t0 };
        self.make_attack_frames(sr, source, r, until, extra, &span, lefts)
    }

    /// (restore_attack's) the restoration's frames (their left edges ``lefts``) made, those the render reads (their
    /// left edge before ``until``) and ``extra`` more, their sum put into the correction where whole; true: all made.
    #[allow(clippy::too_many_arguments)]
    fn make_attack_frames<L, I>(&mut self, sr: &mut AttackSpectra, source: Src, r: &mut Restoring, until: i64,
                                extra: usize, span: &AttackSpan, lefts: L) -> bool
    where
        L: Fn() -> I,
        I: Iterator<Item = i64>,
    {
        let AttackSpan { ch, n, .. } = *span;
        let first = r.first;
        let mut made = 0usize;
        #[cfg(any(test, feature = "testing"))]
        let mut frames_made = 0usize;
        // the inverse unscaled (1 / n), Hann^2 at a quarter overlap sums to 1.5
        let scale = 1.0 / (n as f32 * 1.5);
        // each frame's gains, then its synthesis added at once (the frames in their order, as when all
        // the gains were taken first: the output is read before any is added)
        for left in lefts() {
            if left < r.next {
                continue;
            }
            if left >= until {
                if made >= extra {
                    break;
                }
                made += 1;
            }
            r.next = left + 1;
            #[cfg(any(test, feature = "testing"))]
            {
                frames_made += 1;
            }
            let keep = Self::attack_powers(sr, span, source, left);
            Self::attack_gains(sr, span, left, keep);
            Self::attack_synthesis(sr, span, left, first, keep, scale);
        }
        #[cfg(any(test, feature = "testing"))]
        RESTORE_FRAMES_AT_ONCE.with(|c| c.set(c.get().max(frames_made)));
        // the sum is whole up to the next frame's left edge (to its end when none is left): into the correction
        let next_left = lefts().find(|&l| l >= r.next);
        let whole_to = next_left.unwrap_or(r.last);
        self.add_restored(&sr.added, ch, r, whole_to);
        next_left.is_none()
    }

    /// (restore_attack's) the bass's ramp made with the spectra (an attack ``amount_low`` sure at ``rate``, ``n``
    /// points), the band in their buffer.
    fn attack_band(sr: &mut AttackSpectra, cfg: &Config, rate: f64, n: usize, amount_low: f64) {
        let ramp = |f: f64, at: f64, width: f64| ((f - (at - 0.5 * width)) / width).clamp(0.0, 1.0);
        // the bass's ramp made with the spectra, the band in their buffer
        for (k, b) in sr.band.iter_mut().enumerate() {
            let high = ramp(k as f64 * rate / n as f64, cfg.attack_whole_hz, cfg.crossover_width_hz);
            *b = sr.bass[k] * (amount_low + (1.0 - amount_low) * high) as f32;
        }
    }

    /// (restore_attack's) the output over the frames' span from ``t0`` (begun: ``begin``), each sample once.
    #[allow(clippy::too_many_arguments)]
    fn attack_outputs(&self, sr: &mut AttackSpectra, begin: bool, t0: i64, c_last: i64, half: i64, n: usize,
                      ch: usize) {
        if begin {
            let t1 = self.finalized_until.min(c_last - half + n as i64).max(t0);
            let outs = &mut sr.outs;
            outs.clear();
            outs.resize((t1 - t0) as usize * ch, 0.0);
            for t in t0..t1 {
                let i = (t - self.ola_base) as usize;
                for k in 0..ch {
                    outs[(t - t0) as usize * ch + k] = self.ola[i * ch + k] + self.correction[i * ch + k];
                }
            }
        }
    }

    /// (restore_attack's) the frame at ``left``: the output's and the source's powers (summed over the channels), and
    /// before the attack's boundary theirs cut there; the frame's samples kept before the boundary.
    fn attack_powers(sr: &mut AttackSpectra, span: &AttackSpan, source: Src, left: i64) -> usize {
        let AttackSpan { at, destination, factor, ch, n, bins, half, fade, boundary, src_boundary, t0, .. } = *span;
        let before = |t: i64, edge: i64| fade_before(fade, t, edge);
        // the two spans the frame reads (about the attack at its own speed, where its music is), each read
        // once (a stems' mix made there first: stems.rs Src)
        let mapped = at - ((destination - (left + half)) as f64 * factor).round() as i64;
        let attack = Frames::of(source, ch, at + left - destination, n);
        let music = Frames::of(source, ch, mapped - half, n);
        let [py, px, py_pre, px_pre] = &mut sr.powers;
        for v in [&mut *py, &mut *px, &mut *py_pre, &mut *px_pre] {
            v.fill(0.0);
        }
        let keep = (boundary - left).clamp(0, n as i64) as usize;
        for k in 0..ch {
            let output = |t: i64| -> f32 { sr.outs[(t - t0) as usize * ch + k] };
            // the output, and the source about its attack at its own speed
            for (j, v) in sr.input.iter_mut().enumerate() {
                *v = output(left + j as i64) * sr.window[j];
            }
            sr.fft.process_with_scratch(&mut sr.input, &mut sr.y, &mut sr.scratch).ok();
            for (j, v) in sr.input.iter_mut().enumerate() {
                *v = attack.at(at + left + j as i64 - destination, k) * sr.window[j];
            }
            sr.fft.process_with_scratch(&mut sr.input, &mut sr.x[k], &mut sr.scratch).ok();
            for m in 0..bins {
                py[m] += sr.y[m].norm_sqr();
                px[m] += sr.x[k][m].norm_sqr();
            }
            if keep == 0 {
                continue;
            }
            // before the attack: the output's frame cut there, the source's where that music is, cut where its
            // attack begins, each by its window's energy (the two kept spans differ)
            let mut ey = 0f32;
            for (j, v) in sr.input.iter_mut().enumerate() {
                let t = left + j as i64;
                let a = if keep == n { 1.0 } else { before(t, boundary) } * sr.window[j];
                ey += a * a;
                *v = a * output(t);
            }
            sr.fft.process_with_scratch(&mut sr.input, &mut sr.yp[k], &mut sr.scratch).ok();
            let mut ex = 0f32;
            for (j, v) in sr.input.iter_mut().enumerate() {
                let i = mapped + j as i64 - half;
                let a = before(i, src_boundary) * sr.window[j];
                ex += a * a;
                *v = a * music.at(i, k);
            }
            sr.fft.process_with_scratch(&mut sr.input, &mut sr.xp, &mut sr.scratch).ok();
            if ey > 0.0 && ex > 0.0 {
                for m in 0..bins {
                    py_pre[m] += sr.yp[k][m].norm_sqr() / ey;
                    px_pre[m] += sr.xp[m].norm_sqr() / ex;
                }
            }
        }
        keep
    }

    /// (restore_attack's) the frame at ``left``'s gains: the attack's added (from ``add_from``), the output's cut
    /// before it (``keep``: its samples kept before the boundary).
    fn attack_gains(sr: &mut AttackSpectra, span: &AttackSpan, left: i64, keep: usize) {
        let AttackSpan { half, add_from, spread, .. } = *span;
        let (bass, band) = (&sr.bass, &sr.band);
        let smooth = |v: &[f32], out: &mut [f32]| {
            for (m, o) in out.iter_mut().enumerate() {
                let (a, b) = (m.saturating_sub(spread), (m + spread + 1).min(v.len()));
                *o = v[a..b].iter().sum::<f32>() / (b - a) as f32;
            }
        };
        let [py, px, py_pre, px_pre] = &sr.powers;
        let [spy, spx, spy_pre, spx_pre] = &mut sr.smoothed;
        smooth(py, spy);
        smooth(px, spx);
        smooth(py_pre, spy_pre);
        smooth(px_pre, spx_pre);
        let adds = left + half >= add_from;
        for (m, g) in sr.g.iter_mut().enumerate() {
            *g = if adds && spx[m] > 0.0 { (1.0 - spy[m] / spx[m]).max(0.0).sqrt() * band[m] } else { 0.0 };
        }
        for (m, c) in sr.cut.iter_mut().enumerate() {
            *c = if keep > 0 && spy_pre[m] > spx_pre[m] {
                ((spx_pre[m] / spy_pre[m]).sqrt() - 1.0) * bass[m]
            } else {
                0.0
            };
        }
    }

    /// (restore_attack's) the frame at ``left``'s synthesis added to the sum (its frames from ``first``; ``scale``
    /// the inverse's).
    fn attack_synthesis(sr: &mut AttackSpectra, span: &AttackSpan, left: i64, first: i64, keep: usize, scale: f32) {
        let AttackSpan { ch, n, bins, fade, boundary, .. } = *span;
        let before = |t: i64, edge: i64| fade_before(fade, t, edge);
        // the frame's synthesis
        let base = (left - first) as usize;
        let cuts = keep > 0 && !sr.cut.iter().all(|v| *v == 0.0);
        for k in 0..ch {
            for m in 0..bins {
                sr.spec[m] = sr.x[k][m] * sr.g[m];
            }
            sr.spec[0].im = 0.0;
            sr.spec[bins - 1].im = 0.0;
            sr.ifft.process_with_scratch(&mut sr.spec, &mut sr.out, &mut sr.scratch).ok();
            for j in 0..n {
                sr.added[(base + j) * ch + k] += sr.out[j] * sr.window[j] * scale;
            }
            if !cuts {
                continue;
            }
            for m in 0..bins {
                sr.spec[m] = sr.yp[k][m] * sr.cut[m];
            }
            sr.spec[0].im = 0.0;
            sr.spec[bins - 1].im = 0.0;
            sr.ifft.process_with_scratch(&mut sr.spec, &mut sr.out, &mut sr.scratch).ok();
            for j in 0..n {
                sr.added[(base + j) * ch + k] += sr.out[j] * sr.window[j] * scale * before(left + j as i64, boundary);
            }
        }
    }

    /// (restore_attack's) the restoration's sum (``added``, from its first frame on) put into the correction from
    /// where it was last up to ``whole_to``.
    fn add_restored(&mut self, added: &[f32], ch: usize, r: &mut Restoring, whole_to: i64) {
        let first = r.first;
        for t in r.flushed..whole_to {
            if t < self.ola_base {
                continue; // (read and let go already)
            }
            let (i, j) = ((t - self.ola_base) as usize, (t - first) as usize);
            for k in 0..ch {
                self.correction[i * ch + k] += added[j * ch + k];
            }
        }
        r.flushed = r.flushed.max(whole_to);
    }

    /// The attacks due restored. A few frames a render (restore_frames): one under way goes on first;
    /// a new one due while it does: that one made whole first (the next reads the output with it in), which is rare
    /// (attacks closer than its few renders).
    fn apply_due_events(&mut self, source: Src, until: i64) {
        if let Some(mut r) = self.restoring.take() {
            let mut light = self.light.take().expect("the stretcher's bands");
            let done = self.restore_attack(&mut light, source, &mut r, false, until, self.restore_frames);
            self.light = Some(light);
            if !done {
                self.restoring = Some(r);
            }
        }
        if !self.restoring_attacks() {
            // (none restored: nearer unity, or its look-ahead still growing back; their phases reset instead)
            self.pending_events.clear();
            return;
        }
        while let Some(&(destination, at, event)) = self.pending_events.front() {
            if destination + self.attack_after > self.finalized_until {
                return;
            }
            if let Some(mut r) = self.restoring.take() {
                let mut light = self.light.take().expect("the stretcher's bands");
                self.restore_attack(&mut light, source, &mut r, false, i64::MAX, usize::MAX);
                self.light = Some(light);
            }
            self.pending_events.pop_front();
            let cfg = self.cfg;
            let span = cfg.dry_transient_full_strength - cfg.dry_transient_threshold;
            let dry = ((event.strength - cfg.dry_transient_threshold) / span).clamp(0.0, 1.0);
            let kick = ((event.kick - Self::KICK_CONFIDENCE_FROM) / Self::KICK_CONFIDENCE_SPAN).clamp(0.0, 1.0);
            let mut light = self.light.take().expect("the stretcher's bands");
            let mut lap = frame_stats::start();
            let mut r = Restoring { at, destination, amount_low: dry.max(kick), factor: 1.0, lo: 0, fin: 0, t0: 0, first: 0,
                                    last: 0, next: 0, flushed: 0 };
            let done = self.restore_attack(&mut light, source, &mut r, true, until, self.restore_frames);
            frame_stats::stage(10, &mut lap);
            self.light = Some(light);
            if !done {
                self.restoring = Some(r);
            }
        }
    }
}

impl Stretcher {
    /// The attacks restored now: on, its look-ahead whole, the source the track as it is (else their
    /// frames' phases reset: process_frame).
    fn restoring_attacks(&self) -> bool {
        self.steer.on && !self.stems_mixed && self.steer.ahead >= self.attack_ahead
    }

    /// The attacks' restoration at ``factor`` (Config::restore_from, restore_off): on from restore_from
    /// off unity, off under restore_off (or a stems' mix: stems_mixed) once none is under way; its look-ahead toward
    /// its own (attack_ahead) a hop a call, at once to none.
    fn steer_restoration(&mut self, factor: f64) {
        let off = (factor - 1.0).abs();
        if self.steer.on {
            if (off < self.cfg.restore_off || self.stems_mixed) && self.restoring.is_none() {
                self.steer.on = false;
            }
        } else if off >= self.cfg.restore_from && !self.stems_mixed {
            self.steer.on = true;
        }
        let target = if self.steer.on { self.attack_ahead } else { 0 };
        self.steer.ahead = if target <= self.steer.ahead { target } else { (self.steer.ahead + self.hop).min(target) };
    }
}

impl Light {
    /// A new stream: nothing of the last one's frames kept.
    fn restart(&mut self) {
        self.previous_center = None;
        self.upper.previous_center = None;
        self.split.reset();
        self.ola_low.clear();
        self.weight_low.clear();
        self.low_base = 0;
        self.up_done = 0;
        let low_bin_hz = self.rate / self.split.d as f64 / (2 * (self.low_gain.len() - 1)) as f64;
        self.set_crossover(self.cross_default_hz, low_bin_hz);
    }

    /// The crossover at ``hz``: the low band's gain (its bins ``low_bin_hz`` apart) and the upper band's moved.
    fn set_crossover(&mut self, hz: f64, low_bin_hz: f64) {
        if hz == self.cross_hz {
            return;
        }
        let w = self.cross_width_hz;
        move_crossover(&mut self.low_gain, low_bin_hz, self.cross_hz, hz, w, false);
        let upper_bin_hz = self.rate / self.upper.n_fft as f64;
        move_crossover(&mut self.upper.gain, upper_bin_hz, self.cross_hz, hz, w, true);
        self.cross_hz = hz;
    }
}


/// (the tests') COLD_TRACE set: each stream started whole says where it was started from (read once: Stretcher::new)
#[cfg(any(test, feature = "testing"))]
fn cold_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("COLD_TRACE").is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stretcher that restores attacks, in any profile the run is made in (MIXLYZER_STRETCH_CFG; xLL's restores
    /// none: LL's windows there).
    fn restoring() -> Stretcher {
        let mut cfg = Stretcher::config_over(Config::default());
        cfg.attack_reset = false;
        Stretcher::with_config(2, 48_000, cfg)
    }

    /// A test track: a held chord over a kick and a hat every quarter of a second, some noise (48 kHz stereo).
    fn track(seconds: f64) -> Vec<f32> {
        let rate = 48_000.0;
        let n = (seconds * rate) as usize;
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut out = Vec::with_capacity(2 * n);
        for i in 0..n {
            let t = i as f64 / rate;
            let beat = (t * 4.0).fract() / 4.0;
            let kick = (-beat * 40.0).exp() * (2.0 * PI * (60.0 + 90.0 * (-beat * 30.0).exp()) * t).sin();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let noise = (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            let hat = (-beat * 300.0).exp() * noise;
            let chord = [220.0, 277.2, 329.6, 1760.0].iter().map(|f| (2.0 * PI * f * t).sin()).sum::<f64>() * 0.08;
            let l = 0.5 * kick + 0.3 * hat + chord + 0.01 * noise;
            out.push(l as f32);
            out.push((0.9 * l + 0.02 * noise) as f32);
        }
        out
    }

    fn render<'s>(s: &mut Stretcher, source: impl Into<Src<'s>>, pos: f64, factor: f64, seconds: f64) -> Vec<f32> {
        let source: Src = source.into();
        let mut out = Vec::new();
        let mut p = pos;
        while out.len() < (seconds * 96_000.0) as usize {
            let r = s.render(source, p, factor, 512);
            if r.is_empty() {
                break;
            }
            p = s.expected_input_position().unwrap();
            out.extend_from_slice(&r);
        }
        out
    }

    /// The detector's table (made once for the track) gives a stream from the track's start the same
    /// samples as the stream's own detection, slowed (the noise's partials read) and sped up.
    #[test]
    fn the_detector_table_renders_as_the_streams_own_detection() {
        let source = Arc::new(track(6.0));
        let table = Table::spawn(source.clone(), crate::source::slice_id(&source).track, 2, 48_000, || {});
        table.wait();
        assert!(table.made().1 > (6.0 * 48_000.0 / 512.0) as i64, "the table made to the end: {:?}", table.made());
        for factor in [0.8, 1.12] {
            let mut own = Stretcher::new(2, 48_000);
            let mut read = Stretcher::new(2, 48_000);
            read.set_detector_table(Some(&table));
            let a = render(&mut own, &source[..], 0.0, factor, 4.0);
            let b = render(&mut read, &source[..], 0.0, factor, 4.0);
            assert!(read.detector.from_table, "the stream read the table");
            assert_eq!(a.len(), b.len());
            let same = a.iter().zip(&b).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
            assert_eq!(same, a.len(), "factor {factor}: {} of {} samples differ", a.len() - same, a.len());
        }
    }

    /// A deck's stems' mix (another buffer of the track's frames) read as the track by its table: no
    /// detection of its own (none made again at a stem's change: the user's, 2026-11-24), the track's samples.
    #[test]
    fn a_stems_mix_reads_the_tracks_table() {
        let source = Arc::new(track(4.0));
        let table = Table::spawn(source.clone(), crate::source::slice_id(&source).track, 2, 48_000, || {});
        table.wait();
        let samples: Vec<f32> = source.to_vec();
        let track = SourceId::new(table.track(), 0);
        let (track_src, mix_src) = (crate::Plain::new(&source, 2, track), crate::Plain::new(&samples, 2, SourceId::new(track.track, 1)));
        let (mut a, mut b) = (Stretcher::new(2, 48_000), Stretcher::new(2, 48_000));
        a.set_detector_table(Some(&table));
        b.set_detector_table(Some(&table));
        let x = render(&mut a, Src::checked(&track_src).unwrap(), 0.0, 1.12, 3.0);
        let y = render(&mut b, Src::checked(&mix_src).unwrap(), 0.0, 1.12, 3.0);
        assert!(b.detector.from_table, "the mix's stream read the table");
        assert!(x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()), "the track's samples");
    }

    /// A stream of a stems' mix off the track's levels restores no attack off unity: their frames'
    /// phases reset (the user's, 2026-11-24); the track again: restored as before.
    #[test]
    fn a_stems_mix_resets_its_attacks_phases() {
        let source = track(12.0);
        let mut s = restoring();
        let mut pos = 0.0;
        let mut run = |s: &mut Stretcher, renders: usize| {
            RESTORE_FRAMES_AT_ONCE.with(|c| c.set(0));
            for _ in 0..renders {
                assert!(!s.render(&source, pos, 1.1, 480).is_empty());
                pos = s.expected_input_position().unwrap();
            }
            RESTORE_FRAMES_AT_ONCE.with(|c| c.get())
        };
        s.set_stems_mixed(true);
        assert_eq!(run(&mut s, 400), 0, "a stems' mix: none restored");
        assert!(!s.steer.on && s.steer.ahead == 0, "none looked ahead for");
        s.set_stems_mixed(false);
        assert!(run(&mut s, 400) > 0, "the track again: its attacks restored");
        assert!(s.steer.on && s.steer.ahead == s.attack_ahead);
        s.set_stems_mixed(true);
        run(&mut s, 50);
        assert!(!s.steer.on && s.steer.ahead == 0, "a stems' mix again: let go");
    }

    /// A stream of another source than the table's detects its own (the table is not read).
    #[test]
    fn a_table_of_another_source_is_not_read() {
        let source = Arc::new(track(2.0));
        let other = track(2.0);
        let table = Table::spawn(source.clone(), crate::source::slice_id(&source).track, 2, 48_000, || {});
        table.wait();
        let mut s = Stretcher::new(2, 48_000);
        s.set_detector_table(Some(&table));
        let out = render(&mut s, &other, 0.0, 0.9, 1.0);
        assert!(!out.is_empty() && !s.detector.from_table);
    }

    /// A warm-up behind its reading for long (renders of whole hops, made ahead once: the stream never
    /// catches up, the original read meanwhile) keeps its output in the room made for it (let go in a frame, not
    /// after a read), and sounds as a stream whose room is larger than it ever needs, bit for bit.
    #[test]
    fn a_warm_up_behind_its_reading_stays_in_its_room() {
        let source = track(30.0);
        let mut a = Stretcher::new(2, 48_000);
        let mut b = Stretcher::new(2, 48_000);
        let room = a.ola.capacity();
        // b's rooms 8 times as large: never let go in a frame
        b.ola.reserve_exact(8 * room);
        b.correction.reserve_exact(8 * room);
        let light = b.light.as_mut().unwrap();
        light.ola_low.reserve_exact(8 * light.ola_low.capacity());
        light.weight_low.reserve_exact(8 * light.weight_low.capacity());
        let (mut outs, mut let_go) = ([Vec::new(), Vec::new()], [0i64; 2]);
        for (i, (s, out)) in [&mut a, &mut b].into_iter().zip(&mut outs).enumerate() {
            s.follow(&source, 0.0);
            let mut pos = 0.0;
            for k in 0..200 {
                if k == 41 {
                    assert!(s.warming, "the warm-up behind its reading");
                    let_go[i] = s.ola_base;
                    while s.work_ahead(&source, 384) {}
                }
                let r = s.render(&source, pos, 1.06, if k <= 40 { 2048 } else { 512 });
                pos = s.expected_input_position().unwrap();
                out.extend_from_slice(&r);
                if k == 0 {
                    s.work_ahead(&source, 384);
                }
            }
            assert!(!s.warming && s.streaming, "the stream heard");
        }
        assert!(let_go[0] > 0 && let_go[1] == 0, "let go in a frame: {let_go:?}");
        assert_eq!(a.ola.capacity(), room, "the output grown past its room");
        assert_eq!(outs[0].len(), outs[1].len());
        let differ = outs[0].iter().zip(&outs[1]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(differ, 0, "{differ} of {} samples differ", outs[0].len());
    }

    #[test]
    fn round_even_is_round_ties_even() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut values = vec![0.0, -0.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 1e-300, 2.0f64.powi(51) - 0.5, 2.0f64.powi(51),
                              2.0f64.powi(51) + 0.5, -(2.0f64.powi(52) - 0.5), 1e300, f64::INFINITY];
        for _ in 0..100_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = (x >> 11) as f64 / (1u64 << 53) as f64;
            values.push((u - 0.5) * 2.0f64.powi((x % 60) as i32));
        }
        // equal (a zero's sign may differ: -0.4 gives +0, which ``wrap`` subtracts alike)
        for v in values {
            assert_eq!(round_even(v), v.round_ties_even(), "{v}");
        }
    }

    /// An attack's restoration made a few frames a render (restore_frames) reads as when all of its
    /// frames are made in the render it falls due in: bit for bit, whatever the renders' sizes.
    #[test]
    fn an_attacks_restoration_made_a_few_frames_a_render_is_the_same() {
        let source = track(6.0);
        let sizes = [110usize, 441, 64, 880, 110, 257, 1, 2048];
        let run = |frames: usize, factor: f64| -> (Vec<f32>, usize) {
            let mut s = restoring();
            s.restore_frames = frames;
            RESTORE_FRAMES_AT_ONCE.with(|c| c.set(0));
            let (mut out, mut pos, mut k) = (Vec::new(), 0.0, 0usize);
            while out.len() < 2 * 48_000 * 4 {
                let r = s.render(&source, pos, factor, sizes[k % sizes.len()]);
                k += 1;
                if r.is_empty() {
                    break;
                }
                pos = s.expected_input_position().unwrap();
                out.extend(r);
            }
            (out, RESTORE_FRAMES_AT_ONCE.with(|c| c.get()))
        };
        for factor in [0.8, 1.07, 1.5] {
            let (whole, most_whole) = run(usize::MAX, factor);
            assert!(most_whole > 8, "factor {factor}: attacks to restore in the test's track ({most_whole} frames at most)");
            for frames in [0usize, 2, 6] {
                let (parts, most) = run(frames, factor);
                assert_eq!(whole.len(), parts.len());
                let differ = whole.iter().zip(&parts).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(differ, 0, "factor {factor}, {frames} frames a render: {differ} of {} samples differ", whole.len());
                eprintln!("factor {factor}: {most_whole} frames of an attack at once; {frames} a render beyond the read: {most} at most");
            }
        }
    }

    /// The attacks restored from 3 % off unity (Config::restore_from), not under 2 % (restore_off): near
    /// unity none restored and their look-ahead gone (a bend heard 50 ms sooner), their frames' phases reset instead;
    /// past it the look-ahead grows back a hop a render (never at once), the restorations only once it is whole; back
    /// near unity it goes at once.
    #[test]
    fn near_unity_the_attacks_are_not_looked_ahead_for() {
        let source = track(12.0);
        let mut s = restoring();
        let (mut pos, mut most_ahead) = (0.0, 0i64);
        let mut run = |s: &mut Stretcher, factor: f64, renders: usize, most: &mut i64| {
            for _ in 0..renders {
                RESTORE_FRAMES_AT_ONCE.with(|c| c.set(0));
                let before = s.steer.ahead;
                let r = s.render(&source, pos, factor, 480);
                assert!(!r.is_empty());
                assert!(s.steer.ahead <= before.max(0) + s.hop, "the look-ahead grew more than a hop in one render");
                pos = s.expected_input_position().unwrap();
                *most = (*most).max(s.finalized_until - s.output_read);
            }
        };
        run(&mut s, 1.01, 200, &mut most_ahead);
        assert!(!s.steer.on && s.steer.ahead == 0, "near unity: none looked ahead for");
        assert!(most_ahead < s.attack_ahead, "near unity the stream made {most_ahead} frames ahead");
        run(&mut s, 1.05, 200, &mut most_ahead);
        assert!(s.steer.on && s.steer.ahead == s.attack_ahead, "past 3 %: the look-ahead whole again");
        run(&mut s, 1.025, 50, &mut most_ahead);
        assert!(s.steer.on, "between 2 and 3 %: as it was");
        run(&mut s, 1.015, 200, &mut most_ahead);
        assert!(!s.steer.on && s.steer.ahead == 0, "under 2 %: let go");
    }
}
