//! The output devices (cpal: WASAPI, ALSA / PulseAudio / JACK, CoreAudio; wasapi.rs) and the rings the engine
//! renders into ahead of them.
//!
//! The main device's callback only copies from the ring: rendering (the time stretch's tens of ms for a new
//! stream) happens on the engine's thread, which keeps the ring filled to the output buffer. Frames are
//! numbered by their ring index (counted since the engine started, never wrapping); the callback reports the
//! index it starts at and when that frame is heard (its time + the device's latency), so the engine knows the
//! frame being heard at any moment (`heard`). A flush (pause, a grab of the record) drops what the ring
//! holds from the read point on, faded out over a few ms in the callback itself (no click; the device's own
//! buffer, ~10 ms, still plays out).
//!
//! The deck's player renders into the main device's ring (its lane: [music, aids] a frame, before its mixer
//! channel); the callback reads it, then runs the mixer (mixer.rs: the channel strip, the master) and writes the
//! master to the device's channels as routed. The deck at its mixer channel's neutral settings, on the first two
//! channels, comes out as its player rendered it. The output runs from its opening to its end: silence while
//! nothing plays.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};

use crate::clock;
use crate::mixer::{MixParams, Mixer};

/// An open device's side of things: what its output thread reports and is told (the main device's ring's).
#[derive(Default)]
pub struct Port {
    pub sound_due: AtomicBool, // late wake-ups count only while sound is expected (the engine sets it each tick)
    pub max_frames: AtomicU64, // the most frames the device took at once since it was opened (its period or so)
    // the output thread woken late (WASAPI: more than 1.8 periods after the last wake-up: the device may have
    // played a gap although the ring held audio), and the longest gap between wake-ups (µs)
    pub late: AtomicU64,
    pub max_gap_us: AtomicU64,
    pub failed: AtomicBool,
    // the engine thread, woken after each read of the main device (it tops the ring up at once, not at its next
    // tick)
    pub engine_thread: OnceLock<std::thread::Thread>,
    // the output thread's scheduling (sched.rs): its state where its backend set it (the engine's own WASAPI
    // thread: MMCSS), else the engine's; Linux: its thread id (written by the callback) and the timer slack it
    // should take (it can set only its own: ns + 1, 0 = not asked)
    pub output_state: AtomicU32,
    pub output_tid: AtomicU64,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub output_slack: AtomicU64,
}

impl Port {
    /// A device opened again: its period and thread are seen anew.
    pub fn reset(&self) {
        self.max_frames.store(0, Ordering::Relaxed);
        self.output_state.store(0, Ordering::Relaxed);
        self.output_tid.store(0, Ordering::Relaxed);
    }
}

/// When a reader's frames are heard: its callback's report (the frame it started at, heard after the device's
/// latency, and the frames it took), under a sequence lock, and the frame being heard at any moment from it.
#[derive(Default)]
pub struct HeardClock {
    seq: AtomicU64,
    read: AtomicU64,
    at: AtomicU64, // f64 bits: clock::now() when `read` is heard
    frames: AtomicU64,
    latency: AtomicU64, // f64 bits, s
}

impl HeardClock {
    pub fn latency_frames(&self, rate: f64) -> f64 {
        f64::from_bits(self.latency.load(Ordering::Relaxed)) * rate
    }

    /// The frame being heard at clock time ``now`` (fractional).
    pub fn heard(&self, now: f64, rate: f64) -> f64 {
        let (r0, at, n0) = loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let r0 = self.read.load(Ordering::Relaxed);
            let at = f64::from_bits(self.at.load(Ordering::Relaxed));
            let n0 = self.frames.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == s1 {
                break (r0, at, n0);
            }
        };
        if at == 0.0 {
            return r0 as f64;
        }
        let elapsed = (now - at) * rate;
        (r0 as f64 + elapsed.clamp(-self.latency_frames(rate) - n0 as f64, n0 as f64)).max(0.0)
    }

    /// Frame ``start`` is heard after ``latency``, and the frames after it up to those taken. A callback that took
    /// nothing (silence alone) leaves the last report: the frames it took go on being heard after it, up to the
    /// last one (reported again, the frame heard would stay behind it).
    pub fn report(&self, start: u64, taken: u64, now: f64, latency: f64) {
        if taken == 0 && f64::from_bits(self.at.load(Ordering::Relaxed)) != 0.0 {
            self.latency.store(latency.to_bits(), Ordering::Relaxed);
            return;
        }
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s + 1, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        self.read.store(start, Ordering::Relaxed);
        self.at.store((now + latency).to_bits(), Ordering::Relaxed);
        self.frames.store(taken, Ordering::Relaxed);
        self.latency.store(latency.to_bits(), Ordering::Relaxed);
        self.seq.store(s + 2, Ordering::Release);
    }
}

pub struct Ring {
    buf: Box<[UnsafeCell<f32>]>,
    cap: u64, // frames
    ch: usize,
    rate: f64,
    fade: u64,
    write: AtomicU64,
    read: AtomicU64,
    flush_gen: AtomicU64,
    flush_cut: AtomicU64,
    heard: HeardClock,
    pub sound_due: AtomicBool, // underruns count only while sound is expected
    pub underruns: AtomicU64,
    pub port: Arc<Port>, // the main device's
    // the mixer's settings (attach_mixer)
    mix: OnceLock<Arc<MixParams>>,
}

unsafe impl Sync for Ring {}
unsafe impl Send for Ring {}

impl Ring {
    pub fn new(cap_frames: u64, ch: usize, rate: f64, port: Arc<Port>) -> Ring {
        let buf: Vec<UnsafeCell<f32>> = (0..cap_frames as usize * ch).map(|_| UnsafeCell::new(0.0)).collect();
        Ring {
            buf: buf.into_boxed_slice(),
            cap: cap_frames,
            ch,
            rate,
            fade: (rate / 100.0).max(1.0) as u64, // 10 ms, a raised cosine (dsp::fade_gain)
            write: AtomicU64::new(0),
            read: AtomicU64::new(0),
            flush_gen: AtomicU64::new(0),
            flush_cut: AtomicU64::new(0),
            heard: HeardClock::default(),
            sound_due: AtomicBool::new(false),
            underruns: AtomicU64::new(0),
            port,
            mix: OnceLock::new(),
        }
    }

    // Engine side
    /// Frames rendered so far: the next frame's index.
    pub fn written(&self) -> u64 {
        self.write.load(Ordering::Relaxed)
    }

    pub fn free(&self) -> u64 {
        self.cap - (self.write.load(Ordering::Relaxed) - self.read.load(Ordering::Acquire))
    }

    /// The next frame the callback takes.
    pub fn read_index(&self) -> u64 {
        self.read.load(Ordering::Acquire)
    }

    /// Frames written and not yet taken by the callback.
    pub fn level(&self) -> u64 {
        self.write.load(Ordering::Relaxed).saturating_sub(self.read.load(Ordering::Acquire))
    }

    /// Appends interleaved frames (the caller keeps within `free`).
    pub fn push(&self, data: &[f32]) {
        let n = (data.len() / self.ch) as u64;
        debug_assert!(n <= self.free());
        let w = self.write.load(Ordering::Relaxed);
        for (k, frame) in data.chunks_exact(self.ch).enumerate() {
            let at = ((w + k as u64) % self.cap) as usize * self.ch;
            for c in 0..self.ch {
                unsafe { *self.buf[at + c].get() = frame[c] };
            }
        }
        self.write.store(w + n, Ordering::Release);
    }

    /// Drops what the ring holds from the frame being read on (faded out by the callback).
    pub fn flush(&self) {
        self.flush_cut.store(self.write.load(Ordering::Relaxed), Ordering::Relaxed);
        self.flush_gen.fetch_add(1, Ordering::Release);
    }

    pub fn latency_frames(&self) -> f64 {
        self.heard.latency_frames(self.rate)
    }

    /// The frame being heard at clock time ``now`` (fractional).
    pub fn heard(&self, now: f64) -> f64 {
        self.heard.heard(now, self.rate)
    }

    /// The mixer's settings (main.rs sets them once, before the device is opened).
    pub fn attach_mixer(&self, params: Arc<MixParams>) {
        let _ = self.mix.set(params);
    }

    // Callback side
    /// Reads up to ``frames`` frames of this lane into ``dst`` (``self.ch`` a frame; silence where the lane has none),
    /// a flush's fade applied; returns the frames taken (played) and those missing while sound was due.
    fn read_lane(&self, dst: &mut [f32], frames: usize, ls: &mut LaneState) -> (u64, u64) {
        let generation = self.flush_gen.load(Ordering::Acquire);
        if generation != ls.flush_seen {
            ls.flush_seen = generation;
            ls.cut = self.flush_cut.load(Ordering::Relaxed);
            // a fade going on goes on down from where it is, to the new cut (restarted, the old audio's gain would
            // jump back up to full: a click)
            if ls.fade_left == 0 {
                ls.fade_left = self.fade;
            }
        }
        let mut read = self.read.load(Ordering::Relaxed);
        let write = self.write.load(Ordering::Acquire);
        let due = self.sound_due.load(Ordering::Relaxed);
        let (mut taken, mut missing) = (0u64, 0u64);
        for f in 0..frames {
            let o = &mut dst[f * self.ch..(f + 1) * self.ch];
            if ls.fade_left > 0 && read >= ls.cut {
                ls.fade_left = 0; // the old audio ran out: the new goes on as it is
            }
            if read < write {
                let at = (read % self.cap) as usize * self.ch;
                let gain = if ls.fade_left > 0 {
                    let g = crate::dsp::fade_gain(ls.fade_left as f32 / self.fade as f32);
                    ls.fade_left -= 1;
                    if ls.fade_left == 0 {
                        read = read.max(ls.cut).saturating_sub(1); // +1 below
                    }
                    g
                } else {
                    1.0
                };
                for (c, v) in o.iter_mut().enumerate() {
                    *v = unsafe { *self.buf[at + c].get() } * gain;
                }
                read += 1;
                taken += 1;
            } else {
                if ls.fade_left > 0 {
                    ls.fade_left = 0;
                    read = read.max(ls.cut);
                }
                o.iter_mut().for_each(|v| *v = 0.0);
                if due {
                    missing += 1;
                }
            }
        }
        self.read.store(read, Ordering::Release);
        (taken, missing)
    }

    /// The lane's report (HeardClock::report) and its underruns.
    fn report(&self, start_read: u64, taken: u64, missing: u64, now: f64, latency: f64) {
        if missing > 0 {
            self.underruns.fetch_add(missing, Ordering::Relaxed);
        }
        self.heard.report(start_read, taken, now, latency);
    }

    /// The main device's callback: the deck's lane (this ring) read, mixed (mixer.rs), the master written to the
    /// device's channels as routed.
    pub(crate) fn fill<T: SizedSample + FromSample<f32>>(&self, out: &mut [T], state: &mut CallbackState, latency: f64) {
        #[cfg(target_os = "linux")]
        crate::sched::output_thread(&self.port);
        let ch_out = state.channels;
        let frames = out.len() / ch_out;
        let now = clock::now();
        self.port.max_frames.fetch_max(frames as u64, Ordering::Relaxed);
        let Some(params) = self.mix.get() else {
            out.iter_mut().for_each(|v| *v = T::EQUILIBRIUM);
            return;
        };
        let mix = params.read();
        let lch = self.ch; // a lane's frame: the deck's music and aids
        // the lane's report covers the whole callback: where it started and what it took
        let start_read = self.read.load(Ordering::Relaxed);
        let (mut taken, mut missing) = (0u64, 0u64);
        let mut done = 0;
        while done < frames {
            let n = (frames - done).min(SCRATCH_FRAMES);
            let (t, m) = self.read_lane(&mut state.scratch, n, &mut state.lane);
            taken += t;
            missing += m;
            let block = (t > 0).then(|| &state.scratch[..n * lch]);
            state.mixer.process(block, n, &mix, params);
            let out = &mut out[done * ch_out..(done + n) * ch_out];
            route(out, ch_out, n, &mix, &state.mixer);
            done += n;
        }
        // the master's limiter delay is heard on top of the device's latency: the deck's frames come out that late
        self.report(start_read, taken, missing, now, latency + state.mixer.delay(&mix));
        if taken > 0 {
            if let Some(t) = self.port.engine_thread.get() {
                t.unpark();
            }
        }
    }
}

/// The frames a callback reads at once (a longer callback is read in pieces).
const SCRATCH_FRAMES: usize = 2048;
/// The most channels the deck plays (stereo; a mono device's deck: one); its lane holds twice as many (its music
/// and its listening aids).
pub const DECK_CH_MAX: usize = 2;

/// ``rate`` refused below ipc::MIN_RATE (44.1 kHz) or above ipc::MAX_RATE (192 kHz), in words.
pub fn check_rate(rate: u32) -> Result<(), String> {
    if rate < crate::ipc::MIN_RATE {
        return Err(format!("{rate} Hz is below the engine's 44.1 kHz"));
    }
    if rate > crate::ipc::MAX_RATE {
        return Err(format!("{rate} Hz is above the engine's 192 kHz"));
    }
    Ok(())
}
const LANE_CH_MAX: usize = 2 * DECK_CH_MAX;

/// The master into ``out``'s channels as routed (the others silent).
fn route<T: SizedSample + FromSample<f32>>(out: &mut [T], ch_out: usize, n: usize, mix: &crate::mixer::Mix,
                                          mixer: &Mixer) {
    let r = mix.routes;
    for f in 0..n {
        let o = &mut out[f * ch_out..(f + 1) * ch_out];
        o.iter_mut().for_each(|v| *v = T::EQUILIBRIUM);
        let mut put = |channel: u8, v: f32| {
            if (channel as usize) < ch_out {
                o[channel as usize] = T::from_sample(v);
            }
        };
        put(r[0], mixer.master[2 * f]);
        put(r[1], mixer.master[2 * f + 1]);
    }
}

/// The lane's flush, as the callback follows it.
#[derive(Clone, Copy, Default)]
struct LaneState {
    flush_seen: u64,
    cut: u64,
    fade_left: u64,
}

pub(crate) struct CallbackState {
    pub(crate) channels: usize,
    lane: LaneState,
    scratch: Vec<f32>, // the lane's frames, SCRATCH_FRAMES
    mixer: Mixer,
}

impl CallbackState {
    /// The device's (``channels``, ``rate``): its mixer (the deck stereo, mono on a mono device).
    pub(crate) fn new(channels: usize, rate: f64) -> CallbackState {
        CallbackState {
            channels,
            lane: LaneState::default(),
            scratch: vec![0.0; SCRATCH_FRAMES * LANE_CH_MAX],
            mixer: Mixer::new(rate, channels.clamp(1, DECK_CH_MAX), SCRATCH_FRAMES),
        }
    }
}

/// The audio API the output goes through (Settings > Playback's Audio API, native engine).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Api {
    /// Windows: the engine's own WASAPI output (wasapi.rs): the low-latency shared stream, or exclusive.
    Wasapi,
    /// cpal's output for the system: WASAPI's usual shared stream (Windows), ALSA (Linux), CoreAudio (macOS).
    Cpal,
    /// Linux: a JACK client (JACK's or PipeWire's server).
    Jack,
}

/// How the output reaches the device: the API and, for WASAPI, whether the device is taken exclusively.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mode {
    pub api: Api,
    pub exclusive: bool,
}

impl Mode {
    /// From the codes the GUI sends (api: 0 WASAPI, 1 cpal, 2 JACK); an API this system has not is cpal's.
    pub fn from_codes(api: u32, exclusive: u32) -> Mode {
        let api = match api {
            0 if cfg!(windows) => Api::Wasapi,
            2 if cfg!(target_os = "linux") => Api::Jack,
            _ => Api::Cpal,
        };
        Mode { api, exclusive: exclusive != 0 && api == Api::Wasapi }
    }

    /// As the console says it.
    pub fn label(self) -> &'static str {
        match (self.api, self.exclusive) {
            (Api::Wasapi, true) => "WASAPI exclusive",
            (Api::Wasapi, false) => "WASAPI low-latency shared",
            (Api::Jack, _) => "JACK",
            (Api::Cpal, _) if cfg!(windows) => "WASAPI shared (cpal)",
            (Api::Cpal, _) if cfg!(target_os = "linux") => "ALSA",
            (Api::Cpal, _) if cfg!(target_os = "macos") => "CoreAudio",
            (Api::Cpal, _) => "cpal",
        }
    }

    /// The code published: the API's, and 0x100 when exclusive.
    pub fn code(self) -> u32 {
        let api = match self.api {
            Api::Wasapi => 0,
            Api::Cpal => 1,
            Api::Jack => 2,
        };
        api | ((self.exclusive as u32) << 8)
    }
}

/// What keeps a device's stream: dropped, the stream ends and the device is let go.
#[allow(dead_code)] // held, not read
enum Backend {
    Cpal(cpal::Stream),
    #[cfg(windows)]
    Wasapi(crate::wasapi::WasapiOutput),
}

/// An open device, its stream running from its opening to its end.
pub struct Output {
    _backend: Backend,
    pub mode: Mode,      // the one in use (one that could not be opened falls back to cpal's)
    pub period_ms: f64,  // the device's period, 0 = not known
}

/// cpal's host for ``mode`` (JACK's on Linux, else the system's).
fn host(mode: Mode) -> cpal::Host {
    #[cfg(target_os = "linux")]
    if mode.api == Api::Jack {
        if let Ok(h) = cpal::host_from_id(cpal::HostId::Jack) {
            return h;
        }
    }
    let _ = mode;
    cpal::default_host()
}

/// A device's name as listed (its description's).
pub fn device_name(dev: &cpal::Device) -> String {
    dev.description().map(|d| d.name().to_string()).unwrap_or_default()
}

/// The output devices of ``mode``'s host: (name, channels) each, and the system's default's.
pub fn list(mode: Mode) -> (Option<(String, usize)>, Vec<(String, usize)>) {
    let host = host(mode);
    let channels = |d: &cpal::Device| d.default_output_config().map(|c| c.channels() as usize).unwrap_or(2);
    let default = host.default_output_device().map(|d| (device_name(&d), channels(&d)));
    let devices = match host.output_devices() {
        Ok(devices) => devices.map(|d| (device_name(&d), channels(&d))).filter(|(n, _)| !n.is_empty()).collect(),
        Err(_) => Vec::new(),
    };
    (default, devices)
}

/// An endpoint's name without Windows's instance number ("Speakers (2- DDJ-400)": "Speakers (DDJ-400)"): a device
/// plugged in again may come back under another number.
pub fn without_instance(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut rest = name;
    while let Some(at) = rest.find('(') {
        out.push_str(&rest[..=at]);
        rest = &rest[at + 1..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && rest[digits..].starts_with("- ") {
            rest = &rest[digits + 2..];
        }
    }
    out.push_str(rest);
    out
}

/// Of the devices ``names``, the one ``wanted`` names: its very name, else the only one of that name but for its
/// instance number.
pub fn pick(names: &[String], wanted: &str) -> Option<usize> {
    if let Some(k) = names.iter().position(|n| n == wanted) {
        return Some(k);
    }
    let key = without_instance(wanted);
    let mut matches = names.iter().enumerate().filter(|(_, n)| without_instance(n) == key);
    match (matches.next(), matches.next()) {
        (Some((k, _)), None) => Some(k),
        _ => None,
    }
}

/// An audio client's error codes (WASAPI's HRESULTs, cpal's "OS Error" the same in decimal) said in words.
pub fn explain(e: &str) -> String {
    const CODES: [(u32, &str, &str); 4] = [
        (0x8889_0004, "AUDCLNT_E_DEVICE_INVALIDATED", "the device was removed"),
        (0x8889_0008, "AUDCLNT_E_UNSUPPORTED_FORMAT", "the device does not take the format"),
        (0x8889_000A, "AUDCLNT_E_DEVICE_IN_USE", "a stream holds the device in exclusive mode"),
        (0x8889_000E, "AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED", "the device does not allow exclusive mode"),
    ];
    for (code, name, words) in CODES {
        if e.contains(&format!("0x{code:08X}")) || e.contains(&(code as i32).to_string()) {
            return format!("{e} ({name}: {words})");
        }
    }
    e.to_string()
}

/// The output device named ``name`` (None or "": the default); one not there: the default (the master plays on).
fn find(name: Option<&str>, mode: Mode) -> Result<cpal::Device, String> {
    let host = host(mode);
    if let Some(wanted) = name.filter(|n| !n.is_empty()) {
        if let Ok(devices) = host.output_devices() {
            let mut devices: Vec<cpal::Device> = devices.collect();
            let names: Vec<String> = devices.iter().map(device_name).collect();
            if let Some(k) = pick(&names, wanted) {
                return Ok(devices.swap_remove(k));
            }
        }
    }
    host.default_output_device().ok_or_else(|| "no output device".to_string())
}

/// The preferred format of the device named ``name`` (see find): (sample rate, channels).
pub fn default_format(name: Option<&str>, mode: Mode) -> Result<(u32, usize), String> {
    let dev = find(name, mode)?;
    let cfg = dev.default_output_config().map_err(|e| e.to_string())?;
    Ok((cfg.sample_rate(), cfg.channels() as usize))
}

/// Opens the device named ``name`` (see find) in ``mode`` at ``rate`` / ``channels`` (the session's: the track
/// was decoded for them) and starts it reading ``ring``; a mode that cannot be opened falls back to Shared.
/// Returns the output and the name of the device opened; an error in words (explain).
pub fn open(ring: Arc<Ring>, rate: u32, channels: usize, name: Option<&str>, mode: Mode)
    -> Result<(Output, String), String> {
    open_on(ring, rate, channels, name, mode).map_err(|e| explain(&e))
}

fn open_on(ring: Arc<Ring>, rate: u32, channels: usize, name: Option<&str>, mode: Mode)
    -> Result<(Output, String), String> {
    ring.port.reset();
    #[cfg(windows)]
    if mode.api == Api::Wasapi {
        match crate::wasapi::WasapiOutput::open(ring.clone(), rate, channels, name, mode.exclusive) {
            Ok((w, device, period_ms)) => {
                return Ok((Output { _backend: Backend::Wasapi(w), mode, period_ms }, device));
            }
            Err(e) => log_line!("{} output not opened ({}); cpal's WASAPI shared stream instead", mode.label(),
                                explain(&e)),
        }
    }
    let cpal_mode = Mode { api: if mode.api == Api::Jack { Api::Jack } else { Api::Cpal }, exclusive: false };
    let dev = find(name, cpal_mode)?;
    let def = dev.default_output_config().map_err(|e| e.to_string())?;
    // a small device buffer where the system lets one be asked for (ALSA, CoreAudio: ~5 ms; WASAPI's shared
    // stream takes its own)
    let buffer_size = match def.buffer_size() {
        cpal::SupportedBufferSize::Range { min, max } if !cfg!(windows) && cpal_mode.api != Api::Jack => {
            cpal::BufferSize::Fixed((rate / 200).clamp(*min, *max))
        }
        _ => cpal::BufferSize::Default,
    };
    let config = cpal::StreamConfig { channels: channels as u16, sample_rate: rate, buffer_size };
    let build_any = |config: &cpal::StreamConfig| match def.sample_format() {
        cpal::SampleFormat::F32 => build::<f32>(&dev, config, ring.clone()),
        cpal::SampleFormat::I16 => build::<i16>(&dev, config, ring.clone()),
        cpal::SampleFormat::I32 => build::<i32>(&dev, config, ring.clone()),
        cpal::SampleFormat::U16 => build::<u16>(&dev, config, ring.clone()),
        other => Err(format!("unsupported sample format {other:?}")),
    };
    let stream = match build_any(&config) {
        Ok(s) => s,
        Err(_) if config.buffer_size != cpal::BufferSize::Default => {
            build_any(&cpal::StreamConfig { buffer_size: cpal::BufferSize::Default, ..config })?
        }
        Err(e) => return Err(e),
    };
    stream.play().map_err(|e| e.to_string())?;
    let period_ms = match config.buffer_size {
        cpal::BufferSize::Fixed(f) => f as f64 * 1000.0 / rate as f64,
        cpal::BufferSize::Default => 0.0,
    };
    let buffer = match config.buffer_size {
        cpal::BufferSize::Fixed(f) => format!("{f} frames ({period_ms:.2} ms)"),
        cpal::BufferSize::Default => "the system's".to_string(),
    };
    log_line!("{}: {}, {:?} {rate} Hz {channels} ch, device buffer {buffer}", device_name(&dev), cpal_mode.label(),
              def.sample_format());
    Ok((Output { _backend: Backend::Cpal(stream), mode: cpal_mode, period_ms }, device_name(&dev)))
}

fn build<T: SizedSample + FromSample<f32> + 'static>(
    dev: &cpal::Device,
    config: &cpal::StreamConfig,
    ring: Arc<Ring>,
) -> Result<cpal::Stream, String> {
    let mut state = CallbackState::new(config.channels as usize, config.sample_rate as f64);
    let err_ring = ring.clone();
    dev.build_output_stream(
        *config,
        move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
            let ts = info.timestamp();
            let latency = ts.playback.duration_since(ts.callback).as_secs_f64();
            ring.fill(data, &mut state, latency);
        },
        move |err| {
            log_line!("device error: {err}");
            err_ring.port.failed.store(true, Ordering::Relaxed);
        },
        None,
    )
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn rates_outside_44_1_to_192_khz_are_refused() {
        for rate in [44_100, 48_000, 96_000, 192_000] {
            assert!(check_rate(rate).is_ok(), "{rate}");
        }
        for rate in [0, 22_050, 32_000, 44_099, 192_001, 352_800, 384_000] {
            assert!(check_rate(rate).is_err(), "{rate}");
        }
        // the time stretch's streams are made at every rate the engine plays at
        for rate in [44_100, 192_000] {
            assert!(stretchrs::Stream::new(&stretchrs::Setup::new(2, rate)).is_some(), "{rate}");
        }
    }

    #[test]
    fn a_device_plugged_in_again_is_found_under_another_number() {
        assert_eq!(without_instance("Speakers (2- DDJ-400)"), "Speakers (DDJ-400)");
        assert_eq!(without_instance("Line (12- USB Audio)"), "Line (USB Audio)");
        assert_eq!(without_instance("Speakers (Realtek(R) Audio)"), "Speakers (Realtek(R) Audio)");
        let listed = names(&["Speakers (Realtek(R) Audio)", "Speakers (3- DDJ-400)"]);
        assert_eq!(pick(&listed, "Speakers (Realtek(R) Audio)"), Some(0));
        assert_eq!(pick(&listed, "Speakers (2- DDJ-400)"), Some(1));
        assert_eq!(pick(&listed, "Speakers (DDJ-400)"), Some(1));
        assert_eq!(pick(&listed, "Speakers (2- DDJ-SB3)"), None);
        // two of that name: only the very name is taken
        let two = names(&["Speakers (3- DDJ-400)", "Speakers (4- DDJ-400)"]);
        assert_eq!(pick(&two, "Speakers (4- DDJ-400)"), Some(1));
        assert_eq!(pick(&two, "Speakers (2- DDJ-400)"), None);
    }

    #[test]
    fn a_second_flush_during_a_fade_fades_on_from_where_it_is() {
        // a pause, a play and a pause again within the fade (10 frames at 1 kHz): the old audio's gain goes on down,
        // never back up to full (a click)
        let ring = Ring::new(4096, 1, 1000.0, Arc::new(Port::default()));
        ring.push(&[1.0; 200]);
        let mut lane = LaneState::default();
        ring.flush();
        let mut out = [0f32; 5];
        ring.read_lane(&mut out, 5, &mut lane);
        assert!(out[4] < 1.0 && out[4] > 0.0, "half the fade read: {out:?}");
        ring.push(&[1.0; 50]);
        ring.flush();
        let mut rest = [0f32; 10];
        ring.read_lane(&mut rest, 10, &mut lane);
        assert!(rest[0] <= out[4], "the gain back up: {} after {}", rest[0], out[4]);
        assert!(rest.windows(2).all(|w| w[1] <= w[0]), "down to silence: {rest:?}");
    }

    #[test]
    fn audio_client_errors_in_words() {
        assert!(explain("low-latency shared stream refused: 0x8889000A").contains("AUDCLNT_E_DEVICE_IN_USE"));
        assert!(explain("Failed to initialize audio client: OS Error -2004287478").contains("exclusive mode"));
        assert_eq!(explain("no output device"), "no output device");
    }
}
