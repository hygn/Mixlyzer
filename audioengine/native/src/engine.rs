//! The deck's player (audioengine/python/feeder.py's PCMFeeder, its docs hold the design): a decoded track rendered
//! into the deck's lane ahead of what is heard, every block recorded on the timeline, so the playhead is the input
//! position actually being heard. The player renders the music alone; its mixer channel (mixer.rs: trim, EQ, Sound
//! Color FX, the fader, CUE) is the main device's callback's.
//!
//! Modes: speed (varispeed, or the pitch-preserving time stretch; while scrubbing it plays the original at unity,
//! released it takes the tempo at once) / none (pass-through). The stretcher's stream runs behind the original too, in
//! step with the deck (Voice: the shadow), so a switch to it is a crossfade, never a warm-up. With the time stretch off
//! unity a seek or a jump while playing
//! goes through a second stretcher prepared ahead a little each tick while the current one plays on, then
//! the two are crossfaded. Scratching plays the record under the hand instead (the platter, read_at). The listening
//! aids (the metronome's clicks, ducking the music under them, and reference tones) go beside the music in the lane:
//! a lane frame is [music (ch), aids (ch)], the aids added after the channel fader (their level their own).

use std::sync::Arc;

use crate::clock;
use crate::cursor::CursorPoller;
use crate::device::Ring;
use crate::dsp::{self, Platter, SpeedGain};
use crate::mixer::StripParams;
use crate::mixers::{Clicks, Tones};
use crate::monitor::Monitor;
use crate::shm::Pcm;
use crate::timeline::Timeline;
use stretchrs::{key_ratio, DetectorTable, Params, Place, Plain, Profile, Rendered, Setup, SourceId, Stream};

/// The key shift's range, semitones either way.
pub const KEY_SHIFT_MAX: i32 = 6;

/// A block faded in (a start) or out (a stop).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Fade {
    In,
    Out,
}

/// The command a response measurement answers (its index in Engine::responses).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Answer {
    Play = 0,
    Pause = 1,
    Seek = 2,
}

/// The frame whose hearing answers a play, a pause or a seek, and when that command was sent (the GUI's clock).
#[derive(Clone, Copy, Debug)]
struct Probe {
    frame: u64,
    sent_at: f64,
    answers: Answer,
}

/// What the standby stretcher is prepared for (Standby::purpose), one thing at a time.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Purpose {
    Idle,
    /// a seek while playing off unity: switched to once ready (tick); ``sent_at`` the command's time (its response)
    Seek { target: f64, sent_at: f64 },
    /// the armed JumpCUE's destination: switched to when the render head reaches its start ready (render_block)
    Jump { dest: f64 },
    /// a scrub let go with the time stretch off unity: the original plays on at unity up to input frame ``at``,
    /// where the tempo's stream prepared from there takes over (render_block). Nothing displaces it while it lasts:
    /// a jump meanwhile is taken without the standby (it would leave the deck at unity, its key lost, past it)
    Resume { at: f64 },
    /// stopped off unity: the stream from where play would start (CUE's preview, PLAY), prepared while stopped at
    /// ``step`` (the tempo moved: prepared again), so a start is no stream restart in one tick (~10 ms of work: CUE
    /// tapped fast ran a small buffer dry)
    Start { at: f64, step: f64 },
}

impl Purpose {
    /// The input frame its stream is prepared from (Idle: none).
    fn target(&self) -> Option<f64> {
        match *self {
            Purpose::Idle => None,
            Purpose::Seek { target, .. } => Some(target),
            Purpose::Jump { dest } => Some(dest),
            Purpose::Resume { at } => Some(at),
            Purpose::Start { at, .. } => Some(at),
        }
    }

    /// The same stream (the same kind from the same frame, ``len`` the track's): not prepared again.
    fn same_stream(&self, other: &Purpose, len: f64) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
            && self.target().map(|t| t.clamp(0.0, len)) == other.target().map(|t| t.clamp(0.0, len))
    }
}

/// The standby stretcher: a second stream prepared ahead, a little each tick, for one purpose at a time (a seek, a
/// jump, a scrub's resume, a start), then swapped with the one playing and crossfaded to. It alone holds what it is
/// prepared for and whether it is ready (cancel lets go of both together).
struct Standby {
    stream: Option<Box<Stream>>,
    purpose: Purpose,
    ready: bool,     // its stream prepared (work said so): the work-ahead goes on beside a jump
    step_cost: f64,  // one prepare_step's cost (s), smoothed: the work stops before it would overrun its budget
}

impl Standby {
    fn new(stream: Option<Box<Stream>>) -> Standby {
        Standby { stream, purpose: Purpose::Idle, ready: false, step_cost: 0.0005 }
    }

    /// Let go: nothing prepared.
    fn cancel(&mut self) {
        self.purpose = Purpose::Idle;
        self.ready = false;
    }

    /// A seek being prepared: where it goes.
    fn pending_seek(&self) -> Option<f64> {
        match self.purpose {
            Purpose::Seek { target, .. } => Some(target),
            _ => None,
        }
    }

    /// A scrub let go resuming the tempo: the original at unity until the stream prepared takes over.
    fn resuming(&self) -> bool {
        matches!(self.purpose, Purpose::Resume { .. })
    }

    /// Prepared for ``want`` at ``step`` and ``pitch`` (its target held within the track, ``len`` frames): the stream
    /// started again only when it is another (a key moved meanwhile is moved in place when it plays).
    fn prepare(&mut self, track: Option<&Track>, want: Purpose, (step, pitch): (f64, f64), len: f64) {
        if !self.purpose.same_stream(&want, len) {
            let target = want.target().unwrap_or(0.0).clamp(0.0, len);
            if let (Some(s), Some(t)) = (self.stream.as_mut(), track) {
                s.prepare(&t.source(), Place::new(target, step, pitch), &t.params());
            }
            self.ready = false;
        }
        self.purpose = want;
    }

    /// Its stream worked on within ``budget`` (s): a step at least, more while the next one (as long as they take)
    /// fits. True once its first ``count`` frames can be read.
    fn work(&mut self, track: Option<&Track>, budget: f64, count: usize) -> bool {
        let (Some(s), Some(t), false) = (self.stream.as_mut(), track, self.purpose == Purpose::Idle) else {
            return false;
        };
        let (src, p, start) = (t.source(), t.params(), clock::now());
        let mut first = true;
        while first || clock::now() - start + self.step_cost <= budget {
            first = false;
            let t0 = clock::now();
            let ready = s.prepare_step(&src, count, &p);
            self.step_cost += 0.2 * ((clock::now() - t0) - self.step_cost);
            if ready {
                self.ready = true;
                return true;
            }
        }
        false
    }

    /// Its stream's work done whole now (a start's: none left once it had a few ticks); false: no stream or track.
    fn finish(&mut self, track: Option<&Track>, count: usize) -> bool {
        let (Some(s), Some(t)) = (self.stream.as_mut(), track) else { return false };
        let (src, p) = (t.source(), t.params());
        while !s.prepare_step(&src, count, &p) {}
        true
    }
}

/// What the deck plays out (render): the original (varispeed; at unity the samples themselves) or the stretcher's
/// stream (the key shifted, or MT on off unity), a fade's length crossfaded when it changes. The stream runs behind
/// the original too (the shadow: rendered in step with the deck and dropped), so a tempo moved with MT on, MT switched
/// on or the key shifted is heard from a stream already running, not one warmed up from there (~240 ms at unity).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Voice {
    Original,
    Stream,
    /// going over to the stream (``to_stream``) or back to the original, ``done`` frames of the fade made
    Fading { to_stream: bool, done: usize },
}

/// The deck's transport (set_transport alone changes it): stopped; playing; or playing and silent, halted (the
/// tempo pulled to 0 and faded out, or a record let go held still: heard again, faded in, once the deck moves:
/// render_block). Stopped from either; halted only from playing (a stopped deck has nothing to fade out).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Transport {
    Stopped,
    Playing,
    Halted,
}

/// What holds the deck over its transport (set_hand alone changes it): nothing; the waveform dragged (Scrub: the
/// original at unity under the drag, the tempo's stream resumed after it, Purpose::Resume); the record under a hand
/// (Scratch: the platter, read_at; where the hand has it, Grab). One at a time: a record grabbed during a scrub ends
/// the scrub, a scrub is not begun under a hand.
enum Hand {
    Free,
    Scrub,
    Scratch(Grab),
}

/// The record under a hand: where the hand has it (``target``, input frame), and with the mouse polled
/// (``poller``: CursorPoller) the frame it was grabbed at, the input frames a pixel and the first pixel read.
struct Grab {
    target: f64,
    poller: Option<CursorPoller>,
    frame: f64,
    frames_per_px: f64,
    anchor: Option<f64>,
}

/// The JumpCUE jump armed (arm_jump and disarm_jump set it; render_block moves it on its candidates): from input frame
/// ``start`` to ``dest`` (a candidate taken late: both that much on), ``base`` the destination armed, ``once`` let go
/// after it is taken, ``starts`` the candidate starts in order (empty: ``start`` alone).
struct Jump {
    start: f64,
    dest: f64,
    base: f64,
    once: bool,
    starts: Vec<f64>,
}

/// The loaded track: its samples, how the streams know them (``id``: a load's own track number) and the event
/// detector's results over them, made on a thread of its own when it is loaded (DetectorTable: read by every stream
/// of the deck; dropped with the track, its thread stops).
struct Track {
    pcm: Arc<Pcm>,
    id: SourceId,
    table: DetectorTable,
}

impl Track {
    /// The track as the streams read it.
    fn source(&self) -> Plain<'_> {
        Plain::new(self.pcm.data(), self.pcm.channels, self.id)
    }

    /// A stream call's params: kept streaming (the shadow), the track's table lent.
    fn params(&self) -> Params<'_> {
        let mut p = Params::new();
        p.keep_streaming = true;
        p.table = Some(&self.table);
        p
    }
}

/// The track's end while playing: not rendered yet, rendered (the ring's frame after its last), heard (counted).
#[derive(Clone, Copy, PartialEq, Debug)]
enum End {
    Ahead,
    Rendered(u64),
    Heard,
}

pub struct Engine {
    pub rate: f64,
    pub ch: usize,
    ring: Arc<Ring>,
    pub strip: Arc<StripParams>, // its mixer channel's settings (deck.rs sets them) and meter
    peak: (f32, f64), // the meter's reading held (linear, since when): the strip's peaks taken each tick
    track: Option<Track>,
    pub track_gen: u32,
    loads: u64, // the loads counted: each track's SourceId
    timeline: Timeline,
    pub clicks: Clicks,
    pub tones: Tones,
    platter: Platter,
    scratch_gain: SpeedGain, // the record's level by its speed (a still record is silent)

    // the stretcher (its pitch moved by the key) and the standby's, made with the engine (their FFT plans, the band
    // split's filter, the reading's tables: never made while the deck plays), each always streaming (keep_streaming:
    // what is heard is the deck's choice, Voice); always there (Some): Options for the swaps
    stretch: Option<Box<Stream>>,
    standby: Standby,
    // their profile (op::SET_STRETCH_PROFILE: taken while no track is loaded, so at the engine's start)
    profile: Profile,
    voice: Voice,
    // the stream heard though no longer wanted, at unity (choose_voice): its last block agreed with the original read
    // where its frames are heard from, so the fade to it cancels nothing (stream_agrees)
    stream_agrees: bool,
    stream_held: usize, // the frames it has been heard on so (STREAM_HOLD_SEC at most)
    shadow_out: Vec<f32>, // the shadow's frames, dropped (render_shadow)
    // the last render's frames as heard: (frames, input frame of the first, input frames per output frame); the
    // stretcher's content, not its schedule (append)
    content: Option<(usize, f64, f64)>,
    // a seek while playing (not deferred): crossfaded in by the next block rendered, so the seeks between two
    // blocks are one crossfade, the last (each appended at once, a seek a tick ran the ring over)
    seek_to: Option<f64>,

    pos: f64,
    transport: Transport,
    hand: Hand,
    display: Option<(f64, f64)>,
    mode_speed: bool,
    factor: f64,
    bend: f64, // a jog wheel's pitch bend (deck.rs): the speed times 1 + bend
    master_tempo: bool, // the time stretch on (MT): the pitch kept whatever the tempo
    key_shift: f64,     // semitones, any fraction (KEY_SHIFT_MAX either way): the pitch moved, the tempo kept
    last_step: f64,
    jump: Option<Jump>,
    end: End,

    buffer_ms: f64,
    fade_frames: usize,
    chunk_frames: usize,
    idle_queue_frames: usize,
    scratch_queue_frames: usize,

    // the response measurement: when the command being handled was sent (the GUI's clock), the frame whose hearing
    // answers the last play / pause / seek, and the last time each took to be heard
    pub command_at: f64,
    probe: Option<Probe>,
    pub responses: [f64; 3], // ms, play | pause | seek (Answer)
    pub jumped_count: u64,
    pub finished_count: u64,
    pub render_ms: f64,

    // the buffer monitor: time spent at each level of this engine's buffer while playing
    pub monitor: Monitor,

    // (the tests) every block queued: (ring frame, input frame, step, its music)
    #[cfg(test)]
    pub queued_log: Vec<(u64, f64, f64, Vec<f32>)>,
    /// (the tests') the stream let go at once at unity, not held to agree (the measurement's before)
    #[cfg(test)]
    pub no_hold: bool,
    /// (the tests') each fade's blocks from the stream to the original: the two's correlation in it
    #[cfg(test)]
    pub fade_log: Vec<f64>,
}

impl Engine {
    pub const LATE_JUMP_SEC: f64 = 0.15;
    // below the GUI's meter's lowest segment (-30 dB on a DJM-A9's scale: -42 dBFS)
    pub const PEAK_FLOOR_DBFS: f64 = -45.0;
    // the meter holds a peak this long (the GUI's meter reads at its frame rate, the engine takes peaks each tick)
    const PEAK_HOLD_SEC: f64 = 0.05;
    pub const BUFFER_MS_RANGE: (f64, f64) = (2.0, 500.0);
    const DISPLAY_GAIN: f64 = 0.1;
    const DISPLAY_RESYNC_SEC: f64 = 0.04;
    const STANDBY_BUDGET_SEC: f64 = 0.0015;
    // the standby's work per tick: at most this share of the buffer (a small buffer keeps its ticks short)
    const STANDBY_BUFFER_SHARE: f64 = 0.3;
    // a scrub let go resumes the tempo this far ahead (input at unity): time for its stream to be prepared
    const RESUME_LEAD_SEC: f64 = 0.08;
    // how far before the track's start the playhead may stand (silence there): the widest main view (24 s) still
    // shows the start beside it
    pub const LEAD_IN_SEC: f64 = 12.0;
    // the deck at a place this near another (input frames): the same place (a stream's own tolerance,
    // Stretcher::POSITION_EPS)
    const SAME_PLACE: f64 = 1e-4;

    pub fn new(rate: u32, ch: usize, ring: Arc<Ring>, strip: Arc<StripParams>) -> Engine {
        let r = rate as f64;
        Engine {
            rate: r,
            ch,
            ring,
            strip,
            peak: (0.0, 0.0),
            track: None,
            track_gen: 0,
            loads: 0,
            timeline: Timeline::default(),
            clicks: Clicks::new(r, ch),
            tones: Tones::new(r),
            platter: Platter::new(r),
            scratch_gain: SpeedGain::new(r),
            stretch: Self::new_stretcher(ch, rate, Profile::default()),
            standby: Standby::new(Self::new_stretcher(ch, rate, Profile::default())),
            profile: Profile::default(),
            voice: Voice::Original,
            stream_agrees: false,
            stream_held: 0,
            shadow_out: Vec::with_capacity(4096 * ch),
            content: None,
            seek_to: None,
            pos: 0.0,
            transport: Transport::Stopped,
            hand: Hand::Free,
            display: None,
            mode_speed: true,
            factor: 1.0,
            bend: 0.0,
            master_tempo: false,
            key_shift: 0.0,
            last_step: 1.0,
            jump: None,
            end: End::Ahead,
            buffer_ms: 40.0,
            fade_frames: (rate as usize / 100).max(1), // 10 ms: start, stop, a seek's crossfade
            chunk_frames: 2048,
            idle_queue_frames: (rate as usize / 50).max(1),
            scratch_queue_frames: ((r * 0.02) as usize).max(1), // in the ring; the device's buffer comes after
            command_at: 0.0,
            probe: None,
            responses: [0.0; 3],
            jumped_count: 0,
            finished_count: 0,
            render_ms: 0.0,
            monitor: Monitor::new(r),
            #[cfg(test)]
            queued_log: Vec::new(),
            #[cfg(test)]
            no_hold: false,
            #[cfg(test)]
            fade_log: Vec::new(),
        }
    }

    pub fn ring(&self) -> &Arc<Ring> {
        &self.ring
    }

    // Configuration
    pub fn set_track(&mut self, pcm: Option<Pcm>, generation: u32) {
        self.pause();
        self.track = None; // the last track's table let go (its thread holds the samples while it works)
        let (ch, rate) = (self.ch, self.rate as u32);
        self.loads += 1;
        let id = SourceId::new(self.loads, 0);
        self.track = pcm.filter(|p| check!(p.channels == ch, "a track's block of the deck's channels")).map(|pcm| {
            let pcm = Arc::new(pcm);
            let table = DetectorTable::spawn(pcm.clone(), ch, rate, id.track);
            Track { pcm, id, table }
        });
        self.track_gen = generation;
        self.pos = 0.0;
        self.seek_to = None;
        self.end = End::Ahead;
        self.set_hand(Hand::Free);
        // the record let go with the track, a jog wheel's hand too (grab(false) is not sent: the deck forgets it):
        // the mouse's scratch after it follows at its own delay
        self.platter.delay = Platter::DELAY;
        self.jump = None;
        self.standby.cancel();
        self.clicks.clear_voices();
        for s in [self.stretch.as_mut(), self.standby.stream.as_mut()].into_iter().flatten() {
            s.reset(); // the last track's table let go here (the next call gives the new one)
        }
        self.voice = Voice::Original;
        // the key shift kept: the next track at the same shift (the GUI keeps it in no file: 0 at each start)
    }

    pub fn set_mode_speed(&mut self, speed: bool) {
        self.mode_speed = speed;
    }

    /// The time stretch (MT) on or off: from the original, the stream already running beside it (the shadow) is
    /// crossfaded to at the next block, its pitch moved in place (the frames it made ahead at the one before heard
    /// first: keyshift.rs Pitched).
    pub fn set_timestretch(&mut self, on: bool) {
        self.master_tempo = on;
    }

    /// The key shifted by ``semitones``, any fraction (within KEY_SHIFT_MAX either way): the pitch moved by the time
    /// stretch, the tempo as it is; MT off, the pitch the tempo's moved by it. Moved in place on the stream (heard or
    /// the shadow): the frames it made ahead at the old key heard first (the stretcher's look-ahead), the new key from
    /// the first frame made for it, so the beat never moves (keyshift.rs Pitched). Back at 0 with MT off the stream
    /// heard fades back to the original in step at once.
    pub fn set_key_shift(&mut self, semitones: f64) {
        if !semitones.is_finite() {
            return;
        }
        let max = KEY_SHIFT_MAX as f64;
        self.key_shift = semitones.clamp(-max, max);
    }

    pub fn key_shift(&self) -> f64 {
        self.key_shift
    }

    /// The transport changed (its one place): halted only from playing; the same state again is nothing.
    fn set_transport(&mut self, to: Transport) {
        if to == Transport::Halted && self.transport == Transport::Stopped {
            check!(false, "a stopped deck is not halted");
            return;
        }
        self.transport = to;
    }

    /// What holds the deck changed (its one place): a scrub is not begun under a hand.
    fn set_hand(&mut self, to: Hand) {
        if matches!(to, Hand::Scrub) && matches!(self.hand, Hand::Scratch(_)) {
            return;
        }
        self.hand = to;
    }

    /// Playing (halted too: playing and silent).
    pub fn playing(&self) -> bool {
        self.transport != Transport::Stopped
    }

    /// Playing and silent (Transport::Halted).
    fn halted(&self) -> bool {
        self.transport == Transport::Halted
    }

    /// The waveform dragged (Hand::Scrub).
    fn scrubbing(&self) -> bool {
        matches!(self.hand, Hand::Scrub)
    }

    /// The record under a hand (Hand::Scratch).
    pub fn scratching(&self) -> bool {
        matches!(self.hand, Hand::Scratch(_))
    }

    /// Whether the stream is what is heard (or being faded to).
    #[cfg(test)]
    pub fn stream_heard(&self) -> bool {
        !matches!(self.voice, Voice::Original | Voice::Fading { to_stream: false, .. })
    }

    /// A stretcher made with the deck (never while it plays: tens of ms of work in one block), its stream kept going
    /// at unity: the original is what is heard there, the stream read beside it, in step to take over.
    fn new_stretcher(ch: usize, rate: u32, profile: Profile) -> Option<Box<Stream>> {
        let mut setup = Setup::new(ch, rate);
        setup.profile = profile;
        Stream::new(&setup).map(Box::new)
    }

    /// The time stretch's profile (Hq: attacks restored over 20 ms, ~100 ms of look-ahead; Ll: 10 ms, ~74 ms; Xll:
    /// their phases reset, ~24 ms): both stretchers made again at it while no track is loaded (the engine's start:
    /// the client sends its settings before the track), else left for the next start. Returns whether the
    /// stretchers are at ``profile`` now.
    pub fn set_stretch_profile(&mut self, profile: Profile) -> bool {
        if profile == self.profile {
            return true;
        }
        if self.track.is_some() {
            return false;
        }
        self.profile = profile;
        self.stretch = Self::new_stretcher(self.ch, self.rate as u32, profile);
        self.standby = Standby::new(Self::new_stretcher(self.ch, self.rate as u32, profile));
        true
    }

    /// The profile the stretchers were made at.
    pub fn stretch_profile(&self) -> Profile {
        self.profile
    }

    /// ``s``'s frames of ``track`` at ``at`` into ``out`` (n_out at most, as many as it gives).
    fn render_into(s: &mut Stream, track: &Track, ch: usize, at: Place, n_out: usize, out: &mut Vec<f32>) -> Rendered {
        out.clear();
        out.resize(n_out * ch, 0.0);
        let r = s.render(&track.source(), at, &track.params(), out);
        out.truncate(r.frames * ch);
        r
    }

    /// Whether the time stretch or the key shift asks for the stream off unity (MT on or a key; MT off and key 0 the
    /// stream is only the shadow, which keeps in step for the next switch).
    fn stretching(&self) -> bool {
        self.master_tempo || self.key_shift != 0.0
    }

    /// The pitch ratio played at ``step`` (input frames per output frame): the key's, times the speed's with MT off
    /// (MT off and the key at 0: the original's, the speed's). Every stream plays at it, the shadow too, moved in
    /// place (keyshift.rs Pitched: what it made ahead at the one before heard first).
    fn pitch_at(&self, step: f64) -> f64 {
        let key = key_ratio(self.key_shift);
        if self.master_tempo || !(step > 0.0) { key } else { key * step }
    }

    /// Whether ``step`` is played through the stretcher's stream (off unity in tempo or in pitch).
    fn off_unity(&self, step: f64) -> bool {
        (step - 1.0).abs() > 1e-8 || (self.pitch_at(step) - 1.0).abs() > 1e-8
    }

    /// The standby's stream made the one playing (and the one playing the standby's), the standby let go.
    fn take_standby(&mut self) {
        std::mem::swap(&mut self.stretch, &mut self.standby.stream);
        self.standby.cancel();
    }

    pub fn set_buffer_ms(&mut self, ms: f64) {
        let (lo, hi) = Self::BUFFER_MS_RANGE;
        let ms = ms.clamp(lo, hi);
        let shrunk = ms < self.buffer_ms;
        self.buffer_ms = ms;
        // smaller: what is queued beyond it dropped at once (as a pause and play at the frame heard)
        if shrunk && self.playing() && !self.scratching() {
            self.pause();
            self.play();
        }
    }

    /// The buffer is small enough to need a tick every 1 ms (main.rs).
    pub fn small_buffer(&self) -> bool {
        self.buffer_ms < 10.0
    }

    /// The buffer kept: what the device takes at once (its period) and the setting on top of it, so after each
    /// of its reads the setting's worth is still queued: the engine may be that late to top it up (a buffer of
    /// the setting alone left only setting - period, 2 ms of 5 ms beside a 3 ms period: a thread woken late under
    /// load let the device read an empty ring).
    pub fn buffer_frames(&self) -> usize {
        let asked = (self.rate * self.buffer_ms / 1000.0).round() as usize;
        asked + self.ring.port.max_frames.load(std::sync::atomic::Ordering::Relaxed) as usize
    }

    pub fn set_factor(&mut self, f: f64) {
        self.factor = if f.is_finite() { f.clamp(0.0, 4.0) } else { 1.0 };
    }

    /// The deck's tempo (deck.rs): 1 exactly plays the original as it is (the mode "none"), else at the speed.
    pub fn set_tempo(&mut self, f: f64) {
        self.set_factor(f);
        self.mode_speed = (self.factor - 1.0).abs() > 1e-9;
    }

    /// The deck's tempo (the speed it plays at, the bend and unity overrides aside).
    pub fn factor(&self) -> f64 {
        if self.mode_speed { self.factor } else { 1.0 }
    }

    pub fn set_bend(&mut self, bend: f64) {
        self.bend = bend;
    }

    /// The track's frames (none loaded: 0).
    pub fn len_frames(&self) -> usize {
        self.track.as_ref().map_or(0, |t| t.pcm.frames)
    }

    /// ``frame`` where the playhead may stand: from LEAD_IN_SEC before the track's start (silence) to its end.
    fn bounded(&self, frame: f64) -> f64 {
        if self.len_frames() == 0 { 0.0 } else { frame.clamp(-Self::LEAD_IN_SEC * self.rate, self.len_frames() as f64) }
    }

    /// ``frame`` where the record under the hand may be: as bounded, before the track's last frame.
    fn bounded_scratch(&self, frame: f64) -> f64 {
        self.bounded(frame).min(self.len_frames().saturating_sub(1) as f64)
    }

    /// bounded_scratch's range (lowest, highest).
    fn scratch_bounds(&self) -> (f64, f64) {
        if self.len_frames() == 0 { (0.0, 0.0) } else { (-Self::LEAD_IN_SEC * self.rate, (self.len_frames() - 1) as f64) }
    }

    pub fn has_track(&self) -> bool {
        self.track.is_some()
    }

    /// The JumpCUE jump armed: its destination (input frame).
    pub fn jump_armed(&self) -> Option<f64> {
        self.jump.as_ref().map(|j| j.base)
    }


    /// Scrubbing (the overview dragged): the playhead follows the drag, each position a seek. The time stretch
    /// plays the original at unity meanwhile (a new stream per position, ~10 ms of work each, would not keep up
    /// with the drag). Released, the original plays on at unity for RESUME_LEAD_SEC while the tempo's stream is
    /// prepared from there (a little each tick), and takes over at that very frame, crossfaded: the tempo comes
    /// at once, without ~10 ms of work in one tick (a small buffer runs dry) or a warm-up at unity catching up
    /// with the tempo over a few hundred ms (a tempo change's gentle path).
    pub fn set_scrubbing(&mut self, on: bool) {
        let released = self.scrubbing() && !on;
        if released && self.playing() && let Some(target) = self.seek_to.take() {
            self.crossfade_to(target); // the scrub's last seek in now: the resume below starts from it
        }
        self.set_hand(if on { Hand::Scrub } else { Hand::Free });
        if self.standby.resuming() {
            self.standby.cancel();
        }
        if on {
            self.clicks.clear_voices();
        }
        let tempo = self.factor();
        if released && self.stretching() && self.playing() && !self.scratching() && self.track.is_some()
            && tempo > 0.0 && self.off_unity(tempo) && self.pos < self.len_frames() as f64
        {
            self.standby.cancel();
            let target = self.pos + Self::RESUME_LEAD_SEC * self.rate;
            if target < self.len_frames() as f64 {
                self.prepare_standby(Purpose::Resume { at: target }, tempo);
            } else {
                self.crossfade_to(self.pos);
            }
        }
    }

    /// Grab (true) or release the record. ``frames_per_px``: input frames the record moves per pixel of the
    /// drag (0: the GUI's mouse events are followed, scratch_to).
    pub fn set_scratching(&mut self, on: bool, frames_per_px: f64) {
        if on == self.scratching() {
            return;
        }
        if on {
            if self.playing() {
                // a seek still being prepared too: the record grabbed where it was sent (its standby let go)
                let sought = self.seek_to.take().or(self.standby.pending_seek());
                if self.standby.pending_seek().is_some() {
                    self.standby.cancel();
                }
                self.queue_for_fade();
                let heard = self.playhead_frame();
                self.ring.flush();
                self.pos = self.bounded(sought.unwrap_or(heard));
            }
            let poller = if frames_per_px > 0.0 { CursorPoller::start() } else { None };
            let frames_per_px = if poller.is_some() { frames_per_px } else { 0.0 };
            self.platter.reset(self.pos, clock::now(), frames_per_px);
            self.set_hand(Hand::Scratch(Grab { target: self.pos, poller, frame: self.pos, frames_per_px, anchor: None }));
            self.scratch_gain.reset();
            self.end = End::Ahead;
            self.clicks.clear_voices();
            return;
        }
        self.drain_poller();
        self.pos = self.scratch_target();
        self.set_hand(Hand::Free);
        if self.playing() && self.scratch_gain.level() < 0.5 {
            self.set_transport(Transport::Halted); // let go of a record held (near) still: playing fades in (render_block)
        }
    }

    /// A jog wheel grabbed (true) or let go: scratching that follows scratch_to, the platter ``delay`` late.
    pub fn grab(&mut self, on: bool, delay: f64) {
        self.set_scratching(on, 0.0);
        self.platter.delay = if on { delay } else { Platter::DELAY };
    }

    /// The record held still where it is (a jog wheel stopped under the hand): no carrying on.
    pub fn scratch_rest(&mut self, at: f64) {
        if let Hand::Scratch(g) = &self.hand && g.poller.is_none() {
            self.platter.set_target(g.target, at, true);
        }
    }

    /// Where the hand has the record (not scratching: where the deck is).
    pub fn scratch_target(&self) -> f64 {
        match &self.hand {
            Hand::Scratch(g) => g.target,
            _ => self.pos,
        }
    }

    #[cfg(test)]
    pub fn platter_delay(&self) -> f64 {
        self.platter.delay
    }

    pub fn scratch_to(&mut self, frame: f64, at: f64) {
        if !frame.is_finite() {
            return;
        }
        let target = self.bounded_scratch(frame);
        if let Hand::Scratch(g) = &mut self.hand && g.poller.is_none() {
            g.target = target;
            self.platter.set_target(target, at, false);
        }
    }

    fn drain_poller(&mut self) {
        let (lo, hi) = self.scratch_bounds();
        let Hand::Scratch(g) = &mut self.hand else { return };
        let Some(poller) = &g.poller else { return };
        for (at, x, rest) in poller.drain() {
            let anchor = *g.anchor.get_or_insert(x);
            g.target = (g.frame - (x - anchor) * g.frames_per_px).clamp(lo, hi);
            self.platter.set_target(g.target, at, rest);
        }
    }

    fn render_scratch(&mut self, n: usize) {
        self.drain_poller();
        let start = self.platter.position;
        let queued = self.ring.written() as f64 - self.ring.heard(clock::now());
        let heard_at = clock::now() + queued.max(0.0) / self.rate;
        let positions = self.platter.positions(n, heard_at);
        let mut out = match &self.track {
            Some(t) => {
                let mut out = vec![0.0; positions.len() * self.ch];
                dsp::read_at(&t.source(), &positions, Some(start), &mut out);
                out
            }
            None => vec![0.0; n * self.ch],
        };
        for (f, p) in positions.iter().enumerate() {
            if *p < 0.0 {
                out[f * self.ch..(f + 1) * self.ch].fill(0.0); // before the track's start: silence
            }
        }
        self.scratch_gain.apply(&mut out, self.ch, &positions, start);
        let step = (self.platter.position - start) / n.max(1) as f64;
        self.append(out, start, step, Some(true));
    }

    fn step(&self) -> f64 {
        if self.stretching() && (self.scrubbing() || self.standby.resuming()) {
            return 1.0;
        }
        let tempo = self.factor();
        if self.bend != 0.0 { tempo * (1.0 + self.bend) } else { tempo }
    }

    // Transport (input frames)
    pub fn at_end(&self) -> bool {
        self.track.is_none() || self.pos >= self.len_frames() as f64
    }

    pub fn play(&mut self) -> bool {
        if self.playing() {
            return true;
        }
        if self.scratching() {
            self.set_transport(Transport::Playing);
            return true;
        }
        if self.track.is_none() || self.pos >= self.len_frames() as f64 {
            return false;
        }
        self.take_start_standby();
        // the voice the tempo and the key ask for at once (a start fades in itself): the stream from the start's
        // standby, or begun here; the original with its shadow
        let step = self.step();
        self.voice = if self.stream_wanted(step) { Voice::Stream } else { Voice::Original };
        self.timeline.hold_until(self.ring.written(), self.pos);
        self.set_transport(if self.step() <= 0.0 { Transport::Halted } else { Transport::Playing });
        self.monitor.observe(None, 0.0);
        self.probe = Some(Probe { frame: self.ring.written(), sent_at: self.command_at, answers: Answer::Play });
        self.end = End::Ahead;
        self.play_on(self.fade_frames, None, Some(Fade::In));
        if self.pos < self.len_frames() as f64 {
            self.render_block(self.chunk_frames.min(self.ring.free() as usize));
        }
        true
    }

    /// Stops at the frame being heard now; what is queued after it is dropped (faded out in a few ms).
    pub fn pause(&mut self) {
        if !self.playing() {
            return;
        }
        if self.scratching() {
            self.set_transport(Transport::Stopped);
            return;
        }
        // a seek not rendered yet (or one the standby stretcher is still preparing): the deck stops where it was sent
        let sought = self.seek_to.take().or(self.standby.pending_seek());
        self.queue_for_fade();
        let heard = self.playhead_frame();
        self.set_transport(Transport::Stopped);
        self.monitor.observe(None, 0.0);
        self.standby.cancel();
        // silent once the frame being read now and its fade have been heard (or what was queued, when less)
        let silent_at = (self.ring.read_index() + self.fade_frames as u64).min(self.ring.written());
        self.probe = Some(Probe { frame: silent_at, sent_at: self.command_at, answers: Answer::Pause });
        self.ring.flush();
        self.clicks.clear_voices();
        self.pos = self.bounded(sought.unwrap_or(heard));
    }

    /// Before a flush (pause, the record grabbed): a fade's worth and more queued past the frame being read, so
    /// the callback's fade-out runs whole (a small buffer the device has just read holds a few frames only: the
    /// fade cut short clicks).
    fn queue_for_fade(&mut self) {
        let queued = self.ring.written().saturating_sub(self.ring.read_index());
        let want = 2 * self.fade_frames as u64;
        if self.playing() && self.track.is_some() && self.pos < self.len_frames() as f64 && queued < want {
            self.render_block(((want - queued) as usize).min(self.ring.free() as usize));
        }
    }

    pub fn stop(&mut self) {
        self.pause();
        self.seek(0.0);
    }

    /// The playhead to input ``frame``: before the track's start (LEAD_IN_SEC at most) it plays silence up to it.
    pub fn seek(&mut self, frame: f64) {
        if !frame.is_finite() {
            return;
        }
        if self.standby.resuming() {
            self.standby.cancel();
        }
        let target = self.bounded(frame);
        if self.scratching() {
            // the record under the hand put there (the platter starts from it; nothing rendered past the scratch)
            let target = self.bounded_scratch(target);
            if let Hand::Scratch(g) = &mut self.hand {
                (g.target, g.frame, g.anchor) = (target, target, None);
                self.platter.reset(target, clock::now(), g.frames_per_px);
            }
            return;
        }
        self.end = End::Ahead;
        self.seek_to = None;
        if self.playing() && self.track.is_some() && self.can_defer() {
            self.prepare_standby(Purpose::Seek { target, sent_at: self.command_at }, self.step());
        } else if self.playing() && self.track.is_some() {
            self.standby.cancel();
            self.probe = Some(Probe { frame: self.ring.written(), sent_at: self.command_at, answers: Answer::Seek });
            self.seek_to = Some(target); // render_block
        } else {
            self.pos = target;
            self.timeline.hold_silence_at(target);
        }
    }

    /// Jumps from ``start`` to ``dest`` (input frames) whenever playback reaches it, or only the next time
    /// (``once``); with ``starts`` (candidate points) at the first the render head has not passed yet.
    pub fn arm_jump(&mut self, start: Option<f64>, dest: f64, once: bool, starts: Vec<f64>) {
        if !dest.is_finite() || (start.is_none() && starts.is_empty()) {
            self.disarm_jump();
            return;
        }
        let mut starts = starts;
        starts.sort_by(f64::total_cmp);
        let Some(first) = starts.first().copied().or(start) else { return };
        self.jump = Some(Jump { start: first, dest, base: dest, once, starts });
        if self.can_defer() && self.standby.pending_seek().is_none() {
            self.prepare_standby(Purpose::Jump { dest }, self.step());
        }
    }

    pub fn disarm_jump(&mut self) {
        self.jump = None;
        if matches!(self.standby.purpose, Purpose::Jump { .. }) {
            self.standby.cancel();
        }
    }

    // The standby stretcher
    /// A seek or a jump goes through the standby stretcher (prepared ahead, then crossfaded): playing off unity
    /// with the stretcher, the hand off the record, no scrub resuming.
    fn can_defer(&self) -> bool {
        let step = self.step();
        self.stretching()
            && self.playing()
            && !self.scratching()
            && !self.scrubbing()
            && !self.standby.resuming()
            && self.track.is_some()
            && step > 0.0
            && self.off_unity(step)
    }

    /// The standby prepared for ``want`` at ``step``, at the pitch asked.
    fn prepare_standby(&mut self, want: Purpose, step: f64) {
        let (pitch, len) = (self.pitch_at(step), self.len_frames() as f64);
        self.standby.prepare(self.track.as_ref(), want, (step, pitch), len);
    }

    /// The standby's work this tick (as much as STANDBY_BUDGET_SEC allows, so it is ready sooner than with a step a
    /// tick, the tick short next to the buffer): true once it is ready.
    fn standby_ready(&mut self) -> bool {
        let budget = Self::STANDBY_BUDGET_SEC.min(self.buffer_ms / 1000.0 * Self::STANDBY_BUFFER_SHARE);
        self.standby.work(self.track.as_ref(), budget, self.fade_frames)
    }

    /// Stopped off unity with the time stretch: the stream from where play would start, prepared a little each
    /// tick (Purpose::Start); else none wanted.
    fn keep_start_standby(&mut self) {
        let step = self.step();
        let wanted = self.stretching() && !self.playing() && !self.scratching() && !self.scrubbing()
            && self.track.is_some() && self.pos < self.len_frames() as f64 && step > 0.0 && self.off_unity(step);
        let prepared_at = match self.standby.purpose {
            Purpose::Start { step, .. } => Some(step),
            _ => None,
        };
        if !wanted {
            if prepared_at.is_some() {
                self.standby.cancel();
            }
            return;
        }
        if prepared_at.is_some_and(|s| s != step) {
            self.standby.cancel(); // the tempo moved: prepared again at the new one
        }
        if matches!(self.standby.purpose, Purpose::Idle | Purpose::Start { .. }) {
            self.prepare_standby(Purpose::Start { at: self.pos, step }, step);
        }
    }

    /// play(): the stream prepared here while stopped taken (the rest of its work done now: none once it had a
    /// few ticks), so the start renders on in sequence instead of restarting the stream.
    fn take_start_standby(&mut self) {
        let here = self.pos.clamp(0.0, self.len_frames() as f64);
        let Purpose::Start { at, step } = self.standby.purpose else { return };
        if at.clamp(0.0, self.len_frames() as f64) != here || self.step() != step {
            self.standby.cancel();
            return;
        }
        if self.standby.finish(self.track.as_ref(), self.fade_frames) {
            self.take_standby();
        }
    }

    /// The scrub's resume point reached (render head at ``target``): the original's tail at unity crossfaded
    /// into the stream prepared there at the tempo (the same frames: no jump).
    fn resume_switch(&mut self, target: f64) {
        let tail = self.render(self.pos, self.fade_frames, Some(1.0)).0;
        self.take_standby();
        self.voice = Voice::Stream; // the crossfade here (its stream prepared at the target, in step)
        self.crossfade_from(tail, target);
    }

    /// The seek or the jump the standby was prepared for (at ``target``) taken: the current stream's tail
    /// crossfaded into it.
    fn switch_to_standby(&mut self, target: f64) {
        if let Purpose::Seek { sent_at, .. } = self.standby.purpose {
            self.probe = Some(Probe { frame: self.ring.written(), sent_at, answers: Answer::Seek });
        }
        let tail = self.tail();
        self.take_standby();
        self.crossfade_from(tail, target);
    }

    /// A fade's length from where the deck is (none at the track's end): what a crossfade fades out.
    fn tail(&mut self) -> Vec<f32> {
        if self.pos < self.len_frames() as f64 { self.render(self.pos, self.fade_frames, None).0 } else { vec![] }
    }

    /// ``tail`` faded out under a fade's length from ``target`` faded in, queued: the deck goes on after it.
    fn crossfade_from(&mut self, tail: Vec<f32>, target: f64) {
        let (head, step, after) = self.render(target, self.fade_frames, None);
        let mix = self.crossfade(head, tail);
        self.append(mix, target, step, None);
        self.pos = after;
    }

    /// ``head`` faded in over ``tail`` faded out.
    fn crossfade(&self, mut head: Vec<f32>, mut tail: Vec<f32>) -> Vec<f32> {
        let ch = self.ch;
        dsp::fade(&mut head, ch, self.fade_frames, true);
        let t = (head.len() / ch).min(tail.len() / ch);
        tail.truncate(t * ch);
        dsp::fade(&mut tail, ch, self.fade_frames, false);
        for (h, v) in head.iter_mut().zip(tail.iter()) {
            *h += v;
        }
        head
    }

    // What is being heard
    /// The input frame being heard (paused: where the deck stands; scratching: where the hand is).
    pub fn playhead_frame(&self) -> f64 {
        if self.scratching() {
            return self.scratch_target();
        }
        if !self.playing() {
            return self.pos;
        }
        let out_frame = self.ring.heard(clock::now());
        match self.timeline.segment_at(out_frame) {
            None => self.timeline.first().map(|s| s.in_start).unwrap_or(self.pos),
            Some(s) if s.step == 0.0 => s.in_start,
            Some(s) => s.in_start + (out_frame - s.out_start as f64).min(s.frames as f64) * s.step,
        }
    }

    /// (The tests) the input frame the timeline has at the ring frame the device read last: playhead_frame without
    /// the clock (a busy test machine moves that reading within a block).
    #[cfg(test)]
    pub fn frame_read_last(&self) -> f64 {
        let out_frame = self.ring.read_index() as f64;
        match self.timeline.segment_at(out_frame) {
            None => self.timeline.first().map(|s| s.in_start).unwrap_or(self.pos),
            Some(s) if s.step == 0.0 => s.in_start,
            Some(s) => s.in_start + (out_frame - s.out_start as f64).min(s.frames as f64) * s.step,
        }
    }

    /// playhead_frame for drawing: while the deck plays steadily it runs on its own clock at the speed being
    /// heard, nudged toward the reading (the device's queue drains in whole periods). (frame, frames per s.)
    pub fn display_frame(&mut self, now: f64) -> (f64, f64) {
        let raw = self.playhead_frame();
        let seg = if self.playing() && !(self.scratching() || self.scrubbing()) {
            self.timeline.segment_at(self.ring.heard(now)).copied()
        } else {
            None
        };
        let Some(seg) = seg.filter(|s| s.step > 0.0) else {
            self.display = None;
            return (raw, 0.0);
        };
        let Some((mut frame, at)) = self.display else {
            self.display = Some((raw, now));
            return (raw, seg.step * self.rate);
        };
        frame += (now - at) * seg.step * self.rate;
        let error = raw - frame;
        if error.abs() > Self::DISPLAY_RESYNC_SEC * self.rate * seg.step.max(1.0) {
            frame = raw;
        } else {
            frame += Self::DISPLAY_GAIN * error;
        }
        self.display = Some((frame, now));
        (frame, seg.step * self.rate)
    }

    /// The channel's meter (before the fader, after trim and EQ: the mixer's) as dBFS, held PEAK_HOLD_SEC.
    pub fn heard_peak_dbfs(&self) -> f64 {
        let p = self.peak.0 as f64;
        if p > 0.0 { (20.0 * p.log10()).clamp(Self::PEAK_FLOOR_DBFS, 0.0) } else { Self::PEAK_FLOOR_DBFS }
    }

    /// Each tick: the strip's peaks since the last into the meter's reading.
    pub fn take_peak(&mut self) {
        let p = self.strip.take_peak();
        let now = clock::now();
        if p >= self.peak.0 || now - self.peak.1 > Self::PEAK_HOLD_SEC {
            self.peak = (p, now);
        }
    }

    // Rendering
    /// (output, input frames per output frame, input position after it) of up to ``n_out`` frames from
    /// ``pos`` at ``step`` (the deck's speed by default); the advance is the renderer's own.
    fn render(&mut self, pos: f64, n_out: usize, step: Option<f64>) -> (Vec<f32>, f64, f64) {
        let step = step.unwrap_or_else(|| self.step());
        self.content = None;
        if self.track.is_none() {
            return (vec![], step, pos);
        }
        // (Power of 10 rule 5) a place and a step that are numbers (a NaN come this far: silence, the place kept)
        if !check!(pos.is_finite() && step.is_finite(), "a render's place and step are numbers") {
            return (vec![0.0; n_out * self.ch], 0.0, if self.pos.is_finite() { self.pos } else { 0.0 });
        }
        if step <= 0.0 {
            return (vec![0.0; n_out * self.ch], 0.0, pos);
        }
        if pos < 0.0 {
            // before the track's start: silence at the deck's speed, then the track from its first frame (the
            // renderers never read before it: a stream prepared for a place before the start is prepared at 0)
            let before = (-pos / step).ceil() as usize;
            if before >= n_out {
                return (vec![0.0; n_out * self.ch], step, (pos + step * n_out as f64).min(0.0));
            }
            let (music, _, after) = self.render(0.0, n_out - before, Some(step));
            self.content = None;
            let mut out = vec![0.0; before * self.ch];
            out.extend_from_slice(&music);
            let n = out.len() / self.ch;
            return (out, (after - pos) / n as f64, after);
        }
        let t0 = clock::now();
        let wanted = self.stream_wanted(step);
        self.choose_voice(pos, step, wanted);
        let mut out = Vec::new();
        let (after, heard) = match self.voice {
            Voice::Original => {
                self.render_original(pos, step, n_out, &mut out);
                self.render_shadow(pos, step, out.len() / self.ch);
                (None, None)
            }
            Voice::Stream => {
                let r = self.render_stream(pos, step, n_out, &mut out);
                self.stream_held = if wanted { 0 } else { self.stream_held + out.len() / self.ch };
                self.stream_agrees = !wanted && (self.stream_agrees_with_original(&out, r.1)
                    || self.stream_held as f64 >= Self::STREAM_HOLD_SEC * self.rate);
                r
            }
            Voice::Fading { to_stream, done } => self.render_fading(pos, step, n_out, (to_stream, done), &mut out),
        };
        self.render_ms += (clock::now() - t0) * 1000.0;
        let n = out.len() / self.ch;
        // where its frames are heard from (the stretcher's content: after a tempo change its frames made at the old
        // one put it behind or ahead of the tempos asked, a delay kept): the timeline's
        if let Some((c0, c1)) = heard.filter(|(c0, c1)| n > 0 && c0.is_finite() && c1.is_finite()) {
            self.content = Some((n, c0, (c1 - c0) / n as f64));
        }
        match after {
            Some(a) if n > 0 => (out, (a - pos) / n as f64, a),
            // nothing made within a few frames of the track's end: its end (a key shift's stretcher may have read its
            // source out a fraction of a frame before it: the deck then played nothing on, never at its end)
            _ if n == 0 && n_out > 0 && self.len_frames() as f64 - pos <= 16.0 * step.max(1.0) => (out, step, self.len_frames() as f64),
            _ => (out, step, pos + step * n as f64),
        }
    }

    /// Whether the stream is to be heard at ``step``: the time stretch or the key off unity, no unity held (a scrub,
    /// its resume: the original at its pitch).
    fn stream_wanted(&self, step: f64) -> bool {
        self.stretching() && !(self.scrubbing() || self.standby.resuming()) && step > 0.0 && self.off_unity(step)
    }

    /// The stream (the stretcher) at input ``pos``, where the deck is (``step``'s tolerance): read on in sequence.
    fn stream_in_step(&self, pos: f64, step: f64) -> bool {
        self.stretch.as_ref().and_then(|s| s.position())
            .is_some_and(|e| (e - pos).abs() <= Self::SAME_PLACE * step.max(1.0))
    }

    /// The voice of the render at ``pos`` (``wanted``: the stream's, stream_wanted): a change crossfaded where the
    /// stream is in step with the deck (the shadow, or what was heard); where it is not, the original at once, or
    /// the stream taken over from what plays (a warm-up and its own crossfade: Stream::follow).
    fn choose_voice(&mut self, pos: f64, step: f64, wanted: bool) {
        let in_step = self.stream_in_step(pos, step);
        let fade = self.fade_frames;
        self.voice = match self.voice {
            Voice::Original if wanted => {
                if in_step {
                    Voice::Fading { to_stream: true, done: 0 }
                } else {
                    self.follow_stream(pos);
                    Voice::Stream
                }
            }
            // at unity the stream is heard on until it agrees with the original (its frames made at the tempo before,
            // or a key, are out of phase with it: crossfaded, the two cancel, a dip heard as a click on a tempo
            // RESET); the stretcher's frames at unity take the original's phases at the next attack
            Voice::Stream if !wanted && in_step && self.hold_stream(step) && !self.stream_agrees => Voice::Stream,
            Voice::Stream if !wanted => if in_step { Voice::Fading { to_stream: false, done: 0 } } else { Voice::Original },
            Voice::Fading { to_stream, done } if to_stream != wanted && in_step => {
                Voice::Fading { to_stream: wanted, done: fade.saturating_sub(done) }
            }
            Voice::Fading { .. } if !in_step => {
                if wanted {
                    self.follow_stream(pos);
                    Voice::Stream
                } else {
                    Voice::Original
                }
            }
            v => v,
        };
    }

    /// The longest the stream no longer wanted is heard on waiting to agree with the original (a held tone, without
    /// an attack to take the original's phases at, then faded as it is). Measured on six library tracks, a RESET from
    /// 0.94 and 1.06 at two places each: agreeing (r 0.92 - 1.00) after 30 - 1220 ms, one track's held part 2.8 - 3.2 s;
    /// faded at once the two were r -0.47 - 0.74, the fade's middle 0.6 - 5.8 dB down.
    pub(crate) const STREAM_HOLD_SEC: f64 = 5.0;

    /// Whether the stream no longer wanted at ``step`` is heard on until it agrees with the original (choose_voice):
    /// at unity in tempo and pitch, not under a hand (a scrub plays the original under the drag, its resume too).
    fn hold_stream(&self, step: f64) -> bool {
        #[cfg(test)]
        if self.no_hold {
            return false;
        }
        !(self.scrubbing() || self.standby.resuming()) && step > 0.0 && !self.off_unity(step)
    }

    /// Whether the stream's block ``out`` agrees with the original read where its frames are heard from (``heard``):
    /// correlated at AGREE or more (a crossfade between the two then dips 0.2 dB at most), or both silent.
    fn stream_agrees_with_original(&self, out: &[f32], heard: Option<(f64, f64)>) -> bool {
        const AGREE: f64 = 0.9;
        const SILENT: f64 = 1e-10; // a frame's mean square: -100 dBFS
        let n = out.len() / self.ch;
        let Some((c0, c1)) = heard.filter(|(c0, c1)| n > 0 && c0.is_finite() && c1.is_finite() && *c0 >= 0.0 && c1 > c0)
        else { return true };
        let mut orig = Vec::new();
        self.render_original(c0, (c1 - c0) / n as f64, n, &mut orig);
        orig.resize(n * self.ch, 0.0);
        let (mut so, mut ss, mut oo) = (0f64, 0f64, 0f64);
        for (&a, &b) in out.iter().zip(&orig) {
            so += a as f64 * b as f64;
            ss += a as f64 * a as f64;
            oo += b as f64 * b as f64;
        }
        let frames = (n * self.ch) as f64;
        (ss / frames < SILENT && oo / frames < SILENT) || so >= AGREE * (ss * oo).sqrt()
    }

    /// The stream taken over from the original at ``pos`` (not in step there): its warm-up reads the original at
    /// unity and crossfades in (no stream started whole in one block).
    fn follow_stream(&mut self, pos: f64) {
        if let (Some(s), Some(t)) = (self.stretch.as_mut(), self.track.as_ref()) {
            s.reset();
            s.follow(&t.source(), pos.max(0.0), &t.params());
        }
    }

    /// The original from ``pos`` at ``step``: varispeed; at unity the samples themselves from the frame nearest (a
    /// place between frames, left by a tempo or a stream, never read interpolated: half a frame's interpolation
    /// dulls the highs), as the stretcher's own unity reads them.
    fn render_original(&self, pos: f64, step: f64, n_out: usize, out: &mut Vec<f32>) {
        let Some(t) = self.track.as_ref() else { return };
        if (step - 1.0).abs() > 1e-8 {
            out.clear();
            out.resize(n_out * self.ch, 0.0);
            let m = dsp::varispeed(&t.source(), pos, step, out);
            out.truncate(m * self.ch);
            return;
        }
        out.clear();
        let start = ((pos + 0.5).floor().max(0.0) as usize).min(self.len_frames());
        let n = n_out.min(self.len_frames() - start);
        out.extend_from_slice(&t.pcm.data()[start * self.ch..(start + n) * self.ch]);
    }

    /// The stream from ``pos`` at ``step``, the pitch the key's (and the speed's with MT off; the original's at a
    /// unity held): (its input position after, where its frames are heard from).
    fn render_stream(&mut self, pos: f64, step: f64, n_out: usize, out: &mut Vec<f32>)
                     -> (Option<f64>, Option<(f64, f64)>) {
        let pitch = if self.scrubbing() || self.standby.resuming() { 1.0 } else { self.pitch_at(step) };
        let (Some(s), Some(t)) = (self.stretch.as_mut(), self.track.as_ref()) else { return (None, None) };
        let r = Self::render_into(s, t, self.ch, Place::new(pos, step, pitch), n_out, out);
        (s.position(), r.content)
    }

    /// The shadow (Voice): the original heard, the stream rendered beside it and dropped, ``n`` frames from ``pos``
    /// at ``step``, at the pitch asked (MT off with the key at 0: the original's, its stretcher then at unity), so
    /// begun anywhere it warms up in step at once (the original read at unity, never a whole start in one block).
    fn render_shadow(&mut self, pos: f64, step: f64, n: usize) {
        if n == 0 || pos < 0.0 {
            return;
        }
        let pitch = self.pitch_at(step);
        let (Some(s), Some(t)) = (self.stretch.as_mut(), self.track.as_ref()) else { return };
        Self::render_into(s, t, self.ch, Place::new(pos, step, pitch), n, &mut self.shadow_out);
    }

    /// A fade between the original and the stream (``to_stream``, ``done`` frames of it made), both in step: the
    /// stream's frames decide the block's length; the original is read where they are heard from and at their rate
    /// (after a tempo moved the stream's frames are ones made at the tempo before: read at the deck's, the original
    /// drifted off them and, the fade done, went on from the stream's place, not its own: a click). The place after:
    /// the stream's, or the original's once the fade to it is done.
    fn render_fading(&mut self, pos: f64, step: f64, n_out: usize, (to_stream, done): (bool, usize),
                     out: &mut Vec<f32>) -> (Option<f64>, Option<(f64, f64)>) {
        let ch = self.ch;
        let (after, heard) = self.render_stream(pos, step, n_out, out);
        let n = out.len() / ch;
        let target = if to_stream { Voice::Stream } else { Voice::Original };
        if n == 0 {
            // the stream gives nothing more (the track's end): the original's, the fade over
            self.voice = target;
            self.render_original(pos, step, n_out, out);
            return (None, None);
        }
        let (o_pos, o_step) = match heard {
            Some((c0, c1)) if c0.is_finite() && c1.is_finite() && c0 >= 0.0 && c1 > c0 => (c0, (c1 - c0) / n as f64),
            _ => (pos, step),
        };
        let mut orig = Vec::new();
        self.render_original(o_pos, o_step, n, &mut orig);
        orig.resize(n * ch, 0.0); // past the track's end: silence
        #[cfg(test)]
        if !to_stream {
            let (mut so, mut ss, mut oo) = (0f64, 0f64, 0f64);
            for (&a, &b) in out.iter().zip(&orig) {
                so += a as f64 * b as f64;
                ss += a as f64 * a as f64;
                oo += b as f64 * b as f64;
            }
            self.fade_log.push(so / (ss * oo).sqrt().max(1e-30));
        }
        let fade = self.fade_frames.max(1);
        let gain = |k: usize| {
            let g = dsp::fade_gain(((done + k) as f32 + 0.5) / fade as f32);
            if to_stream { g } else { 1.0 - g }
        };
        for (k, (o, d)) in out.chunks_exact_mut(ch).zip(orig.chunks_exact(ch)).enumerate() {
            let g = gain(k);
            for (v, &d) in o.iter_mut().zip(d) {
                *v = d + g * (*v - d);
            }
        }
        let made = done + n;
        self.voice = if made >= fade { target } else { Voice::Fading { to_stream, done: made } };
        let after = if made >= fade && !to_stream { Some(o_pos + o_step * n as f64) } else { after };
        (after, if gain(n / 2) >= 0.5 { heard } else { None })
    }

    fn input_step(&self, step: f64) -> f64 {
        match (self.voice, &self.stretch) {
            (Voice::Original, _) | (_, None) => step,
            (_, Some(s)) => s.input_step(step),
        }
    }

    /// Queues ``out``: the music (by default when the record moves forward) from input frame ``in_start``
    /// on, ``step`` frames per output frame; the listening aids beside it (the lane: [music, aids] a frame).
    fn append(&mut self, mut out: Vec<f32>, in_start: f64, step: f64, music: Option<bool>) {
        let ch = self.ch;
        let n = out.len() / ch;
        // (Power of 10 rule 5) whole frames at a place and a step that are numbers: else nothing queued (the timeline
        // never given a NaN, the ring never a part of a frame)
        if n == 0 || !check!(out.len().is_multiple_of(ch) && in_start.is_finite() && step.is_finite(),
                             "a block queued is whole frames at a place") {
            return;
        }
        let music = music.unwrap_or(step > 0.0);
        // the run as heard (the last render's, when this is it): the timeline and the clicks follow the sound, not
        // the stretcher's schedule
        let (in_start, step) = match self.content.take() {
            Some((m, c0, cs)) if m == n && step > 0.0 && cs > 0.0 => (c0, cs),
            _ => (in_start, step),
        };
        if music && self.playing() && !self.scrubbing() && !self.scratching() && step > 0.0 {
            self.clicks.queue(in_start, step, n);
        }
        let mut aids = vec![0f32; out.len()];
        self.clicks.mix(&mut out, &mut aids);
        let ratio = self.tone_pitch_ratio();
        self.tones.mix(&mut aids, ch, ratio);
        let mut lane = vec![0f32; 2 * out.len()];
        for f in 0..n {
            lane[2 * ch * f..2 * ch * f + ch].copy_from_slice(&out[ch * f..ch * (f + 1)]);
            lane[2 * ch * f + ch..2 * ch * (f + 1)].copy_from_slice(&aids[ch * f..ch * (f + 1)]);
        }
        #[cfg(test)]
        self.queued_log.push((self.ring.written(), in_start, step, out.clone()));
        self.timeline.append(self.ring.written(), n as u64, in_start, step);
        self.ring.push(&lane);
    }

    /// The reference tones' pitch: the music's as heard (the original's: its speed's, 1 at a unity held; the stream's:
    /// the key's at the speed).
    fn tone_pitch_ratio(&self) -> f64 {
        let speed = if self.mode_speed && self.factor > 0.0 { self.factor } else { 1.0 };
        match self.voice {
            Voice::Original if self.stretching() && (self.scrubbing() || self.standby.resuming()) => 1.0,
            Voice::Original => speed,
            _ => self.pitch_at(speed),
        }
    }

    /// The deck played on from its place: up to ``n_out`` frames rendered at ``step`` (the deck's by default), faded
    /// in or out when asked, queued, and the place moved past them. Returns the frames queued.
    fn play_on(&mut self, n_out: usize, step: Option<f64>, fade: Option<Fade>) -> usize {
        let (mut out, out_step, after) = self.render(self.pos, n_out, step);
        if let Some(f) = fade {
            dsp::fade(&mut out, self.ch, self.fade_frames, f == Fade::In);
        }
        let k = out.len() / self.ch;
        self.append(out, self.pos, out_step, None);
        self.pos = after;
        k
    }

    fn append_silence(&mut self, n: usize) {
        let hold = self.pos.min(self.len_frames() as f64);
        self.append(vec![0.0; n * self.ch], hold, 0.0, None);
    }

    fn crossfade_to(&mut self, target: f64) {
        let target = self.bounded(target);
        let tail = self.tail();
        self.crossfade_from(tail, target);
    }

    /// The deck's next ``n_out`` frames while it plays, in order: a seek sent, the tempo at 0 (halted) or back
    /// from it, a scrub's resume point, the armed jump's point, else the deck played on. Each step that ends the
    /// block returns true.
    fn render_block(&mut self, n_out: usize) {
        let step = self.step();
        if self.take_seek(step) {
            return;
        }
        if step <= 0.0 {
            self.halt_block(n_out);
            return;
        }
        let Some(n_out) = self.unhalt(n_out) else { return };
        self.last_step = step;
        if self.resume_within(n_out) {
            return;
        }
        let deferring = self.can_defer();
        self.aim_jump(deferring);
        if self.jump_within(n_out, step, deferring) {
            return;
        }
        self.play_on(n_out, None, None);
        self.mark_end_if_done();
    }

    /// A seek sent while playing: crossfaded to it (the block: a fade's length); halted (silent) the deck only put
    /// there, played from there when it starts again.
    fn take_seek(&mut self, step: f64) -> bool {
        let Some(target) = self.seek_to.take() else { return false };
        if step > 0.0 && !self.halted() {
            self.crossfade_to(target);
            self.mark_end_if_done();
            return true;
        }
        self.pos = self.bounded(target);
        false
    }

    /// The tempo at 0: halted, faded out at the last speed (no cut), then silence.
    fn halt_block(&mut self, mut n_out: usize) {
        if !self.halted() {
            self.set_transport(Transport::Halted);
            if self.last_step > 0.0 {
                let k = self.play_on(self.fade_frames, Some(self.last_step), Some(Fade::Out));
                n_out = n_out.saturating_sub(k);
                self.mark_end_if_done();
            }
        }
        if n_out > 0 {
            self.append_silence(n_out);
        }
    }

    /// Back from halted: playing, faded in. The frames left of the block, none when it is done (or the track).
    fn unhalt(&mut self, n_out: usize) -> Option<usize> {
        if !self.halted() {
            return Some(n_out);
        }
        self.set_transport(Transport::Playing);
        let k = self.play_on(self.fade_frames, None, Some(Fade::In));
        let n_out = n_out.saturating_sub(k);
        if self.mark_end_if_done() || n_out == 0 { None } else { Some(n_out) }
    }

    /// A scrub's resume point within the block: up to it at unity, then the stream at the tempo; its standby not
    /// prepared in time (a busy computer), a lead further on.
    fn resume_within(&mut self, n_out: usize) -> bool {
        let Purpose::Resume { at: target } = self.standby.purpose else { return false };
        if self.pos + (n_out as f64) < target {
            return false;
        }
        let n1 = (target - self.pos).ceil().max(0.0) as usize;
        if n1 > 0 {
            self.play_on(n1, None, None);
        }
        if self.standby_ready() {
            self.resume_switch(target); // the frame it was prepared for (the head at it, under a frame)
        } else {
            let tempo = self.factor();
            let next = self.pos + Self::RESUME_LEAD_SEC * self.rate;
            self.standby.cancel();
            self.prepare_standby(Purpose::Resume { at: next }, tempo);
        }
        true
    }

    /// The armed jump's next point from the deck's place: the candidate just passed (by less than LATE_JUMP_SEC)
    /// taken late with the destination as late (not ``deferring``: the standby takes only points ahead); else the
    /// first one still ahead; none left: let go.
    fn aim_jump(&mut self, deferring: bool) {
        let (pos, late) = (self.pos, Self::LATE_JUMP_SEC * self.rate);
        let Some(j) = self.jump.as_mut().filter(|j| !j.starts.is_empty()) else { return };
        let k = j.starts.partition_point(|&s| s <= pos);
        let next = if k > 0 && pos < j.starts[k - 1] + late && !deferring {
            Some((j.starts[k - 1] + late, j.base + late))
        } else if k < j.starts.len() {
            Some((j.starts[k], j.base))
        } else {
            None
        };
        match next {
            Some((s, d)) => (j.start, j.dest) = (s, d),
            None => self.jump = None,
        }
    }

    /// The armed jump's point within the block: played up to it, then its destination (the standby's stream when
    /// ``deferring`` and it is ready; not ready and a later point left, the jump waits for that one). A seek the
    /// standby is preparing goes first: no jump from the place it leaves (its standby would replace the seek's).
    fn jump_within(&mut self, n_out: usize, step: f64, deferring: bool) -> bool {
        let Some((js, jd)) = self.jump.as_ref().map(|j| (j.start, j.dest)) else { return false };
        if self.standby.pending_seek().is_some() {
            return false;
        }
        let rate = self.input_step(step);
        if !(self.pos < js && js <= self.pos + rate * n_out as f64) {
            return false;
        }
        let mut ready = false;
        if deferring {
            self.prepare_standby(Purpose::Jump { dest: jd }, self.step());
            ready = self.standby_ready();
            let later = self.jump.as_ref().is_some_and(|j| j.starts.iter().any(|&v| v > js));
            if !ready && later {
                return false;
            }
        }
        let n1 = ((js - self.pos) / rate).ceil() as usize;
        if n1 > 0 {
            self.play_on(n1, None, None);
        }
        if ready {
            self.switch_to_standby(jd);
        } else {
            self.standby.cancel();
            self.crossfade_to(jd + (self.pos - js));
        }
        if self.jump.as_ref().is_some_and(|j| j.once) {
            self.disarm_jump();
        }
        self.jumped_count += 1;
        true
    }

    fn mark_end_if_done(&mut self) -> bool {
        if self.pos < self.len_frames() as f64 {
            return false;
        }
        if self.end == End::Ahead {
            self.pos = self.len_frames() as f64;
            self.end = End::Rendered(self.ring.written());
        }
        true
    }

    // The buffer monitor
    /// Frames rendered and not heard yet (this buffer and the device's).
    fn queued(&self, now: f64) -> f64 {
        (self.ring.written() as f64 - self.ring.heard(now)).max(0.0)
    }

    /// This engine's own buffer: what is queued ahead of the device's fixed latency (WASAPI's shared mode holds
    /// ~32 ms whatever is asked). The device takes it in whole periods, so the ring's own level saws; this one
    /// drains in real time, as the buffer setting means.
    pub fn buffered(&self, now: f64) -> f64 {
        (self.queued(now) - self.ring.latency_frames()).max(0.0)
    }

    pub fn capacity_frames(&self) -> f64 {
        self.buffer_frames() as f64
    }

    fn observe_buffer(&mut self) {
        let level = if self.playing() { Some(self.buffered(clock::now())) } else { None };
        let capacity = self.capacity_frames();
        self.monitor.observe(level, capacity);
    }

    // The feed: once a tick
    pub fn tick(&mut self) {
        // (Power of 10 rule 5) the deck's place a number (a NaN come this far: back at the track's start)
        if !check!(self.pos.is_finite(), "the deck's place is a number") {
            self.pos = 0.0;
        }
        let resuming = self.standby.resuming();
        let starting = matches!(self.standby.purpose, Purpose::Start { .. });
        if self.standby.purpose != Purpose::Idle && !starting && !self.can_defer()
            && !(resuming && self.playing() && !self.scrubbing())
        {
            self.standby.cancel(); // scrubbing, scratching, back at unity: no longer wanted
        }
        if self.standby.resuming() && (!self.playing() || (self.factor() - 1.0).abs() <= 1e-8) {
            self.standby.cancel(); // paused, or the tempo back at unity: nothing to resume to
        }
        self.keep_start_standby();
        // the ring first (a small buffer cannot wait), then the standby stretcher's work (a jump's, a seek's, a
        // scrub's resume, a start's: a little each tick, so it is ready when wanted), then the ring again
        self.fill();
        if self.standby.purpose != Purpose::Idle && self.standby_ready()
            && let Some(target) = self.standby.pending_seek() {
            self.switch_to_standby(target);
        }
        self.fill();
        self.work_ahead();
        let now = clock::now();
        let heard = self.ring.heard(now);
        self.timeline.prune(heard);
        // play / seek: the new frame being played out (past it: a report made before it ends exactly there); pause:
        // the last frame heard
        let past = |p: &Probe| if p.answers == Answer::Pause { 0.0 } else { 1.0 };
        if let Some(p) = self.probe && heard >= p.frame as f64 + past(&p) {
            if p.sent_at > 0.0 {
                self.responses[p.answers as usize] = (now - p.sent_at) * 1000.0;
            }
            self.probe = None;
        }
        self.ring.sound_due.store(self.sound_due(), std::sync::atomic::Ordering::Relaxed);
        if self.playing() && let End::Rendered(end) = self.end && heard >= end as f64 {
            // the track's end heard: the deck plays on (silence), so the record dragged or the playhead moved back
            // plays again from there
            self.end = End::Heard;
            self.finished_count += 1;
        }
    }

    /// The time stretch's next frames made while the ring is full: only while the deck plays on in sequence (no
    /// seek, scrub or scratch; a standby only once its stream is ready, a jump's). Its stream made a hop (~10 ms) at
    /// a time when the ring needed it put its heavier frames (an attack's) at the ring's edge: a small buffer ran
    /// dry. A little ahead only: what is made ahead was made at the tempo then, so a bend or the fader moved is heard
    /// after it.
    fn work_ahead(&mut self) {
        const AHEAD_SEC: f64 = 0.008;
        const BUDGET_SEC: f64 = 0.002;
        let ahead_ready = matches!(self.standby.purpose, Purpose::Jump { .. }) && self.standby.ready;
        if !self.playing() || self.scrubbing() || self.scratching() || self.halted() || self.seek_to.is_some()
            || (self.standby.purpose != Purpose::Idle && !ahead_ready)
        {
            return;
        }
        let (Some(s), Some(t)) = (self.stretch.as_mut(), self.track.as_ref()) else { return };
        let ahead = (AHEAD_SEC * self.rate) as usize;
        let (src, p) = (t.source(), t.params());
        let until = clock::now() + BUDGET_SEC.min(self.buffer_ms / 1000.0 * Self::STANDBY_BUFFER_SHARE);
        while clock::now() < until {
            if !s.work_ahead(&src, ahead, &p) {
                return;
            }
        }
    }

    /// Tops the ring up to the buffer (while scratching: a short queue; paused with tones: a short one).
    fn fill(&mut self) {
        for _ in 0..4 {
            self.observe_buffer();
            let free = self.ring.free() as i64;
            let want = if self.scratching() {
                // a short queue in the ring (the device's own buffer comes after it), so the record answers the
                // hand promptly
                self.scratch_queue_frames as i64 - self.ring.level() as i64
            } else if self.playing() {
                self.buffer_frames() as i64 - self.ring.level() as i64
            } else if self.tones.active() {
                self.idle_queue_frames as i64 - self.ring.level() as i64
            } else {
                0
            };
            let n = want.min(free).min(self.chunk_frames as i64);
            if n <= 0 {
                break;
            }
            let n = n as usize;
            if self.scratching() {
                self.render_scratch(n);
            } else if self.playing() && (self.pos < self.len_frames() as f64 || self.seek_to.is_some()) {
                self.render_block(n);
            } else {
                self.append_silence(n);
            }
            self.observe_buffer();
        }
    }

    /// Sound is expected (a dropout counts): playing, scratching, or a tone held.
    pub fn sound_due(&self) -> bool {
        self.playing() || self.scratching() || self.tones.active()
    }

    /// Nothing to play and nothing queued: the device may be stopped.
    pub fn idle(&self) -> bool {
        !self.playing() && !self.scratching() && !self.tones.active() && self.ring.level() == 0
    }
}
