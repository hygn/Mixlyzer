//! The deck's controls: one place for the requests of every source (the GUI's buttons, keys and faders, a MIDI
//! controller), combined here and acted on in the engine thread; the GUI shows what the deck then is (its
//! state in ipc.rs st::DECK, the play state and playhead beside it), never a state of its own.
//!
//! CUE as rekordbox's: stopped off the cue point, it sets the cue point there (on the nearest beat or track
//! edge, as rekordbox's quantize) and moves the playhead to it; stopped on it, held, it plays and goes back
//! there when let go (PLAY while it is held: it plays on); playing, it goes back to the cue point and stops.
//! A CUE point's CALL (stopped) moves the cue point there too. The lamps: PLAY lit while playing, else
//! blinking; CUE lit while playing or on the cue point, else blinking (a new cue point can be set).
//!
//! A JumpCUE's JUMP (the GUI's former logic, ui/edit_panel/jumpcue.py): playing, the jump is armed on the next
//! beats (the player jumps on the first its render head has not passed); pressed again before it, it stays as it
//! is; after a jump, a new one is offered the beats after where it landed too (tapped in a row). The jump is
//! dropped when playback stops or the playhead leaves the beats it was offered. Stopped: the playhead moves there.
//!
//! A MIDI controller's messages reach a deck through controller.rs (the bindings, the lamps, the meters); its
//! mixer channel's knobs (trim, EQ) set the deck's channel strip (mixer.rs), rendered with it.
//!
//! The jog wheel as rekordbox's: touched, the record is held and follows the platter (both its rotation messages:
//! a DDJ sends the scratch CC or, out of its vinyl mode and once the hand is off, the bend CC); let go while the
//! platter still turns (a spin, a backspin), the record follows it on until it stops, then plays (or rests) as
//! before. Not held, a rotation bends the tempo. Its mode (JOG_MODE, set_jog_vinyl): VINYL as above, CDJ the top's
//! touch ignored and any rotation a bend (as a CDJ's jog without its VINYL mode).

use std::sync::Arc;

use crate::clock;
use crate::engine::Engine;

use crate::controller::{LAMP_CUE, LAMP_PLAY, LAMP_VINYL};
use crate::device::Ring;
use crate::ipc::{Reader, act};
use crate::engine::KEY_SHIFT_MAX;
use crate::mixer::{self, StripParams};

const CUE_AT_SEC: f64 = 0.001; // the playhead is on the cue point this close to it
const JUMP_CANDIDATE_BEATS: usize = 8;
const JUMP_LANDING_SEC: f64 = 0.5;
const BLINK_SEC: f64 = 0.5; // a lamp blinks this long on, this long off
// the tempo fader's ranges (+-%), as rekordbox's; WIDE: 0 - 200 % (0 stops the deck)
pub const TEMPO_RANGES: [u32; 4] = [6, 10, 16, 100];
/// KEY's fine steps (act::KEY_FINE_DOWN / UP), in cents.
const KEY_FINE_CENTS: f64 = 5.0;
// a jog wheel: a record at 33 1/3 rpm; its messages come steadier than the mouse's, so the platter follows them
// later by less; held still this long, the record rests
const JOG_TURN_SEC: f64 = 1.8;
const JOG_DELAY_SEC: f64 = 0.02;
const JOG_REST_SEC: f64 = 0.03;
// let go while turning: followed on until no message for this long (the platter under 5 % of 33 1/3 rpm)
const JOG_STOP_SEC: f64 = 0.05;
// the pitch bend: a turn a second +10 %, eased out over BEND_TAU_SEC
const BEND_PER_TURN: f64 = 0.1;
const BEND_TAU_SEC: f64 = 0.08;
const BEND_MAX: f64 = 0.5;
// a pitch bend button held: the tempo bent this much (a CDJ's PITCH BEND -/+)
const BUTTON_BEND: f64 = 0.04;
// the jog's search (SHIFT): the playhead a bar on or back per this much of a turn, as One bar forward / back:
// a turn an 8-bar phrase
const SEARCH_BARS_PER_TURN: f64 = 8.0;
// a search's last step taken as where the deck is for this long (its crossfade not heard yet: the buffer and
// the device's queue), and a part of a bar turned kept as long
const SEARCH_AIM_SEC: f64 = 0.5;

pub struct Deck {
    rate: f64,
    volume: f64,
    cue: f64,
    previewing: bool,
    latched: bool,
    beats: Vec<f64>,
    downbeats: Vec<f64>,
    cue_points: Vec<f64>,
    jumpcues: [f64; 26],
    armed: Option<(f64, Vec<(f64, f64)>)>,
    landing: Option<(f64, f64)>,
    jumped_seen: u64,
    pub tempo_range: u32,
    pub jog_ticks: u32,
    jog_vinyl: bool, // VINYL mode: the top's touch holds the record (CDJ: a bend only)
    // the mixer channel's knobs (0 - 1, the middle 0 dB / off): trim, EQ low / mid / high, COLOR
    trim_knob: f64,
    eq_knobs: [f64; 3],
    color_knob: f64,
    jog_held: bool,     // the record held: the hand on the platter, or the platter let go of still turning
    jog_spinning: bool, // let go of while it turned: held until it stops
    jog_last: f64,
    jog_rested: bool,
    bend: f64,
    button_bend: f64,
    bend_ticks: f64,
    search_ticks: f64,
    search_part: f64,               // ticks turned toward the next bar
    search_aim: Option<(f64, f64)>, // the last step's (frame, clock time)
    search_at: f64,                 // the last turn's clock time
    last_tick: f64,
}

impl Deck {
    pub fn new(rate: f64) -> Deck {
        Deck {
            rate,
            volume: 1.0,
            cue: 0.0,
            previewing: false,
            latched: false,
            beats: vec![],
            downbeats: vec![],
            cue_points: vec![],
            jumpcues: [f64::NAN; 26],
            armed: None,
            landing: None,
            jumped_seen: 0,
            tempo_range: 100,
            jog_ticks: 720,
            jog_vinyl: true,
            trim_knob: 0.5,
            eq_knobs: [0.5; 3],
            color_knob: 0.5,
            jog_held: false,
            jog_spinning: false,
            jog_last: 0.0,
            jog_rested: true,
            bend: 0.0,
            button_bend: 0.0,
            bend_ticks: 0.0,
            search_ticks: 0.0,
            search_part: 0.0,
            search_aim: None,
            search_at: 0.0,
            last_tick: clock::now(),
        }
    }

    // The GUI's requests
    /// A track loaded (or none): its cue point at the start, its marks to come.
    pub fn new_track(&mut self) {
        self.cue = 0.0;
        self.previewing = false;
        self.latched = false;
        self.beats.clear();
        self.downbeats.clear();
        self.cue_points.clear();
        self.jumpcues = [f64::NAN; 26];
        self.armed = None;
        self.landing = None;
        self.jog_held = false;
        self.jog_spinning = false;
        self.search_aim = None;
    }

    pub fn set_marks(&mut self, payload: &[u8]) {
        let mut r = Reader::new(payload);
        let n = r.u32().unwrap_or(0) as u64;
        let n = r.count(n, 8 + 1);
        let beats: Vec<f64> = (0..n).filter_map(|_| r.f64()).collect();
        let down: Vec<bool> = (0..n).filter_map(|_| r.u8()).map(|v| v != 0).collect();
        let m = r.u32().unwrap_or(0) as u64;
        let m = r.count(m, 8);
        let mut cues: Vec<f64> = (0..m).filter_map(|_| r.f64()).filter(|v| v.is_finite()).collect();
        cues.sort_by(f64::total_cmp);
        let mut jumpcues = [f64::NAN; 26];
        for slot in jumpcues.iter_mut() {
            *slot = r.f64().unwrap_or(f64::NAN);
        }
        self.downbeats = beats.iter().zip(down.iter()).filter(|(_, d)| **d).map(|(b, _)| *b).collect();
        self.beats = beats;
        self.cue_points = cues;
        self.jumpcues = jumpcues;
    }

    pub fn set_volume(&mut self, e: &mut Engine, position: f64) {
        self.volume = if position.is_finite() { position.clamp(0.0, 1.0) } else { 1.0 };
        self.apply_volume(e);
    }

    /// The channel fader's position to the mixer (its gain on the mixer's fader curve, mixer::fader_gain; the
    /// channel's TRIM knob sets its level before it).
    fn apply_volume(&self, e: &mut Engine) {
        e.strip.set_fader(self.volume);
    }

    /// The tempo the deck plays at (BPM, the beats around the playhead at its speed; 0: no beats), for its channel's
    /// Sound Color FX (DUB ECHO's time).
    pub fn publish_bpm(&self, e: &Engine) {
        let at = e.playhead_frame();
        let i = self.beats.partition_point(|&b| b <= at).clamp(1, self.beats.len().max(1)) ;
        let bpm = if self.beats.len() >= 2 {
            let i = i.min(self.beats.len() - 1);
            let interval = self.beats[i] - self.beats[i - 1];
            if interval > 0.0 { 60.0 * self.rate / interval * e.factor() } else { 0.0 }
        } else {
            0.0
        };
        e.strip.set_bpm(bpm);
    }

    pub fn set_jog_ticks(&mut self, jog_ticks: u32) {
        self.jog_ticks = jog_ticks.max(1);
    }

    /// The jog wheel's mode: VINYL (``on``: the top's touch holds the record) or CDJ (a bend only; a record held
    /// let go).
    pub fn set_jog_vinyl(&mut self, e: &mut Engine, on: bool) {
        self.jog_vinyl = on;
        if !on && self.jog_held {
            self.release_jog(e);
        }
    }

    #[cfg(test)]
    pub fn jog_vinyl(&self) -> bool {
        self.jog_vinyl
    }

    #[cfg(test)]
    pub fn jog_held(&self) -> bool {
        self.jog_held
    }

    /// The tempo fader's range (TEMPO_RANGES): the tempo kept, inside the new range.
    pub fn set_tempo_range(&mut self, e: &mut Engine, range: u32) {
        self.tempo_range = if TEMPO_RANGES.contains(&range) { range } else { 100 };
        let f = self.clamp_tempo(e.factor());
        if f != e.factor() {
            e.set_tempo(f);
        }
    }

    fn clamp_tempo(&self, f: f64) -> f64 {
        let r = self.tempo_range as f64 / 100.0;
        if f.is_finite() { f.clamp((1.0 - r).max(0.0), 1.0 + r) } else { 1.0 }
    }

    /// The tempo fader moved (the GUI's): inside the range.
    pub fn set_tempo(&mut self, e: &mut Engine, f: f64) {
        e.set_tempo(self.clamp_tempo(f));
    }

    /// A deck action (act) pressed or let go.
    pub fn action(&mut self, e: &mut Engine, code: u32, pressed: bool) {
        if code == act::CUE {
            if pressed { self.cue_down(e) } else { self.cue_up(e) }
            return;
        }
        if code == act::BEND_DOWN || code == act::BEND_UP {
            // a pitch bend button: the tempo bent while it is held
            let bend = if code == act::BEND_UP { BUTTON_BEND } else { -BUTTON_BEND };
            self.button_bend = if pressed { bend } else { 0.0 };
            return;
        }
        if !pressed {
            return;
        }
        match code {
            act::PLAY_PAUSE => {
                if self.previewing {
                    self.latched = true; // played on when CUE is let go
                } else if e.playing() {
                    e.pause();
                } else {
                    e.play();
                }
            }
            act::STOP => {
                self.previewing = false;
                e.pause();
                e.seek(0.0);
            }
            act::TRACK_START => e.seek(0.0), // playing on, as rekordbox's SHIFT + CUE
            c if (act::BEAT_JUMP..act::BEAT_JUMP + 2 * act::BEAT_JUMP_SIZES.len() as u32).contains(&c) => {
                let k = (c - act::BEAT_JUMP) as usize;
                let beats = act::BEAT_JUMP_SIZES[k / 2];
                self.step_beats(e, if k % 2 == 1 { beats } else { -beats }, false);
            }
            act::BEAT_BACK => self.step_beats(e, -1, false),
            act::BEAT_FORWARD => self.step_beats(e, 1, false),
            act::BAR_BACK => self.step_beats(e, -1, true),
            act::BAR_FORWARD => self.step_beats(e, 1, true),
            act::TEMPO_DOWN => self.set_tempo(e, ((e.factor() * 100.0).round() - 1.0) / 100.0),
            act::TEMPO_UP => self.set_tempo(e, ((e.factor() * 100.0).round() + 1.0) / 100.0),
            act::TEMPO_RESET => e.set_tempo(1.0),
            act::CALL_PREVIOUS | act::CALL_NEXT => {
                if e.playing() {
                    return;
                }
                let t = e.playhead_frame();
                let near = 0.001 * self.rate;
                let target = if code == act::CALL_NEXT {
                    self.cue_points.iter().copied().find(|&p| p > t + near)
                } else {
                    self.cue_points.iter().rev().copied().find(|&p| p < t - near)
                };
                if let Some(p) = target {
                    self.call_at(e, p);
                }
            }
            act::TEMPO_RANGE => {
                let at = TEMPO_RANGES.iter().position(|&r| r == self.tempo_range).map(|i| i + 1).unwrap_or(0);
                self.set_tempo_range(e, TEMPO_RANGES[at % TEMPO_RANGES.len()]);
            }
            act::JOG_MODE => self.set_jog_vinyl(e, !self.jog_vinyl),
            act::KEY_DOWN => self.step_key(e, -1.0),
            act::KEY_UP => self.step_key(e, 1.0),
            act::KEY_RESET => e.set_key_shift(0.0),
            act::KEY_FINE_DOWN => e.set_key_shift(((e.key_shift() * 100.0).round() - KEY_FINE_CENTS) / 100.0),
            act::KEY_FINE_UP => e.set_key_shift(((e.key_shift() * 100.0).round() + KEY_FINE_CENTS) / 100.0),
            c if (act::KEY_SET..=act::KEY_SET + 2 * KEY_SHIFT_MAX as u32).contains(&c) => {
                e.set_key_shift(((c - act::KEY_SET) as i32 - KEY_SHIFT_MAX) as f64)
            }
            c if (act::JUMP_A..act::JUMP_A + 8).contains(&c) => {
                let dest = self.jumpcues[(c - act::JUMP_A) as usize];
                if dest.is_finite() {
                    self.jump_to(e, dest);
                }
            }
            _ => {}
        }
    }

    /// KEY - / +: a semitone, the fraction kept (a track tuned by ear stays in tune), where that is inside the range.
    fn step_key(&self, e: &mut Engine, by: f64) {
        let k = e.key_shift() + by;
        if k.abs() <= KEY_SHIFT_MAX as f64 + 1e-9 {
            e.set_key_shift(k);
        }
    }

    fn cue_down(&mut self, e: &mut Engine) {
        if !e.has_track() || self.previewing {
            return;
        }
        if e.playing() {
            e.pause(); // back cue
            e.seek(self.cue);
            return;
        }
        let pos = e.playhead_frame();
        if (pos - self.cue).abs() <= CUE_AT_SEC * self.rate {
            if e.play() {
                self.previewing = true;
                self.latched = false;
            }
        } else {
            self.cue = self.quantize(pos, e.len_frames() as f64);
            e.seek(self.cue);
        }
    }

    fn cue_up(&mut self, e: &mut Engine) {
        if !self.previewing {
            return;
        }
        self.previewing = false;
        if !self.latched {
            e.pause();
            e.seek(self.cue);
        }
    }

    /// The nearest beat or track edge (ui/edit_panel/quantize.py), the position itself without beats (within the
    /// track: a cue point is never before its start, where the playhead may stand).
    fn quantize(&self, pos: f64, len: f64) -> f64 {
        if self.beats.is_empty() {
            return pos.clamp(0.0, len);
        }
        let mut best = 0.0;
        for &p in self.beats.iter().filter(|&&b| b >= 0.0 && b <= len).chain([0.0, len].iter()) {
            if (p - pos).abs() < (best - pos).abs() {
                best = p;
            }
        }
        best
    }

    /// A CUE point's CALL (stopped): the playhead and the cue point there.
    pub fn call_at(&mut self, e: &mut Engine, frame: f64) {
        if e.playing() || !frame.is_finite() {
            return;
        }
        let frame = frame.clamp(0.0, e.len_frames() as f64);
        e.seek(frame);
        self.cue = frame;
    }

    /// The playhead ``step`` beats (bars) on (ui/pane.py's former _step_beats): playing, by as many beats from
    /// where it is, its place in the beat kept (a beat jump); stopped, to the beat (downbeat) itself.
    fn step_beats(&mut self, e: &mut Engine, step: i64, bars: bool) {
        if let Some(target) = self.step_target(e, e.playhead_frame(), step, bars) {
            e.seek(target);
        }
    }

    /// Where ``step`` beats (bars) from ``t`` are: playing, as far on as the marks between (the phase kept);
    /// stopped, on the mark itself. None: no marks, or none that way.
    fn step_target(&self, e: &Engine, t: f64, step: i64, bars: bool) -> Option<f64> {
        let marks = if bars { &self.downbeats } else { &self.beats };
        if !e.has_track() || marks.is_empty() {
            return None;
        }
        let near = 0.001 * self.rate;
        let i = marks.partition_point(|&m| m <= t) as i64 - 1;
        let target = if e.playing() && i >= 0 {
            let j = (i + step).clamp(0, marks.len() as i64 - 1);
            t + marks[j as usize] - marks[i as usize]
        } else if step > 0 {
            let ahead: Vec<f64> = marks.iter().copied().filter(|&m| m > t + near).collect();
            *ahead.get((step as usize).min(ahead.len()).saturating_sub(1))?
        } else {
            let behind: Vec<f64> = marks.iter().copied().filter(|&m| m < t - near).collect();
            if behind.is_empty() {
                return None;
            }
            behind[(behind.len() as i64 + step).max(0) as usize]
        };
        Some(target.clamp(0.0, e.len_frames() as f64))
    }

    /// A JumpCUE's JUMP (see the module's docs).
    pub fn jump_to(&mut self, e: &mut Engine, dest: f64) {
        if !e.has_track() || !dest.is_finite() {
            return;
        }
        if !e.playing() {
            e.seek(dest);
            return;
        }
        let near = 0.001 * self.rate;
        if self.armed.as_ref().is_some_and(|(d, _)| (d - dest).abs() < near) {
            return;
        }
        let mut bases = vec![e.playhead_frame()];
        if let Some((landed, at)) = self.landing {
            if clock::now() - at < JUMP_LANDING_SEC {
                bases.push(landed);
            }
        }
        let (mut ranges, mut starts) = (vec![], vec![]);
        for base in bases {
            let ahead: Vec<f64> = self.beats.iter().copied().filter(|&b| b > base).take(JUMP_CANDIDATE_BEATS).collect();
            if let Some(&last) = ahead.last() {
                ranges.push((base, last));
                starts.extend(ahead);
            }
        }
        if starts.is_empty() {
            return;
        }
        starts.sort_by(f64::total_cmp);
        starts.dedup();
        e.arm_jump(None, dest, true, starts);
        self.armed = Some((dest, ranges));
    }

    /// A bound message's value acted on: a fader's ``value`` of ``top``, a knob's relative ``steps``, a button
    /// pressed (``d2`` above 0) or let go.
    pub(crate) fn midi_value(&mut self, e: &mut Engine, action: u32, (value, top): (u32, f64), steps: i32, d2: u8,
                             at: f64) {
        let ticks = steps as f64;
        match action {
            act::TEMPO_FADER => {
                let half = (top + 1.0) / 2.0; // the middle: 64 (8192 with 14 bits)
                let norm = ((value as f64 - half) / half).clamp(-1.0, 1.0);
                self.set_tempo(e, 1.0 + norm * self.tempo_range as f64 / 100.0);
            }
            act::KEY_FADER => {
                let half = (top + 1.0) / 2.0;
                e.set_key_shift(((value as f64 - half) / half).clamp(-1.0, 1.0) * KEY_SHIFT_MAX as f64);
            }
            act::VOLUME_FADER => self.set_volume(e, value as f64 / top),
            act::TRIM => {
                self.trim_knob = value as f64 / top;
                e.strip.set_trim(mixer::trim_knob_gain(self.trim_knob));
            }
            act::COLOR_KNOB => {
                self.color_knob = value as f64 / top;
                e.strip.set_color(self.color_knob);
            }
            act::EQ_LOW | act::EQ_MID | act::EQ_HIGH => {
                self.eq_knobs[(action - act::EQ_LOW) as usize] = value as f64 / top;
                e.strip.set_eq(self.eq_knobs);
            }
            act::JOG_TOUCH if !self.jog_vinyl => {} // CDJ mode: the top is no platter
            act::JOG_TOUCH if d2 > 0 => {
                self.jog_spinning = false; // the hand back on a turning platter: held again
                if !self.jog_held {
                    self.jog_held = true;
                    e.grab(true, JOG_DELAY_SEC);
                    self.jog_last = at;
                    self.jog_rested = true;
                }
            }
            act::JOG_TOUCH => {
                if self.jog_held && !self.jog_spinning {
                    if self.jog_rested {
                        self.release_jog(e);
                    } else {
                        self.jog_spinning = true; // still turning: followed until it stops (tick)
                    }
                }
            }
            act::JOG_SCRATCH | act::JOG_BEND if self.jog_held => {
                let frames = ticks * JOG_TURN_SEC * self.rate / self.jog_ticks as f64;
                e.scratch_to(e.scratch_target() + frames, at); // as far as the engine lets the record go
                self.jog_last = at;
                self.jog_rested = false;
            }
            act::JOG_SCRATCH | act::JOG_BEND => self.bend_ticks += ticks,
            act::JOG_SEARCH => self.search_ticks += ticks,
            _ => self.action(e, action, d2 > 0),
        }
    }

    fn release_jog(&mut self, e: &mut Engine) {
        self.jog_held = false;
        self.jog_spinning = false;
        e.grab(false, JOG_DELAY_SEC);
    }

    // Once a tick
    pub fn tick(&mut self, e: &mut Engine) {
        let now = clock::now();
        let dt = (now - self.last_tick).max(0.0);
        self.last_tick = now;
        // the armed jump: played, dropped with playback, or moot once the playhead left the beats it was offered
        if e.jumped_count != self.jumped_seen {
            self.jumped_seen = e.jumped_count;
            if let Some((dest, _)) = self.armed.take() {
                self.landing = Some((dest, now));
            }
        }
        if let Some((_, ranges)) = &self.armed {
            let t = e.playhead_frame();
            let inside = ranges.iter().any(|&(lo, hi)| lo - 0.1 * self.rate <= t && t <= hi + 0.02 * self.rate);
            if !e.playing() || !inside || e.jump_armed().is_none() {
                self.armed = None;
                e.disarm_jump();
            }
        }
        if self.previewing && !e.playing() {
            self.previewing = false; // the track's end reached
        }
        // the jog: a platter let go of has stopped (let go of it); the record rests when the hand stops; the bend
        // eases out; the search steps by bars
        if self.jog_spinning && now - self.jog_last > JOG_STOP_SEC {
            self.release_jog(e);
        } else if self.jog_held && !self.jog_spinning && !self.jog_rested && now - self.jog_last > JOG_REST_SEC {
            e.scratch_rest(now);
            self.jog_rested = true;
        }
        let gain = BEND_PER_TURN / (self.jog_ticks as f64 * BEND_TAU_SEC);
        self.bend = (self.bend * (-dt / BEND_TAU_SEC).exp() + self.bend_ticks * gain).clamp(-BEND_MAX, BEND_MAX);
        self.bend_ticks = 0.0;
        if self.bend.abs() < 1e-4 {
            self.bend = 0.0;
        }
        e.set_bend(self.bend + self.button_bend);
        if self.search_ticks != 0.0 && e.has_track() {
            if now - self.search_at > SEARCH_AIM_SEC {
                self.search_part = 0.0; // a new turn: the last one's part of a bar dropped
            }
            self.search_at = now;
            self.search_part += self.search_ticks;
            let per_bar = self.jog_ticks as f64 / SEARCH_BARS_PER_TURN;
            let bars = (self.search_part / per_bar).trunc();
            if bars != 0.0 {
                self.search_part -= bars * per_bar;
                self.search_bars(e, bars as i64, now);
            }
        }
        self.search_ticks = 0.0;
    }

    /// The jog's search: ``bars`` on (back), as One bar forward / back. Playing, from the last step while it may
    /// not be heard yet (the playhead heard still before it: steps in a row would land on the same bar).
    fn search_bars(&mut self, e: &mut Engine, bars: i64, now: f64) {
        let from = match self.search_aim {
            Some((frame, at)) if e.playing() && !e.scratching() && now - at < SEARCH_AIM_SEC => {
                frame + (now - at) * self.rate * e.factor()
            }
            _ => e.playhead_frame(),
        };
        if let Some(target) = self.step_target(e, from, bars, true) {
            e.seek(target);
            self.search_aim = Some((target, now));
        }
    }

    /// Every light the bindings may show: bit k (0 - 25) the JumpCUE A + k lit (set; blinking while its jump is
    /// armed), bit LAMP_PLAY / LAMP_CUE those buttons' (lamps).
    pub fn lights(&self, e: &Engine, now: f64) -> u64 {
        let lamps = self.lamps(e, now) as u64;
        let mut out = (lamps & 1) << LAMP_PLAY | (lamps >> 1 & 1) << LAMP_CUE | (self.jog_vinyl as u64) << LAMP_VINYL;
        if !e.has_track() {
            return out;
        }
        let blink = (now / BLINK_SEC).floor() as i64 % 2 == 0;
        let armed = e.jump_armed();
        for (k, &point) in self.jumpcues.iter().enumerate() {
            if !point.is_finite() {
                continue;
            }
            let is_armed = armed.is_some_and(|d| (d - point).abs() < 0.001 * self.rate);
            if !is_armed || blink {
                out |= 1 << k;
            }
        }
        out
    }

    /// Bit 0 PLAY, bit 1 CUE: lit now (a blinking one as it is at this moment); bit 2 the jog's VINYL mode.
    pub fn lamps(&self, e: &Engine, now: f64) -> u32 {
        let vinyl = (self.jog_vinyl as u32) << 2;
        if !e.has_track() {
            return vinyl;
        }
        let blink = (now / BLINK_SEC).floor() as i64 % 2 == 0;
        let play = e.playing() || blink;
        let on_cue = (e.playhead_frame() - self.cue).abs() <= CUE_AT_SEC * self.rate;
        let cue = e.playing() || self.previewing || on_cue || blink;
        play as u32 | (cue as u32) << 1 | vinyl
    }

    // Reported
    pub fn cue_frame(&self, e: &Engine) -> f64 {
        if e.has_track() { self.cue } else { f64::NAN }
    }

    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Its mixer channel's knobs: TRIM, EQ LOW, MID, HIGH (0 .. 1, the middle 0 dB).
    pub fn knobs(&self) -> [f64; 4] {
        [self.trim_knob, self.eq_knobs[0], self.eq_knobs[1], self.eq_knobs[2]]
    }

    /// Its mixer channel's COLOR knob (0 .. 1, 0.5 off).
    pub fn color_knob(&self) -> f64 {
        self.color_knob
    }

    /// A mixer channel knob turned (the GUI's; a controller's come as midi_value): 0 TRIM, 1 EQ LOW, 2 MID, 3 HIGH,
    /// 4 COLOR.
    pub fn set_knob(&mut self, e: &mut Engine, which: u32, position: f64) {
        let p = if position.is_finite() { position.clamp(0.0, 1.0) } else { 0.5 };
        match which {
            0 => {
                self.trim_knob = p;
                e.strip.set_trim(mixer::trim_knob_gain(p));
            }
            1..=3 => {
                self.eq_knobs[which as usize - 1] = p;
                e.strip.set_eq(self.eq_knobs);
            }
            4 => {
                self.color_knob = p;
                e.strip.set_color(p);
            }
            _ => {}
        }
    }

    /// JumpCUE ``k`` (A + k) is set.
    pub fn jumpcue_set(&self, k: usize) -> bool {
        self.jumpcues.get(k).is_some_and(|p| p.is_finite())
    }

    pub fn wants_fast_ticks(&self) -> bool {
        self.jog_held || self.bend != 0.0
    }
}

/// The deck: its renderer and its controls.
pub struct Slot {
    pub engine: Engine,
    pub deck: Deck,
}

impl Slot {
    /// The deck on the main device's ring (its lane), its mixer channel's strip ``strip``: the time stretch off,
    /// a 40 ms buffer, a jog wheel of 720 messages a turn in VINYL mode until the GUI or a controller says otherwise.
    pub fn new(rate: u32, ch: usize, ring: Arc<Ring>, strip: Arc<StripParams>) -> Slot {
        let mut engine = Engine::new(rate, ch, ring, strip);
        let mut deck = Deck::new(rate as f64);
        engine.set_timestretch(false);
        engine.set_buffer_ms(40.0);
        deck.set_jog_ticks(720);
        deck.set_jog_vinyl(&mut engine, true);
        Slot { engine, deck }
    }
}

/// The deck's rules (CUE / PLAY, CALL, steps, JumpCUE, the tempo range, the lamps) on a track of its own, its ring
/// read by the main device's callback as a device would (no device opened).
#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{CallbackState, Port};
    use crate::mixer::MixParams;
    use crate::shm::Pcm;
    use stretchrs::Profile;

    const RATE: u32 = 48000;
    const SEC: f64 = RATE as f64;
    const BEAT: f64 = 0.5 * SEC; // 120 BPM, a downbeat every 4 beats
    const BLINK_ON: f64 = 0.1; // a lamp's blink lit at this clock time, dark half a second on
    const BLINK_OFF: f64 = 0.6;

    struct Rig {
        s: Slot,
        ring: Arc<Ring>,
        cb: CallbackState,
        out: Vec<f32>,
    }

    impl Rig {
        /// A deck with a ``seconds``-long track (none: 0), its beats, ``cues`` (s) its CUE points, ``jumps`` (s)
        /// JumpCUE A, B, ...
        fn new(seconds: f64, beats: bool, cues: &[f64], jumps: &[f64]) -> Rig {
            let port = Arc::new(Port::default());
            let params = Arc::new(MixParams::new(2));
            let ring = Arc::new(Ring::new(RATE as u64 * 5 / 2, 4, SEC, port));
            ring.attach_mixer(params.clone());
            let mut s = Slot::new(RATE, 2, ring.clone(), params.strip.clone());
            if seconds > 0.0 {
                let n = (seconds * SEC) as usize;
                let pcm: Vec<f32> = (0..2 * n).map(|i| 0.1 * ((i / 2) as f32 * 0.05).sin()).collect();
                s.engine.set_track(Some(Pcm::owned(pcm, 2)), 1);
            }
            s.deck.new_track();
            let beats: Vec<f64> = if beats { (0..).map(|k| k as f64 * BEAT).take_while(|&b| b < seconds * SEC).collect() } else { vec![] };
            let mut payload = (beats.len() as u32).to_le_bytes().to_vec();
            beats.iter().for_each(|b| payload.extend(b.to_le_bytes()));
            (0..beats.len()).for_each(|k| payload.push((k % 4 == 0) as u8));
            payload.extend((cues.len() as u32).to_le_bytes());
            cues.iter().for_each(|c| payload.extend((c * SEC).to_le_bytes()));
            for k in 0..26 {
                payload.extend(jumps.get(k).map(|j| j * SEC).unwrap_or(f64::NAN).to_le_bytes());
            }
            s.deck.set_marks(&payload);
            Rig { s, ring, cb: CallbackState::new(2, SEC), out: vec![0.0; 480 * 2] }
        }

        fn press(&mut self, code: u32) {
            self.s.deck.action(&mut self.s.engine, code, true);
        }

        fn release(&mut self, code: u32) {
            self.s.deck.action(&mut self.s.engine, code, false);
        }

        fn tap(&mut self, code: u32) {
            self.press(code);
            self.release(code);
        }

        fn seek(&mut self, sec: f64) {
            self.s.engine.seek(sec * SEC);
        }

        /// ``blocks`` of 10 ms read by the device's callback, the engine and the deck ticking between.
        fn pump(&mut self, blocks: usize) {
            for _ in 0..blocks {
                self.s.engine.tick();
                self.ring.fill(&mut self.out, &mut self.cb, 0.0);
                self.s.deck.tick(&mut self.s.engine);
            }
        }

        fn at(&self) -> f64 {
            self.s.engine.playhead_frame() / SEC
        }

        fn cue(&self) -> f64 {
            self.s.deck.cue / SEC
        }

        fn playing(&self) -> bool {
            self.s.engine.playing()
        }

        /// (PLAY lit, CUE lit) at clock time ``now``.
        fn lamps(&self, now: f64) -> (bool, bool) {
            let l = self.s.deck.lamps(&self.s.engine, now);
            (l & 1 != 0, l & 2 != 0)
        }
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn no_track_cue_and_play_do_nothing() {
        let mut r = Rig::new(0.0, false, &[], &[]);
        r.press(act::CUE);
        r.release(act::CUE);
        r.tap(act::PLAY_PAUSE);
        assert!(!r.playing());
        assert_eq!(r.s.deck.lamps(&r.s.engine, BLINK_ON), 4, "only the jog's VINYL lit");
        assert!(r.s.deck.cue_frame(&r.s.engine).is_nan());
    }

    #[test]
    fn cue_stopped_off_the_cue_point_sets_it_on_the_nearest_beat() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.seek(1.6);
        r.press(act::CUE);
        assert!(!r.playing());
        assert!(near(r.cue(), 1.5) && near(r.at(), 1.5), "cue {} playhead {}", r.cue(), r.at());
        r.release(act::CUE); // let go: nothing more
        assert!(!r.playing() && near(r.at(), 1.5));
        // without beats the cue point is where the playhead stands; past the last beat, the track's end is nearer
        let mut r = Rig::new(10.0, false, &[], &[]);
        r.seek(1.6);
        r.tap(act::CUE);
        assert!(near(r.cue(), 1.6));
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.seek(9.9);
        r.tap(act::CUE);
        assert!(near(r.cue(), 10.0));
    }

    #[test]
    fn cue_held_on_the_cue_point_previews_and_goes_back() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.seek(2.0);
        r.tap(act::CUE); // the cue point at 2 s
        r.press(act::CUE);
        assert!(r.playing() && r.s.deck.previewing);
        r.pump(30);
        assert!(r.at() > 2.1, "previewing plays on: {}", r.at());
        r.press(act::CUE); // a second press while held (the GUI's and a controller's): ignored
        assert!(r.playing());
        r.release(act::CUE);
        assert!(!r.playing() && !r.s.deck.previewing);
        assert!(near(r.at(), 2.0));
    }

    #[test]
    fn play_while_cue_is_held_plays_on() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.press(act::CUE); // on the cue point (the start): previewing
        r.tap(act::PLAY_PAUSE);
        assert!(r.s.deck.latched);
        r.tap(act::PLAY_PAUSE); // again: no change
        assert!(r.playing() && r.s.deck.latched);
        r.release(act::CUE);
        assert!(r.playing() && !r.s.deck.previewing, "latched: plays on");
    }

    #[test]
    fn cue_while_playing_goes_back_to_it_and_stops() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.seek(1.0);
        r.tap(act::CUE);
        r.tap(act::PLAY_PAUSE);
        r.pump(50);
        assert!(r.at() > 1.3);
        r.press(act::CUE);
        assert!(!r.playing() && near(r.at(), 1.0));
        r.release(act::CUE);
        assert!(!r.playing() && near(r.at(), 1.0));
    }

    #[test]
    fn play_pause_stop_and_track_start() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.seek(3.0);
        r.tap(act::CUE); // the cue point at 3 s
        r.tap(act::PLAY_PAUSE);
        assert!(r.playing());
        r.pump(50);
        r.tap(act::PLAY_PAUSE);
        let paused = r.at();
        assert!(!r.playing() && paused > 3.2, "paused where it was heard: {paused}");
        r.tap(act::PLAY_PAUSE);
        r.pump(10);
        r.tap(act::TRACK_START);
        assert!(r.playing(), "back to the start, playing on");
        r.tap(act::STOP);
        assert!(!r.playing() && near(r.at(), 0.0) && near(r.cue(), 3.0), "stopped at the start, the cue point kept");
    }

    #[test]
    fn call_moves_the_playhead_and_the_cue_point_while_stopped() {
        let mut r = Rig::new(10.0, true, &[2.0, 4.0], &[]);
        r.tap(act::CALL_NEXT);
        assert!(near(r.at(), 2.0) && near(r.cue(), 2.0));
        r.tap(act::CALL_NEXT);
        assert!(near(r.at(), 4.0) && near(r.cue(), 4.0));
        r.tap(act::CALL_NEXT); // none after: stays
        assert!(near(r.at(), 4.0));
        r.tap(act::CALL_PREVIOUS);
        assert!(near(r.at(), 2.0) && near(r.cue(), 2.0));
        r.s.deck.call_at(&mut r.s.engine, 20.0 * SEC); // past the end: the end
        assert!(near(r.cue(), 10.0));
        r.tap(act::CALL_PREVIOUS);
        r.tap(act::PLAY_PAUSE);
        assert!(r.playing());
        r.tap(act::CALL_NEXT); // playing: ignored
        r.s.deck.call_at(&mut r.s.engine, 2.0 * SEC);
        assert!(near(r.cue(), 4.0));
    }

    #[test]
    fn beat_and_bar_steps_while_stopped() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.seek(1.2);
        r.tap(act::BEAT_FORWARD);
        assert!(near(r.at(), 1.5));
        r.tap(act::BEAT_BACK);
        assert!(near(r.at(), 1.0));
        r.tap(act::BAR_FORWARD);
        assert!(near(r.at(), 2.0));
        r.tap(act::BAR_BACK);
        assert!(near(r.at(), 0.0));
        r.tap(act::BAR_BACK); // none before: stays
        assert!(near(r.at(), 0.0));
    }

    #[test]
    fn lamps_follow_the_state() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        // stopped on the cue point: PLAY blinks, CUE lit
        assert_eq!((r.lamps(BLINK_ON), r.lamps(BLINK_OFF)), ((true, true), (false, true)));
        // stopped off it: both blink
        r.seek(1.2);
        assert_eq!((r.lamps(BLINK_ON), r.lamps(BLINK_OFF)), ((true, true), (false, false)));
        // playing: both lit
        r.tap(act::PLAY_PAUSE);
        assert_eq!((r.lamps(BLINK_ON), r.lamps(BLINK_OFF)), ((true, true), (true, true)));
        r.tap(act::STOP);
        r.press(act::CUE); // previewing: both lit
        assert_eq!(r.lamps(BLINK_OFF), (true, true));
    }

    #[test]
    fn cue_at_the_tracks_end_does_not_preview() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.seek(10.0);
        r.tap(act::CUE); // the cue point at the end
        r.press(act::CUE);
        assert!(!r.playing() && !r.s.deck.previewing);
    }

    #[test]
    fn a_new_track_clears_the_cue_point_and_the_preview() {
        let mut r = Rig::new(10.0, true, &[2.0], &[3.0]);
        r.seek(2.0);
        r.tap(act::CUE);
        r.press(act::CUE);
        r.s.deck.new_track();
        assert!(!r.s.deck.previewing && near(r.cue(), 0.0));
        assert!(!r.s.deck.jumpcue_set(0) && r.s.deck.cue_points.is_empty());
    }

    #[test]
    fn the_track_end_plays_on() {
        let mut r = Rig::new(1.0, true, &[], &[]);
        r.seek(0.8);
        r.tap(act::PLAY_PAUSE);
        r.pump(60);
        assert!(r.playing(), "silence after the end, still playing");
        assert_eq!(r.s.engine.finished_count, 1);
        r.seek(0.2); // moved back: plays again
        r.pump(10);
        assert!(r.playing() && r.at() > 0.2 && r.at() < 0.5, "{}", r.at());
    }

    #[test]
    fn jumpcue_stopped_moves_the_playhead() {
        let mut r = Rig::new(10.0, true, &[], &[6.0]);
        r.seek(1.0);
        r.tap(act::CUE);
        r.tap(act::JUMP_A);
        assert!(near(r.at(), 6.0) && near(r.cue(), 1.0), "the cue point kept");
        r.tap(act::JUMP_A + 1); // B not set: nothing
        assert!(near(r.at(), 6.0));
    }

    #[test]
    fn jumpcue_playing_is_armed_on_the_next_beats_and_jumps() {
        let mut r = Rig::new(10.0, true, &[], &[6.0]);
        r.tap(act::PLAY_PAUSE);
        r.tap(act::JUMP_A);
        assert!(r.s.engine.jump_armed().is_some_and(|d| near(d, 6.0 * SEC)));
        let lit = r.s.deck.lights(&r.s.engine, BLINK_OFF);
        assert_eq!(lit & 1, 0, "the armed pad blinks");
        r.tap(act::JUMP_A); // pressed again: kept as it is
        assert!(r.s.deck.armed.is_some());
        r.pump(80); // past the first beat (0.5 s) and its fade
        assert_eq!(r.s.engine.jumped_count, 1);
        assert!(r.s.deck.armed.is_none() && r.s.deck.landing.is_some());
        assert!(r.at() > 6.0 && r.at() < 6.5, "landed: {}", r.at());
    }

    #[test]
    fn jumpcue_armed_is_dropped_when_playback_stops() {
        let mut r = Rig::new(10.0, true, &[], &[6.0]);
        r.tap(act::PLAY_PAUSE);
        r.tap(act::JUMP_A);
        r.tap(act::PLAY_PAUSE);
        r.pump(1);
        assert!(r.s.deck.armed.is_none() && r.s.engine.jump_armed().is_none());
    }

    #[test]
    fn tempo_range_keeps_the_tempo_inside() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.s.deck.set_tempo_range(&mut r.s.engine, 16);
        r.s.deck.set_tempo(&mut r.s.engine, 1.12);
        assert!(near(r.s.engine.factor(), 1.12));
        r.s.deck.set_tempo_range(&mut r.s.engine, 10);
        assert!(near(r.s.engine.factor(), 1.10));
        r.tap(act::TEMPO_RANGE); // 10 -> 16 (kept)
        assert_eq!(r.s.deck.tempo_range, 16);
        r.tap(act::TEMPO_RANGE); // -> WIDE
        r.s.deck.set_tempo(&mut r.s.engine, 0.0);
        assert!(near(r.s.engine.factor(), 0.0), "WIDE: down to 0");
        r.tap(act::TEMPO_RANGE); // -> 6
        assert_eq!(r.s.deck.tempo_range, 6);
        assert!(near(r.s.engine.factor(), 0.94));
        r.s.deck.set_tempo(&mut r.s.engine, f64::NAN);
        assert!(near(r.s.engine.factor(), 1.0));
        r.s.deck.set_tempo_range(&mut r.s.engine, 7); // not a range: WIDE
        assert_eq!(r.s.deck.tempo_range, 100);
    }

    #[test]
    fn key_shift_by_semitones_within_six_kept_for_the_next_track() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        for _ in 0..8 {
            r.tap(act::KEY_UP);
        }
        assert_eq!(r.s.engine.key_shift(), 6.0, "+6 at most");
        r.tap(act::KEY_DOWN);
        assert_eq!(r.s.engine.key_shift(), 5.0);
        r.tap(act::KEY_SET); // -6
        assert_eq!(r.s.engine.key_shift(), -6.0);
        r.tap(act::KEY_DOWN);
        assert_eq!(r.s.engine.key_shift(), -6.0, "-6 at least");
        r.tap(act::KEY_SET + 6 + 3);
        assert_eq!(r.s.engine.key_shift(), 3.0);
        // played: the tempo kept (the input at the speed), MT off as on
        r.tap(act::PLAY_PAUSE);
        let before = r.at();
        r.pump(100);
        assert!((r.at() - before - 1.0).abs() < 0.1, "{}", r.at() - before);
        r.tap(act::KEY_RESET);
        assert_eq!(r.s.engine.key_shift(), 0.0);
        r.tap(act::KEY_UP);
        r.s.engine.set_track(Some(Pcm::owned(vec![0.0; 2 * 48000], 2)), 2);
        assert_eq!(r.s.engine.key_shift(), 1.0, "the next track at the same shift");
    }

    #[test]
    fn key_shift_any_fraction_kept_by_the_semitone_steps() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.s.engine.set_key_shift(1.25);
        r.tap(act::KEY_UP);
        assert_eq!(r.s.engine.key_shift(), 2.25, "a semitone up, the fraction kept");
        r.tap(act::KEY_DOWN);
        r.tap(act::KEY_DOWN);
        assert_eq!(r.s.engine.key_shift(), 0.25);
        r.tap(act::KEY_DOWN);
        assert_eq!(r.s.engine.key_shift(), -0.75, "through 0");
        r.s.engine.set_key_shift(5.5);
        r.tap(act::KEY_UP);
        assert_eq!(r.s.engine.key_shift(), 5.5, "a semitone more leaves the range: it stays in tune");
        r.tap(act::KEY_SET + 6 + 2);
        assert_eq!(r.s.engine.key_shift(), 2.0, "straight to a shift: that shift");
        r.tap(act::KEY_FINE_UP);
        assert_eq!(r.s.engine.key_shift(), 2.05);
        r.tap(act::KEY_FINE_DOWN);
        r.tap(act::KEY_FINE_DOWN);
        assert_eq!(r.s.engine.key_shift(), 1.95);
        r.s.engine.set_key_shift(99.0);
        assert_eq!(r.s.engine.key_shift(), 6.0, "held to the range");
        r.s.engine.set_key_shift(f64::NAN);
        assert_eq!(r.s.engine.key_shift(), 6.0, "not a number: left as it is");
        r.tap(act::KEY_RESET);
        assert_eq!(r.s.engine.key_shift(), 0.0);
    }

    #[test]
    fn key_fader_the_middle_the_tracks_own_key() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        let fader = |r: &mut Rig, value: u32, top: f64| {
            r.s.deck.midi_value(&mut r.s.engine, act::KEY_FADER, (value, top), 0, 0, clock::now());
            r.s.engine.key_shift()
        };
        assert_eq!(fader(&mut r, 96, 127.0), 3.0);
        assert_eq!(fader(&mut r, 64, 127.0), 0.0);
        assert_eq!(fader(&mut r, 0, 127.0), -6.0);
        assert_eq!(fader(&mut r, 8192, 16383.0), 0.0, "14 bits");
    }

    impl Rig {
        /// ``blocks`` of 10 ms as the device heard them (the left channel), ``between`` before each.
        fn heard(&mut self, blocks: usize, mut between: impl FnMut(usize, &mut Engine)) -> Vec<f32> {
            let mut all = Vec::new();
            for k in 0..blocks {
                between(k, &mut self.s.engine);
                self.s.engine.tick();
                self.ring.fill(&mut self.out, &mut self.cb, 0.0);
                self.s.deck.tick(&mut self.s.engine);
                all.extend(self.out.chunks(2).map(|f| f[0]));
            }
            all
        }
    }

    /// The largest step between two samples: the rig's track, a sine of 0.1 at 0.05 rad a sample, steps 0.005 at
    /// most; a click steps many times that.
    fn largest_step(x: &[f32]) -> f32 {
        x.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0f32, f32::max)
    }

    #[test]
    fn tempo_moved_through_unity_without_a_click() {
        // up from -4 % through 100 % (MT on: from the stream to the original there and back) at a few speeds, landing
        // on it exactly and staying a block or a few; the stream's frames then made at the tempos before
        for mt in [false, true] {
            for (inc, dwell) in [(0.0005f64, 0usize), (0.001, 0), (0.002, 0), (0.0005, 3), (0.003, 1), (0.004, 2)] {
                let mut r = Rig::new(20.0, false, &[], &[]);
                r.s.engine.set_timestretch(mt);
                r.s.engine.set_tempo(0.96);
                r.tap(act::PLAY_PAUSE);
                let steady = largest_step(&r.heard(100, |_, _| ())[24000..]);
                let below = (0.04 / inc).round() as usize;
                let moved = r.heard(2 * below + dwell + 20, |k, e| {
                    e.set_tempo(if k <= below { 0.96 + inc * k as f64 } else if k <= below + dwell { 1.0 }
                                else { (1.0 + inc * (k - below - dwell) as f64).min(1.04) });
                });
                let step = largest_step(&moved);
                assert!(step < 1.5 * steady, "MT {mt}, {inc} a block, {dwell} at 100 %: a step of {step} against {steady}");
            }
        }
    }

    #[test]
    fn tempo_reset_without_a_click() {
        // RESET from a tempo straight to 100 %, MT off (varispeed to the samples) and on (the stream to the original),
        // and back off it again by the fader
        let mut failed = Vec::new();
        for key in [0.0f64, 2.0, -3.0] {
            for mt in [false, true] {
                for tempo in [0.84f64, 0.92, 0.96, 0.99, 1.01, 1.04, 1.08, 1.16] {
                    for at in [10usize, 37, 61] {
                        let mut r = Rig::new(20.0, false, &[], &[]);
                        r.s.engine.set_timestretch(mt);
                        r.s.engine.set_key_shift(key);
                        r.s.engine.set_tempo(tempo);
                        r.tap(act::PLAY_PAUSE);
                        let steady = largest_step(&r.heard(100, |_, _| ())[24000..]);
                        let reset = r.heard(at + 30, |k, e| if k == at { r_reset(e) });
                        if !mt && key == 0.0 {
                            assert!(!r.s.engine.stream_heard(), "MT off, key 0: the original, varispeed to unity");
                        }
                        let step = largest_step(&reset);
                        if step >= 1.5 * steady {
                            failed.push(format!("key {key}, MT {mt}, from {tempo} at block {at}: {:.1}x", step / steady));
                        }
                        // no dip either: the stream and the original crossfaded out of phase cancel (5 ms levels)
                        let level = |x: &[f32]| x.chunks(240).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt())
                            .fold(f32::MAX, f32::min);
                        let low = level(&reset[480 * (at - 2)..reset.len() - 480]);
                        if low < 0.8 * 0.1 / 2f32.sqrt() {
                            failed.push(format!("key {key}, MT {mt}, from {tempo} at block {at}: level down to {:.2}",
                                                low / (0.1 / 2f32.sqrt())));
                        }
                    }
                }
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    fn r_reset(e: &mut Engine) {
        e.set_tempo(1.0);
    }

    /// (run by hand: MIXLYZER_RESET_PCM, raw f32 stereo 48 kHz files separated by ';') RESET from a tempo with MT on,
    /// on real music: the stream held to agree against let go at once; each case's lowest 5 ms level against the
    /// original's at the same place over the second after, and how long the stream was heard on.
    #[test]
    #[ignore]
    fn tempo_reset_on_real_music() {
        let Ok(files) = std::env::var("MIXLYZER_RESET_PCM") else { return };
        for (i, file) in files.split(';').enumerate() {
            let bytes = std::fs::read(file).expect("the PCM file");
            let pcm: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            for tempo in [0.94f64, 1.06] {
                for start in [30.0f64, 75.0] {
                    let mut line = format!("track {i}, from {tempo} at {start} s:");
                    for no_hold in [true, false] {
                        let mut r = Rig::new(0.0, false, &[], &[]);
                        r.s.engine.set_track(Some(Pcm::owned(pcm.clone(), 2)), 1);
                        r.s.engine.no_hold = no_hold;
                        r.s.engine.set_timestretch(true);
                        r.s.engine.set_tempo(tempo);
                        r.seek(start);
                        r.tap(act::PLAY_PAUSE);
                        r.heard(300, |_, _| ());
                        r.s.engine.fade_log.clear();
                        let mut held = 0;
                        r.heard(900, |k, e| {
                            if k == 0 { e.set_tempo(1.0) }
                            if k > 0 && e.stream_heard() { held = k }
                        });
                        let r_fade = r.s.engine.fade_log.iter().cloned().fold(f64::MAX, f64::min);
                        // the fade's middle, the two at one level: sqrt((1 + r) / 2)
                        let mid = 10.0 * ((1.0 + r_fade.max(-1.0)) / 2.0).log10();
                        line += &format!("  {} r {:.2} ({:.1} dB), {} ms", if no_hold { "at once" } else { "held" },
                                         r_fade, mid, held * 10);
                    }
                    println!("{line}");
                }
            }
        }
    }

    #[test]
    fn key_moved_continuously_through_0_without_a_click() {
        // MT off (the stretchers made and let go there) and on, at the track's tempo and off it
        for (mt, tempo) in [(false, 1.0), (true, 1.0), (false, 1.06), (true, 1.06)] {
            let mut r = Rig::new(20.0, false, &[], &[]);
            r.s.engine.set_timestretch(mt);
            r.s.engine.set_tempo(tempo);
            r.tap(act::PLAY_PAUSE);
            let steady = largest_step(&r.heard(100, |_, _| ())[24000..]);
            // over a semitone either way in 1 cent to 3 cent steps a block, through 0 again and again
            let moved = r.heard(600, |k, e| {
                let at = k as f64 / 100.0;
                e.set_key_shift((at * std::f64::consts::TAU / 2.0).sin() * 1.1);
            });
            let step = largest_step(&moved);
            assert!(step < 1.5 * steady, "MT {mt}, tempo {tempo}: a step of {step} against {steady}");
            let level = moved.iter().map(|v| v.abs()).fold(0f32, f32::max);
            assert!(level < 0.125, "MT {mt}, tempo {tempo}: {level}");
        }
    }

    /// The semitones of the rig's sine heard in ``block`` (its zero crossings) at ``speed``.
    fn semitones_heard(block: &[f32], speed: f64) -> f64 {
        let t: Vec<f64> = block.windows(2).enumerate()
            .filter(|(_, w)| (w[0] < 0.0) != (w[1] < 0.0) && w[0] != w[1])
            .map(|(i, w)| i as f64 + w[0] as f64 / (w[0] - w[1]) as f64)
            .collect();
        if t.len() < 3 {
            return f64::NAN;
        }
        let period = 2.0 * (t[t.len() - 1] - t[0]) / (t.len() - 1) as f64;
        12.0 * (std::f64::consts::TAU / period / (0.05 * speed)).log2()
    }

    /// How near the key semitones_heard finds a steady key (its reading of a block wobbles a few cents, more far off).
    fn pitch_tolerance(key: f64) -> f64 {
        if key.abs() > 3.0 { 0.07 } else { 0.03 }
    }

    /// The deck played 100 blocks at ``tempo`` (MT ``mt``), then 600 more with ``moves`` before each: per block, the
    /// frame the device read last (ms) and the semitones heard.
    fn key_run(mt: bool, tempo: f64, moves: &dyn Fn(usize, &mut Engine)) -> (Vec<f64>, Vec<f64>) {
        let mut r = Rig::new(12.0, false, &[], &[]);
        r.s.engine.set_timestretch(mt);
        r.s.engine.set_tempo(tempo);
        r.tap(act::PLAY_PAUSE);
        r.heard(100, |_, _| ());
        let (mut at, mut semitones) = (vec![], vec![]);
        for k in 0..600 {
            let block = r.heard(1, |_, e| moves(k, e));
            at.push(r.s.engine.frame_read_last() / SEC * 1000.0); // (not by the clock: a busy machine moves it)
            semitones.push(semitones_heard(&block, 1.0));
        }
        (at, semitones)
    }

    /// The largest distance (ms) between two runs' places, block by block.
    fn beat_apart(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn a_key_step_keeps_the_beat_all_along() {
        // against the deck left alone, at every block (a stream's pitch changed in place, its frames made ahead read
        // at the new ratio, ran the beat up to 40 ms off, then pulled it back by a tempo 3 % off): MT off and on, a
        // first shift from the original, at a tempo of its own, from one key to another; the key heard within 200 ms
        // (in place: the stretcher's look-ahead, HQ's 100 ms, and the rig's 40 ms buffer) and kept
        for (mt, tempo) in [(true, 1.0), (false, 1.0), (true, 1.06), (false, 1.06)] {
            let (alone, heard0) = key_run(mt, tempo, &|_, _| ());
            let base = heard0[300];
            for (first, second) in [(1.0, 3.0), (-2.0, 2.0), (6.0, -6.0), (0.05, 0.0)] {
                let (at, heard) = key_run(mt, tempo, &|k, e| match k {
                    0 => e.set_key_shift(first),
                    300 => e.set_key_shift(second),
                    _ => (),
                });
                let apart = beat_apart(&at, &alone);
                assert!(apart < 0.1, "MT {mt}, tempo {tempo}, {first} -> {second}: {apart} ms off");
                for (from, key) in [(0, first), (300, second)] {
                    let on = |v: &f64| (v - base - key).abs() < pitch_tolerance(key);
                    assert!(heard[from + 20..from + 300].iter().all(on),
                            "MT {mt}, tempo {tempo}: {key} not heard 200 ms on ({:?})", &heard[from..from + 25]);
                }
            }
        }
    }

    #[test]
    fn a_key_knob_turned_keeps_the_beat_and_is_followed() {
        // turned on and on (a semitone either way over 3 s, then the whole range over 2 s): followed in place, the beat
        // as the deck left alone's at every block; let go, its key heard within 220 ms
        for (mt, tempo) in [(true, 1.0), (false, 1.0), (true, 1.06), (false, 1.06)] {
            let (alone, heard0) = key_run(mt, tempo, &|_, _| ());
            let base = heard0[300];
            for (amp, period) in [(1.0, 300.0), (6.0, 200.0)] {
                let knob = |k: usize| (k as f64 / period * std::f64::consts::TAU).sin() * amp;
                let (at, heard) = key_run(mt, tempo, &|k, e| if k <= 350 { e.set_key_shift(knob(k)) });
                let apart = beat_apart(&at, &alone);
                assert!(apart < 0.1, "MT {mt}, tempo {tempo}, +-{amp}: {apart} ms off");
                let last = knob(350);
                assert!(heard[372..].iter().all(|v| (v - base - last).abs() < pitch_tolerance(last)),
                        "MT {mt}, tempo {tempo}, +-{amp}: {last} not heard after the knob ({:?})", &heard[350..375]);
                // while it turns: the knob's value at most a quarter of a second before (the frames made ahead read
                // at their own ratio: HQ's 100 ms of look-ahead is 140 ms of output at -6, and the rig's buffer), or
                // between two of its values a block apart (a block heard over the frames of both: 0.19 semitones a
                // block at the most here)
                let behind = (100..350).filter(|&k| {
                    let v = heard[k] - base;
                    !(1..=25).any(|d| k >= d && {
                        let (a, b) = (knob(k - d), knob(k - d + 1));
                        v > a.min(b) - 0.05 && v < a.max(b) + 0.05
                    })
                }).count();
                assert!(behind < 50, "MT {mt}, tempo {tempo}, +-{amp}: {behind} blocks off the knob");
            }
        }
    }

    #[test]
    fn the_stretch_profile_is_taken_with_no_track_only() {
        // made again at the profile while no track is loaded (the engine's start: the client's settings come before
        // the track); with one, left for the next start (no stream made while the deck may play)
        let mut r = Rig::new(0.0, false, &[], &[]);
        r.s.engine.set_stretch_profile(Profile::Xll);
        assert_eq!(r.s.engine.stretch_profile(), Profile::Xll);
        let n = (12.0 * SEC) as usize;
        let pcm: Vec<f32> = (0..2 * n).map(|i| 0.1 * ((i / 2) as f32 * 0.05).sin()).collect();
        r.s.engine.set_track(Some(Pcm::owned(pcm, 2)), 1);
        r.s.engine.set_stretch_profile(Profile::Hq);
        assert_eq!(r.s.engine.stretch_profile(), Profile::Xll);
        // and it plays: a key at a tempo with MT on, at the tempo
        r.s.engine.set_timestretch(true);
        r.s.engine.set_tempo(1.06);
        r.s.engine.set_key_shift(2.0);
        r.tap(act::PLAY_PAUSE);
        r.heard(100, |_, _| ());
        let before = r.s.engine.frame_read_last();
        r.heard(100, |_, _| ());
        let step = (r.s.engine.frame_read_last() - before) / (100.0 * 480.0);
        assert!((step - 1.06).abs() < 1e-3, "a step of {step}");
    }

    #[test]
    fn key_stepped_to_0_and_back_without_a_click() {
        // the buttons' steps, a semitone at once, MT off: from the original, back to it, and from it again
        let mut r = Rig::new(20.0, false, &[], &[]);
        r.tap(act::PLAY_PAUSE);
        let steady = largest_step(&r.heard(100, |_, _| ())[24000..]);
        for code in [act::KEY_UP, act::KEY_RESET, act::KEY_UP, act::KEY_DOWN] {
            r.tap(code);
            let step = largest_step(&r.heard(50, |_, _| ()));
            assert!(step < 1.5 * steady, "after {code}: a step of {step} against {steady}");
        }
        // back at 0: the original heard again (the stream its shadow), once the stream agrees with it or its hold is
        // over (a sine has no attack to take the original's phases at)
        r.heard(hold_blocks(), |_, _| ());
        assert!(!r.s.engine.stream_heard(), "MT off, the key at 0: the original heard");
    }

    /// The blocks the stream no longer wanted may be heard on (Engine::STREAM_HOLD_SEC) and its fade after.
    fn hold_blocks() -> usize {
        (Engine::STREAM_HOLD_SEC * 100.0) as usize + 10
    }

    /// The rig's track's samples (Rig::new's) from frame ``at``, ``n`` of them.
    fn rig_track(at: usize, n: usize) -> Vec<f32> {
        (2 * at..2 * (at + n)).map(|i| 0.1 * ((i / 2) as f32 * 0.05).sin()).collect()
    }

    /// The blocks queued since the log was last taken that were the original at unity, each against the track's
    /// samples from the frame nearest its place: (blocks, the largest difference).
    fn unity_blocks_against_the_track(r: &mut Rig) -> (usize, f32) {
        let log = std::mem::take(&mut r.s.engine.queued_log);
        let mut worst = 0f32;
        let mut count = 0;
        for (_, at, _, out) in log.iter().filter(|b| b.2 == 1.0 && b.1 >= 0.0) {
            let track = rig_track((at + 0.5).floor() as usize, out.len() / 2);
            worst = out.iter().zip(&track).map(|(a, b)| (a - b).abs()).fold(worst, f32::max);
            count += 1;
        }
        (count, worst)
    }

    #[test]
    fn at_unity_the_original_is_heard_as_it_is() {
        // MT on and off, the stream running behind it (the shadow), and after the key moved and came back (the place
        // between frames then: the frame nearest, never interpolated)
        for mt in [false, true] {
            let mut r = Rig::new(20.0, false, &[], &[]);
            r.s.engine.set_timestretch(mt);
            r.tap(act::PLAY_PAUSE);
            r.heard(5, |_, _| ());
            r.s.engine.queued_log.clear(); // the start's fade
            r.heard(100, |_, _| ());
            let (blocks, worst) = unity_blocks_against_the_track(&mut r);
            assert!(blocks > 50 && worst == 0.0, "MT {mt}: {blocks} blocks, {worst} off");
            r.s.engine.set_key_shift(1.0);
            r.heard(100, |_, _| ());
            assert!(r.s.engine.stream_heard(), "MT {mt}: the key shifted, the stream");
            r.s.engine.set_key_shift(0.0);
            r.heard(hold_blocks(), |_, _| ()); // the stream held to agree (a sine never does), the fade back
            r.s.engine.queued_log.clear();
            r.heard(100, |_, _| ());
            assert!(!r.s.engine.stream_heard(), "MT {mt}: the key back at 0, the original");
            let (blocks, worst) = unity_blocks_against_the_track(&mut r);
            assert!(blocks > 50 && worst == 0.0, "MT {mt}, the key back: {blocks} blocks, {worst} off");
        }
    }

    /// The speed of each block queued since the log was last taken (input frames per output frame, where its frames
    /// are heard from: a stream warming up reads the original at unity, then catches up).
    fn queued_speeds(r: &mut Rig) -> Vec<f64> {
        std::mem::take(&mut r.s.engine.queued_log).iter().map(|b| b.2).collect()
    }

    #[test]
    fn a_tempo_moved_from_unity_with_mt_on_is_the_tempo_at_once() {
        // the stream already running at unity (the shadow): its frames made ahead at unity heard (the stretcher's
        // own lag, as between two tempos: 3 blocks), not a warm-up reading the original at unity after them (5 here)
        let mut r = Rig::new(20.0, false, &[], &[]);
        r.s.engine.set_timestretch(true);
        r.tap(act::PLAY_PAUSE);
        r.heard(100, |_, _| ());
        r.s.engine.queued_log.clear();
        r.s.engine.set_tempo(1.06);
        let heard = r.heard(20, |_, _| ());
        let speeds = queued_speeds(&mut r);
        let at_unity = speeds.iter().take_while(|&&s| (s - 1.0).abs() < 1e-3).count();
        assert!(at_unity <= 3, "{at_unity} blocks at unity: {speeds:?}");
        assert!(r.s.engine.stream_heard());
        let level = heard.iter().map(|v| v.abs()).fold(0f32, f32::max);
        assert!(level < 0.125, "{level}");
    }

    #[test]
    fn mt_switched_at_a_tempo_keeps_the_tempo_without_a_click() {
        // MT off at +5 % (the original, varispeed; the shadow joined behind it), then on and off again; and the same
        // after a seek (the shadow joined again from there)
        for seek in [false, true] {
            let mut r = Rig::new(20.0, false, &[], &[]);
            r.s.engine.set_tempo(1.05);
            r.tap(act::PLAY_PAUSE);
            let steady = largest_step(&r.heard(100, |_, _| ())[24000..]);
            if seek {
                r.seek(8.0);
                r.heard(40, |_, _| ()); // the join JOIN_LEAD_SEC on, its stream prepared meanwhile
            }
            for mt in [true, false] {
                r.s.engine.queued_log.clear();
                r.s.engine.set_timestretch(mt);
                let heard = r.heard(20, |_, _| ());
                // every block at the tempo (a warm-up read the original at unity, then caught up at +8 %)
                let speeds = queued_speeds(&mut r);
                let off = speeds.iter().map(|s| (s - 1.05).abs()).fold(0.0, f64::max);
                assert!(off < 0.003, "seek {seek}, MT {mt}: {speeds:?}");
                assert_eq!(r.s.engine.stream_heard(), mt, "seek {seek}, MT {mt}");
                let step = largest_step(&heard);
                assert!(step < 1.5 * steady, "seek {seek}, MT {mt}: a step of {step} against {steady}");
            }
        }
    }

    impl Rig {
        /// The jog turned ``ticks`` with SHIFT (its search), then a tick.
        fn search(&mut self, ticks: i32) {
            self.s.deck.midi_value(&mut self.s.engine, act::JOG_SEARCH, (0, 127.0), ticks, 0, clock::now());
            self.s.deck.tick(&mut self.s.engine);
        }
    }

    #[test]
    fn jog_search_steps_by_bars_while_stopped() {
        let mut r = Rig::new(10.0, true, &[], &[]); // a bar: 2 s
        r.seek(1.2);
        r.search(90); // an eighth of a turn: a bar on, as One bar forward
        assert!(near(r.at(), 2.0), "{}", r.at());
        r.search(45);
        assert!(near(r.at(), 2.0), "half a bar's turn: not yet");
        r.search(45);
        assert!(near(r.at(), 4.0), "{}", r.at());
        r.search(-180);
        assert!(near(r.at(), 0.0), "two bars back: {}", r.at());
    }

    #[test]
    fn jog_search_while_playing_steps_bars_in_a_row() {
        let mut r = Rig::new(20.0, true, &[], &[]);
        r.seek(1.0);
        r.tap(act::PLAY_PAUSE);
        r.pump(2);
        let from = r.at();
        for _ in 0..4 {
            r.search(90); // faster than the buffer is heard: each from the last step, not the playhead heard
        }
        r.pump(20);
        let moved = r.at() - from;
        assert!(r.playing() && moved > 8.0 && moved < 8.5, "4 bars on (8 s), the phase kept: {moved}");
    }

    #[test]
    fn play_after_cue_shows_the_cue_point_not_where_it_played() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.seek(1.0);
        r.tap(act::CUE); // the cue point at 1.0
        r.tap(act::PLAY_PAUSE);
        r.pump(100); // ~2.0
        r.tap(act::CUE); // back to the cue point, stopped
        r.pump(2);
        assert!(!r.playing() && near(r.at(), 1.0));
        r.tap(act::PLAY_PAUSE);
        for _ in 0..5 {
            // before the new audio is heard: still at the cue point (the flushed audio's ~2 s never shown)
            let (frame, _speed) = r.s.engine.display_frame(clock::now());
            assert!(r.at() >= 1.0 - 1e-6 && r.at() < 1.1 && frame / SEC < 1.1, "{} {}", r.at(), frame / SEC);
            r.pump(1);
        }
    }

    #[test]
    fn seeks_faster_than_the_ring_drains_never_overrun_it() {
        let mut r = Rig::new(20.0, true, &[], &[]);
        r.tap(act::PLAY_PAUSE);
        let most = r.s.engine.buffer_frames() as u64 + 2 * (SEC as u64 / 100);
        for k in 0..600 {
            r.seek(1.0 + 0.01 * k as f64); // a seek each tick, the device reading nothing between
            r.s.engine.tick();
            assert!(r.ring.level() <= most, "{} frames queued", r.ring.level());
        }
        r.pump(10);
        assert!(r.at() > 6.99 && r.at() < 7.2, "the last seek heard: {}", r.at());
    }

    #[test]
    fn a_track_unloaded_with_the_jog_held_lets_the_record_go_whole() {
        let mut r = Rig::new(10.0, true, &[], &[]);
        r.s.deck.midi_value(&mut r.s.engine, act::JOG_TOUCH, (127, 127.0), 0, 127, clock::now());
        assert!(r.s.deck.jog_held());
        assert_eq!(r.s.engine.platter_delay(), JOG_DELAY_SEC);
        crate::handle(&mut r.s, crate::ipc::op::UNLOAD, &2u32.to_le_bytes());   // the hand still on the jog
        assert!(!r.s.deck.jog_held());
        // a mouse's scratch after it: its samples followed at the mouse's delay, not the jog's
        assert_eq!(r.s.engine.platter_delay(), crate::dsp::Platter::DELAY);
    }

    /// Playing off unity with the time stretch (a seek then goes through the standby stretcher, prepared over a few
    /// ticks), heard about ``from`` s in.
    fn deferring_rig(from: f64) -> Rig {
        let mut r = Rig::new(20.0, false, &[], &[]);
        r.s.engine.set_timestretch(true);
        r.s.engine.set_tempo(1.06);
        r.seek(from);
        r.tap(act::PLAY_PAUSE);
        r.pump(30);
        r
    }

    #[test]
    fn a_seek_being_prepared_then_paused_stops_where_it_was_sent() {
        let mut r = deferring_rig(1.0);
        r.seek(8.0);
        r.tap(act::PLAY_PAUSE); // before the standby is ready
        r.pump(5);
        assert!(!r.playing() && near(r.at(), 8.0), "stopped at {}", r.at());
    }

    #[test]
    fn a_seek_being_prepared_then_the_record_grabbed_grabs_it_there() {
        let mut r = deferring_rig(1.0);
        r.seek(8.0);
        r.s.engine.grab(true, 0.0);
        assert!(near(r.s.engine.scratch_target() / SEC, 8.0), "grabbed at {}", r.s.engine.scratch_target() / SEC);
    }

    #[test]
    fn a_jump_reached_while_a_seek_is_prepared_leaves_the_seek_to_land() {
        let mut r = deferring_rig(1.0);
        let ahead = r.at() + 0.06; // the render head reaches it while the seek is being prepared
        r.s.engine.arm_jump(Some(ahead * SEC), 15.0 * SEC, true, vec![]);
        r.seek(8.0);
        r.pump(40);
        assert_eq!(r.s.engine.jumped_count, 0, "the jump from the place the seek left taken");
        assert!(r.at() > 8.0 && r.at() < 9.0, "the seek lost: heard at {}", r.at());
    }

    #[test]
    fn a_jump_reached_while_a_scrub_resumes_plays_on_at_the_tempo() {
        // the key shifted: the original's unity is off unity too (the stretcher plays it), so the standby is wanted
        let mut r = Rig::new(20.0, false, &[], &[]);
        r.s.engine.set_timestretch(true);
        r.s.engine.set_key_shift(2.0);
        r.s.engine.set_tempo(1.06);
        r.seek(6.0);
        r.tap(act::PLAY_PAUSE);
        r.pump(30);
        r.s.engine.set_scrubbing(true);
        r.pump(5);
        r.s.engine.set_scrubbing(false); // the tempo's stream prepared from a little ahead, unity up to it
        let ahead = r.at() + 0.08; // the render head reaches it before the resume point
        r.s.engine.arm_jump(Some(ahead * SEC), 1.0 * SEC, true, vec![]); // back, before the resume point
        r.pump(40);
        assert_eq!(r.s.engine.jumped_count, 1);
        let from = r.at();
        r.pump(100);
        let speed = r.at() - from; // a second heard
        assert!((speed - 1.06).abs() < 0.01, "after the jump: {speed} s a second (the tempo 1.06)");
    }

    impl Rig {
        /// ``blocks`` pumped, the device's output kept: the first frame above silence (s from now), if any.
        fn sound_from(&mut self, blocks: usize) -> Option<f64> {
            let frames = self.out.len() / 2;
            for b in 0..blocks {
                self.pump(1);
                if let Some(f) = self.out.chunks(2).position(|x| x[0].abs() > 1e-6 || x[1].abs() > 1e-6) {
                    return Some((b * frames + f) as f64 / SEC);
                }
            }
            None
        }
    }

    #[test]
    fn before_the_start_the_playhead_plays_silence_up_to_it() {
        let mut r = Rig::new(10.0, false, &[], &[]);
        r.seek(-0.5);
        assert!(near(r.at(), -0.5), "stands at {}", r.at());
        r.tap(act::PLAY_PAUSE);
        let sound = r.sound_from(100).expect("the track heard");
        assert!((sound - 0.5).abs() < 0.001, "the track's first frame heard {sound} s after play, not 0.5");
        r.pump(50);
        assert!((r.at() - 0.5).abs() < 0.02, "played on from its start: {}", r.at());
        r.seek(-30.0); // as far as LEAD_IN_SEC
        r.tap(act::PLAY_PAUSE);
        assert!(near(r.at(), -Engine::LEAD_IN_SEC), "{}", r.at());
    }

    #[test]
    fn before_the_start_with_the_time_stretch_the_stream_starts_with_the_track() {
        let mut r = Rig::new(10.0, false, &[], &[]);
        r.s.engine.set_timestretch(true);
        r.s.engine.set_tempo(1.06);
        r.seek(-0.3);
        r.pump(20); // stopped: the stream from the start prepared
        r.tap(act::PLAY_PAUSE);
        let sound = r.sound_from(100).expect("the track heard");
        assert!((sound - 0.3 / 1.06).abs() < 0.01, "heard {sound} s after play, not {}", 0.3 / 1.06);
        // a seek before the start while it plays (the standby's): silence, then the track again at the tempo
        r.pump(50);
        r.seek(-0.2);
        let switched = (0..60).any(|_| {
            r.pump(1);
            r.at() < 0.0 // its stream prepared a little each tick, then switched to
        });
        assert!(switched, "never before the start: {}", r.at());
        let from = r.at();
        r.pump(100);
        assert!((r.at() - from - 1.06).abs() < 0.02, "a second at the tempo: {} s", r.at() - from);
    }

    #[test]
    fn a_cue_point_is_never_set_before_the_start() {
        for beats in [false, true] {
            let mut r = Rig::new(10.0, beats, &[], &[]);
            r.seek(-1.0);
            r.tap(act::CUE);
            assert!(near(r.cue(), 0.0) && near(r.at(), 0.0), "beats {beats}: cue {} playhead {}", r.cue(), r.at());
        }
    }

    #[test]
    fn the_record_dragged_before_the_start_is_silent() {
        let mut r = Rig::new(10.0, false, &[], &[]);
        r.s.engine.grab(true, 0.0);
        r.s.engine.scratch_to(-30.0 * SEC, clock::now());
        assert!(near(r.s.engine.scratch_target() / SEC, -Engine::LEAD_IN_SEC));
        r.s.engine.grab(false, 0.0);
        r.seek(-1.0);
        r.s.engine.grab(true, 0.0);
        let now = clock::now();
        for k in 1..=40 {
            // the hand at twice the speed, back and forth, half a second before the start
            let to = -1.0 + 0.02 * if k <= 20 { k } else { 40 - k } as f64;
            r.s.engine.scratch_to(to * SEC, now + 0.01 * k as f64);
            assert!(r.sound_from(1).is_none(), "heard at {to} s, before the start");
        }
        r.s.engine.grab(false, 0.0);
        assert!(r.at() < 0.0, "let go before the start: {}", r.at());
    }

    /// Pulses (2 ms at 1 kHz every 0.25 s) played at ``from`` then moved to ``to`` at 2 s, MT ``mt``: each pulse's
    /// onset heard against the input frame the timeline says is heard there (ms; + the display ahead of the sound).
    fn pulse_offsets(mt: bool, from: f64, to: f64, key: f64) -> Vec<(f64, f64)> {
        let mut r = Rig::new(0.0, false, &[], &[]);
        let n = (12.0 * SEC) as usize;
        let every = (0.25 * SEC) as usize;
        let pcm: Vec<f32> = (0..n).flat_map(|i| {
            let k = i % every;
            let v = if k < 96 { 0.8 * ((k as f32) * 2.0 * std::f32::consts::PI / 48.0).sin() } else { 0.0 };
            [v, v]
        }).collect();
        r.s.engine.set_track(Some(Pcm::owned(pcm, 2)), 1);
        r.s.deck.new_track();
        r.s.engine.set_timestretch(mt);
        r.s.engine.set_key_shift(key);
        r.s.engine.set_tempo(from);
        r.tap(act::PLAY_PAUSE);
        r.pump(200);
        r.s.engine.set_tempo(to);
        r.pump(500);
        let log = std::mem::take(&mut r.s.engine.queued_log);
        let mut out = Vec::new();
        let mut segs = Vec::new();
        for (at, input, step, samples) in &log {
            segs.push((*at, *input, *step, (samples.len() / 2) as u64));
            out.extend(samples.iter().step_by(2).copied());
        }
        let first = segs.first().map(|s| s.0).unwrap_or(0);
        let mut found = Vec::new();
        let mut quiet = 0usize;
        for (k, v) in out.iter().enumerate() {
            if v.abs() > 0.05 && quiet > 2400 {
                let ring_k = first + k as u64;
                if let Some(&(s0, in0, step, _)) = segs.iter().rev().find(|s| s.0 <= ring_k) {
                    let shown = in0 + (ring_k - s0) as f64 * step;
                    let pulse = (shown / every as f64).round() * every as f64;
                    found.push((k as f64 / SEC, (shown - pulse) / SEC * 1000.0));
                }
                quiet = 0;
            }
            quiet = if v.abs() > 0.05 { 0 } else { quiet + 1 };
        }
        found
    }

    /// The timeline is the sound's: a tempo dropped with MT on, the stretcher's frames made at the old one and its
    /// catch-up after them put the sound well ahead of what the timeline (the screen's playhead, the metronome's
    /// clicks) said for a second or two (its schedule's positions); now the stretcher's own (Stretcher::last_content).
    /// The ~1.3 ms left is the stretched pulse's onset found early (its window's rise), before the change too.
    #[test]
    fn the_timeline_follows_the_sound_when_the_tempo_drops() {
        for (mt, from, to, key) in [(true, 1.0, 0.9, 0.0), (true, 1.0, 0.8, 0.0), (false, 1.0, 0.9, 0.0),
                                    (true, 1.02, 0.9, 0.0), (true, 0.9, 1.08, 0.0), (true, 1.0, 0.9, 2.0),
                                    (false, 1.0, 0.9, -1.0)] {
            let offs = pulse_offsets(mt, from, to, key);
            let line: Vec<String> = offs.iter().map(|(t, ms)| format!("{t:.2}:{ms:+.1}")).collect();
            println!("MT {mt} {from} -> {to} key {key}: {}", line.join(" "));
            assert!(offs.len() > 20, "pulses found: {}", offs.len());
            assert!(offs.iter().all(|(_, ms)| ms.abs() < 4.0), "MT {mt} {from} -> {to} key {key}: {}", line.join(" "));
        }
    }
}
