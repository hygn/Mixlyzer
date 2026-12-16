//! The key shift: the time stretch's stream (stretch.rs) at the tempo over the pitch ratio, read at the pitch
//! ratio (resample::read_at: a Kaiser-windowed sinc, anti-aliased when it reads faster): the tempo as asked, the pitch
//! moved by the ratio. ``Pitched`` is the stretcher with the same calls (render, prepare, prepare_step, the input
//! position); at a pitch of 1 it is the stretcher itself, sample for sample, until the pitch first moves; from then
//! on its stream goes through the reading (at 1 a plain copy where it falls on whole frames) until it starts again
//! (a seek, a jump, a stop: a new stream), so a key shift taken back to 0 while playing does not jump. The ratio may
//! change at every call: a key shift moved continuously is the same reading at the ratio of each moment.

use crate::resample::{self, ReadTables};
use crate::source::Src;
use crate::stretch::{Room, Stretcher};

/// The key shift's range in semitones (the deck's KEY - / + stop there).
pub const KEY_SHIFT_MAX: i32 = 6;

/// A key shift's pitch ratio (equal temperament; any fraction of a semitone).
pub fn key_ratio(semitones: f64) -> f64 {
    2f64.powf(semitones / 12.0)
}

pub struct Pitched {
    stretcher: Stretcher,
    ch: usize,
    pitch: f64,
    shifting: bool,
    // the stretched frames read from (interleaved), the read position in them, and where each chunk of them came
    // from: (its first frame here, its input position, input frames per frame; the same as heard: the
    // stretcher's content, Stretcher::last_content). In rooms made for them (``new``)
    fifo: Vec<f32>,
    read: f64,
    chunks: Vec<(f64, f64, f64, f64, f64)>,
    content: Option<(f64, f64)>, // the last render's output heard from: its first frame's, after it
    next_input: f64, // the stretcher's input position after the fifo's last frame
    ended: bool,     // the stretcher gave nothing more: the source's end
    expected: Option<f64>,
    on_time: f64,    // the input position the tempo alone would have reached since the reading began
    tables: ReadTables,
    positions: Vec<f64>, // a render's reading positions (made each render before)
}

impl Clone for Pitched {
    fn clone(&self) -> Pitched {
        Pitched {
            stretcher: self.stretcher.clone(),
            ch: self.ch,
            pitch: self.pitch,
            shifting: self.shifting,
            fifo: self.fifo.with_room(),
            read: self.read,
            chunks: self.chunks.with_room(),
            content: self.content,
            next_input: self.next_input,
            ended: self.ended,
            expected: self.expected,
            on_time: self.on_time,
            tables: self.tables.clone(),
            positions: self.positions.with_room(),
        }
    }

    /// The stream and its reading into this one's buffers, nothing allocated where both are of the
    /// same shape (channels, rate: Stretcher::clone_from); the reader's tables are the same (ReadTables::new's).
    fn clone_from(&mut self, source: &Pitched) {
        let Pitched {
            stretcher, ch, pitch, shifting, fifo, read, chunks, content, next_input, ended, expected, on_time,
            tables: _, positions: _,
        } = source;
        self.stretcher.clone_from(stretcher);
        self.ch = *ch;
        self.pitch = *pitch;
        self.shifting = *shifting;
        self.fifo.clone_from(fifo);
        self.read = *read;
        self.chunks.clone_from(chunks);
        self.content = *content;
        self.next_input = *next_input;
        self.ended = *ended;
        self.expected = *expected;
        self.on_time = *on_time;
    }
}

impl Pitched {
    // frames kept around the read position: the reader's reach (read_at's HALF frames either side, and one)
    const MARGIN: usize = 36;
    /// The most frames a render reads (the engine's most a render: its chunk, 2048, a start's fade, 10
    /// ms, and 512: Engine::block_frames_max, up to 153.6 kHz; 2048 alone, a start's first block with the key shifted
    /// grew the reading's positions on the deck's thread): the reading's buffers made for it; the stretched frames
    /// kept for a render at a ratio up to 2 (the key's range: 1.41), the read past ahead of their compaction (4096
    /// and the margin); the chunks a few renders' (each render's are let go once read past).
    const RENDER_MAX: usize = 4096;
    const FIFO_ROOM: usize = 4096 + 2 * Self::MARGIN + 4 + 2 * Self::RENDER_MAX;
    const CHUNKS_ROOM: usize = 256;
    const POSITION_EPS: f64 = 1e-4;
    // The stream's first frames from unity are the original (Stretcher's warm-up, about 240 ms), and read at the ratio
    // they run at the ratio, not the tempo: the pitch moves at once, the beat a little (+14 ms at +1, +71 ms at +6).
    // What that put it ahead or behind is taken back after it, by a tempo at most this far off, the pitch as it is:
    // in proportion below that, over CATCH_UP_FRAMES, so it settles on the tempo itself.
    const CATCH_UP_MAX: f64 = 0.03;
    const CATCH_UP_FRAMES: f64 = 4800.0;
    const ON_TIME_FRAMES: f64 = 0.25;

    pub fn new(channels: usize, sample_rate: u32) -> Pitched {
        Pitched {
            stretcher: Stretcher::new(channels, sample_rate),
            ch: channels,
            pitch: 1.0,
            shifting: false,
            fifo: Vec::with_capacity(Self::FIFO_ROOM * channels),
            read: 0.0,
            chunks: Vec::with_capacity(Self::CHUNKS_ROOM),
            content: None,
            next_input: 0.0,
            ended: false,
            expected: None,
            on_time: 0.0,
            tables: ReadTables::new(),
            positions: Vec::with_capacity(Self::RENDER_MAX),
        }
    }

    /// The pitch ratio of what is rendered from now on (1: as the stretcher plays it).
    pub fn set_pitch(&mut self, ratio: f64) {
        self.pitch = if ratio.is_finite() && ratio > 0.0 { ratio } else { 1.0 };
    }

    /// Made while the deck plays the original: the stretcher takes over from input ``pos`` as from its own unity
    /// (Stretcher::follow), without a jump.
    pub fn follow<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64) {
        let source: Src = source.into();
        self.stretcher.follow(source, pos);
    }

    pub fn expected_input_position(&self) -> Option<f64> {
        if self.shifting { self.expected } else { self.stretcher.expected_input_position() }
    }

    /// The input positions the last render's output was heard from (Stretcher::last_content).
    pub fn last_content(&self) -> Option<(f64, f64)> {
        if self.shifting { self.content } else { self.stretcher.last_content() }
    }

    /// The output frames until what is heard reaches input frame ``input`` (Stretcher::output_until);
    /// None while the key is shifted (its reading's own buffer between) or the original is heard.
    pub fn output_until(&self, input: f64) -> Option<f64> {
        if self.shifting { None } else { self.stretcher.output_until(input) }
    }

    /// Input frames per output frame the next call advances.
    pub fn input_step(&self, factor: f64) -> f64 {
        if self.shifting || self.pitch != 1.0 {
            self.stretcher.input_step(factor / self.pitch) * self.pitch
        } else {
            self.stretcher.input_step(factor)
        }
    }

    /// The track's detector table (stretch.rs DetectorTable), shared by the deck's stretchers.
    pub fn set_detector_table(&mut self, table: Option<std::sync::Arc<crate::stretch::DetectorTable>>) {
        self.stretcher.set_detector_table(table);
    }

    /// Its source a deck's stems' mix off the track's levels (stretch.rs set_stems_mixed).
    pub fn set_stems_mixed(&mut self, mixed: bool) {
        self.stretcher.set_stems_mixed(mixed);
    }

    /// The stream's source moved (stretch.rs rebase_source: a deck's stems mixed in its track's place).
    pub fn rebase_source(&mut self, from: Src, to: Src) {
        self.stretcher.rebase_source(from, to);
    }

    pub fn reset(&mut self) {
        self.stretcher.reset();
        self.restart(0.0);
        self.shifting = false;
        self.expected = None;
    }

    /// The reading begun anew from input ``pos`` (nothing stretched yet).
    fn restart(&mut self, pos: f64) {
        self.fifo.clear();
        self.chunks.clear();
        self.content = None;
        self.read = 0.0;
        self.next_input = pos;
        self.ended = false;
        self.on_time = pos;
    }

    /// A stream from input ``pos`` to be read later (Stretcher::prepare).
    pub fn prepare<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64, factor: f64) {
        let source: Src = source.into();
        self.shifting = self.pitch != 1.0;
        self.restart(pos);
        self.expected = Some(pos);
        self.stretcher.prepare(source, pos, if self.shifting { factor / self.pitch } else { factor });
    }

    /// Some of a prepared stream's work (Stretcher::prepare_step): true once its first ``count`` output frames can
    /// be read without more.
    pub fn prepare_step<'s>(&mut self, source: impl Into<Src<'s>>, count: usize) -> bool {
        let source: Src = source.into();
        let count = if self.shifting { (count as f64 * self.pitch).ceil() as usize + Self::MARGIN } else { count };
        self.stretcher.prepare_step(source, count)
    }

    /// An attack's restoration made this many frames a render beyond those the render reads
    /// (Stretcher::restore_frames).
    pub fn set_restore_frames(&mut self, frames: usize) {
        self.stretcher.restore_frames = frames;
    }

    /// The stream kept at unity too (Stretcher::keep_streaming: MT on).
    pub fn set_keep_streaming(&mut self, on: bool) {
        self.stretcher.keep_streaming = on;
    }

    /// (The tests) the stretcher streaming, warming up.
    #[cfg(test)]
    pub fn stream_state(&self) -> (bool, bool) {
        self.stretcher.stream_state()
    }

    /// (The trace) the part of the last render that took long (Stretcher::slow), taken.
    pub fn take_slow(&mut self) -> Option<&'static str> {
        self.stretcher.slow.take()
    }

    /// The stretcher's next frame made ahead (Stretcher::work_ahead): ``ahead`` output frames, the stretched
    /// stream's while the pitch is moved.
    pub fn work_ahead<'s>(&mut self, source: impl Into<Src<'s>>, ahead: i64) -> bool {
        let source: Src = source.into();
        let ahead = if self.shifting { (ahead as f64 * self.pitch).ceil() as i64 } else { ahead };
        self.stretcher.work_ahead(source, ahead)
    }

    /// Up to ``max_out`` frames from input ``pos`` at ``factor`` input frames per output frame, the pitch moved by
    /// the ratio set (Stretcher::render's contract).
    pub fn render<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64, factor: f64, max_out: usize) -> Vec<f32> {
        let source: Src = source.into();
        let mut out = Vec::new();
        self.render_into(source, pos, factor, max_out, &mut out);
        out
    }

    ///  ``render``'s frames into ``out`` (cleared first): nothing allocated while its room holds them
    /// (and a render reads RENDER_MAX frames at most).
    pub fn render_into<'s>(&mut self, source: impl Into<Src<'s>>, pos: f64, factor: f64, max_out: usize, out: &mut Vec<f32>) {
        let source: Src = source.into();
        out.clear();
        if !self.shifting {
            if self.pitch == 1.0 {
                self.stretcher.render_into(source, pos, factor, max_out, out);
                return;
            }
            self.shifting = true; // the stretcher's stream goes on (in sequence), read from here on
            self.restart(pos);
            self.expected = Some(pos);
        } else if self.expected.is_none_or(|e| (e - pos).abs() > Self::POSITION_EPS) {
            self.restart(pos); // not where the last call ended: a new stream
        }
        let frames = source.len() / self.ch;
        self.content = None;
        if max_out == 0 || !(factor > 0.0) || pos >= frames as f64 {
            return;
        }
        let ch = self.ch;
        let p = self.pitch;
        let ahead = pos - self.on_time;
        let catch_up = if ahead.abs() < Self::ON_TIME_FRAMES {
            0.0
        } else {
            (ahead / Self::CATCH_UP_FRAMES).clamp(-Self::CATCH_UP_MAX, Self::CATCH_UP_MAX)
        };
        let step = factor / p * (1.0 - catch_up); // the stretched stream's input frames per frame
        let need = (self.read + max_out as f64 * p).ceil() as usize + Self::MARGIN;
        self.fill_fifo(source, step, need);
        let have = (self.fifo.len() / ch) as f64;
        // what can be read: all asked while more is stretched; at the source's end up to its last frame
        let last = if self.ended { have - 1.0 } else { have - Self::MARGIN as f64 };
        if last < self.read {
            return;
        }
        let n = max_out.min(((last - self.read) / p).floor() as usize + 1);
        self.positions.clear();
        self.positions.extend((0..n).map(|k| self.read + p * k as f64));
        resample::read_at_into(out, &self.tables, &self.fifo, ch, &self.positions, Some(self.read - p));
        let heard_from = self.content_at(self.read);
        self.read += p * n as f64;
        self.expected = Some(self.input_at(self.read));
        self.content = Some((heard_from, self.content_at(self.read)));
        self.on_time += factor * n as f64;
        self.compact();
    }

    /// The fifo filled to ``need`` frames (or the source's end) of the stream stretched at ``step`` (render_into's).
    fn fill_fifo(&mut self, source: Src, step: f64, need: usize) {
        let ch = self.ch;
        while !self.ended && self.fifo.len() / ch < need {
            let want = need - self.fifo.len() / ch;
            let at = self.next_input;
            // stretched straight after the fifo's frames (a vector each before)
            let had = self.fifo.len() / ch;
            self.stretcher.render_append(source, at, step, want, &mut self.fifo);
            let n = self.fifo.len() / ch - had;
            if n == 0 {
                self.ended = true;
                break;
            }
            let after = self.stretcher.expected_input_position().unwrap_or(at + step * n as f64);
            let (c0, c1) = self.stretcher.last_content().unwrap_or((at, after));
            self.chunks.push((had as f64, at, (after - at) / n as f64, c0, (c1 - c0) / n as f64));
            self.next_input = after;
        }
    }

    /// The input position of a (fractional) frame of the stretched stream.
    fn input_at(&self, frame: f64) -> f64 {
        match self.chunks.iter().rev().find(|c| c.0 <= frame) {
            Some(&(first, input, step, _, _)) => input + (frame - first) * step,
            None => self.next_input,
        }
    }

    /// The input position a (fractional) frame of the stretched stream is heard from.
    fn content_at(&self, frame: f64) -> f64 {
        match self.chunks.iter().rev().find(|c| c.0 <= frame) {
            Some(&(first, _, _, input, step)) => input + (frame - first) * step,
            None => self.next_input,
        }
    }

    /// The frames read past (but the reader's reach) dropped.
    fn compact(&mut self) {
        let drop = (self.read.floor() as usize).saturating_sub(Self::MARGIN);
        if drop >= 4096 {
            self.fifo.drain(..drop * self.ch);
            self.read -= drop as f64;
            let d = drop as f64;
            for c in self.chunks.iter_mut() {
                c.0 -= d;
            }
        }
        // the chunks wholly before the read position but the last of them. At every render: a few
        // renders' chunks kept, not 4096 frames' (a chunk a render: thousands of them, the vector grown); none read
        // past it is read again (the read position's chunk is the last at or before it)
        let keep = self.chunks.iter().rposition(|c| c.0 <= self.read - Self::MARGIN as f64).unwrap_or(0);
        self.chunks.drain(..keep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: f64, hz: f64, secs: f64) -> Vec<f32> {
        let n = (rate * secs) as usize;
        (0..n).flat_map(|i| {
            let v = (0.3 * (2.0 * std::f64::consts::PI * hz * i as f64 / rate).sin()) as f32;
            [v, v]
        }).collect()
    }

    /// The strongest frequency of the left channel of ``x`` (frames from..to), by a fine DFT about ``around``.
    fn pitch_of(x: &[f32], rate: f64, from: usize, to: usize, around: f64) -> f64 {
        let mut best = (0.0, 0.0);
        let mut f = around * 0.8;
        while f < around * 1.25 {
            let (mut re, mut im) = (0.0, 0.0);
            for i in from..to {
                let w = 2.0 * std::f64::consts::PI * f * i as f64 / rate;
                re += x[2 * i] as f64 * w.cos();
                im += x[2 * i] as f64 * w.sin();
            }
            let m = re * re + im * im;
            if m > best.0 {
                best = (m, f);
            }
            f += 0.25;
        }
        best.1
    }

    /// A track with attacks (the stretcher's events and their restorations): a kick and a hat every quarter of a second
    /// over a held chord, and some noise (48 kHz stereo).
    fn beats(secs: f64) -> Vec<f32> {
        let rate = 48000.0;
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        (0..(rate * secs) as usize).flat_map(|i| {
            let t = i as f64 / rate;
            let beat = (t * 4.0).fract() / 4.0;
            let sweep = 2.0 * std::f64::consts::PI * (60.0 + 90.0 * (-beat * 30.0).exp()) * t;
            let kick = (-beat * 40.0).exp() * sweep.sin();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let noise = (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            let chord = [220.0, 277.2, 1760.0].iter().map(|f| (2.0 * std::f64::consts::PI * f * t).sin()).sum::<f64>();
            let l = 0.5 * kick + 0.3 * (-beat * 300.0).exp() * noise + 0.08 * chord + 0.01 * noise;
            [l as f32, (0.9 * l + 0.02 * noise) as f32]
        }).collect()
    }

    /// ``blocks`` renders into ``out`` of the sizes in turn (``k`` the next), from ``pos`` on, the stream made ahead
    /// after each where ``ahead``; the frames rendered appended to ``all`` (None: none kept).
    #[allow(clippy::too_many_arguments)]
    fn run(p: &mut Pitched, src: &[f32], pos: &mut f64, factor: f64, blocks: usize, ahead: bool, k: &mut usize,
           out: &mut Vec<f32>, mut all: Option<&mut Vec<f32>>) {
        const SIZES: [usize; 8] = [110, 1, 2048, 480, 64, 1024, 333, 2048];
        for _ in 0..blocks {
            p.render_into(src, *pos, factor, SIZES[*k % SIZES.len()], out);
            *k += 1;
            *pos = p.expected_input_position().unwrap_or(*pos);
            if let Some(all) = all.as_deref_mut() {
                all.extend_from_slice(out);
            }
            if ahead {
                while p.work_ahead(src, 384) {}
            }
        }
    }

    /// (Power of 10 rule 3) a stream's every call on the deck's thread allocates and frees nothing:
    /// prepared and made ready, read (render_into: each size up to the engine's chunk) and made ahead, off unity
    /// (1.06) and at its extremes (x4 the key down, x0.02 the key up), the key shifted, moved and back, at unity and
    /// MT's (kept streaming), handed over to the original, a jump, a warm-up from the original carried and not, one
    /// behind its reading for long, a reset, copied into others of its shape (clone_from) and played on.
    #[test]
    fn a_stream_allocates_nothing_on_the_decks_thread() {
        let src = beats(40.0);
        let mut p = Pitched::new(2, 48000);
        let mut other = Pitched::new(2, 48000);
        let mut copy = p.clone();
        let mut out = Vec::with_capacity(2 * Pitched::RENDER_MAX);
        let (mut pos, mut k) = (96000.0, 0usize);
        let before = crate::rtalloc::here();
        let rt = crate::rtalloc::Section::enter();
        p.set_pitch(key_ratio(1.5));
        p.prepare(&src, pos, 1.06);
        while !p.prepare_step(&src, 2528) {}
        run(&mut p, &src, &mut pos, 1.06, 300, true, &mut k, &mut out, None);
        p.set_pitch(key_ratio(-6.0));
        run(&mut p, &src, &mut pos, 4.0, 60, true, &mut k, &mut out, None);
        p.set_pitch(key_ratio(6.0));
        run(&mut p, &src, &mut pos, 0.02, 60, true, &mut k, &mut out, None);
        p.set_pitch(1.0);
        run(&mut p, &src, &mut pos, 1.0, 100, true, &mut k, &mut out, None);
        // a jump (a stream from nothing in a render), the key moved at each render
        pos = 20.0 * 48000.0;
        for j in 0..80 {
            p.set_pitch(key_ratio(j as f64 / 40.0 - 1.0));
            run(&mut p, &src, &mut pos, 0.9, 1, j % 2 == 0, &mut k, &mut out, None);
        }
        // from the original: a warm-up carried by the work ahead, one not (its pace raised), one behind its reading
        for (blocks, ahead) in [(100, true), (100, false)] {
            p.reset();
            p.set_pitch(1.0);
            p.follow(&src, pos);
            run(&mut p, &src, &mut pos, 1.06, blocks, ahead, &mut k, &mut out, None);
        }
        p.reset();
        p.follow(&src, pos);
        for j in 0..40 {
            p.render_into(&src, pos, 1.06, 2048, &mut out);
            pos = p.expected_input_position().unwrap();
            if j == 0 {
                p.work_ahead(&src, 384);
            }
        }
        // MT's unity (kept streaming), then the original's (handed over)
        p.set_keep_streaming(true);
        run(&mut p, &src, &mut pos, 1.0, 100, true, &mut k, &mut out, None);
        p.set_keep_streaming(false);
        run(&mut p, &src, &mut pos, 1.0, 200, true, &mut k, &mut out, None);
        // copied (an attack's restoration and the key's reading under way) and played on
        p.set_pitch(key_ratio(-2.0));
        run(&mut p, &src, &mut pos, 1.2, 50, true, &mut k, &mut out, None);
        copy.clone_from(&p);
        other.clone_from(&copy);
        p.clone_from(&other);
        let mut at = pos;
        run(&mut p, &src, &mut pos, 1.2, 50, true, &mut k, &mut out, None);
        run(&mut copy, &src, &mut at, 1.2, 50, true, &mut k, &mut out, None);
        // the engine's largest renders (a start's first block: its chunk and a fade, 2528 frames at 48 kHz; its most:
        // Engine::block_frames_max, 3040), the key shifted up and down
        for (j, n) in [2528usize, 3040, 2528, 3040].into_iter().enumerate() {
            p.set_pitch(key_ratio(if j % 2 == 0 { 6.0 } else { -6.0 }));
            p.render_into(&src, pos, 1.06, n, &mut out);
            pos = p.expected_input_position().unwrap_or(pos);
        }
        p.reset();
        drop(rt);
        let made = crate::rtalloc::here() - before;
        let sites = crate::rtalloc::sites::take();
        let shown: Vec<String> = sites.iter().take(40).map(|(n, s)| format!("{n:7} {s}")).collect();
        assert_eq!(made, 0, "allocations:\n{}", shown.join("\n"));
    }

    /// A stream copied into another of its shape (clone_from: the other's buffers) plays on as itself and
    /// as its clone, bit for bit, wherever it was copied (prepared, the key's reading under way, an attack's
    /// restoration spread over renders, warming up, kept streaming at unity), whatever the other one held.
    #[test]
    fn a_stream_copied_into_another_plays_as_itself() {
        let src = beats(30.0);
        let mut p = Pitched::new(2, 48000);
        p.set_restore_frames(2);
        let mut q = Pitched::new(2, 48000);
        let (mut qpos, mut k) = (300_000.0, 3usize);
        let mut out = Vec::new();
        q.set_pitch(key_ratio(-3.0));
        run(&mut q, &src, &mut qpos, 0.7, 40, true, &mut k, &mut out, None);
        let mut pos = 48000.0;
        p.set_pitch(key_ratio(1.0));
        p.prepare(&src, pos, 1.06);
        while !p.prepare_step(&src, 2528) {}
        for stage in 0..5 {
            match stage {
                1 => run(&mut p, &src, &mut pos, 1.06, 37, true, &mut k, &mut out, None),
                2 => {
                    p.reset();
                    p.set_pitch(1.0);
                    p.follow(&src, pos);
                    run(&mut p, &src, &mut pos, 0.8, 3, false, &mut k, &mut out, None);
                }
                3 => {
                    p.set_keep_streaming(true);
                    run(&mut p, &src, &mut pos, 1.0, 20, true, &mut k, &mut out, None);
                }
                4 => {
                    p.set_pitch(key_ratio(0.5));
                    run(&mut p, &src, &mut pos, 1.3, 23, false, &mut k, &mut out, None);
                }
                _ => {}
            }
            q.clone_from(&p);
            let mut r = p.clone();
            let mut heard: [Vec<f32>; 3] = Default::default();
            let mut ends = [0.0; 3];
            for (i, s) in [&mut p, &mut q, &mut r].into_iter().enumerate() {
                let (mut at, mut j) = (pos, k);
                run(s, &src, &mut at, 1.06, 60, stage % 2 == 0, &mut j, &mut out, Some(&mut heard[i]));
                ends[i] = at;
                if i == 2 {
                    (pos, k) = (at, j);
                }
            }
            assert!(!heard[0].is_empty(), "stage {stage}: nothing heard");
            for i in 1..3 {
                let differ = heard[0].iter().zip(&heard[i]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!((heard[i].len(), differ, ends[i]), (heard[0].len(), 0, ends[0]),
                           "stage {stage}: the {} differs", ["", "copy into another", "clone"][i]);
            }
            // the other one played elsewhere again before the next copy
            q.set_pitch(key_ratio(-4.0 + stage as f64));
            let mut kq = stage;
            run(&mut q, &src, &mut qpos, 0.6, 7, stage % 2 == 1, &mut kq, &mut out, None);
        }
    }

    fn play(p: &mut Pitched, src: &[f32], factor: f64, blocks: usize) -> (Vec<f32>, f64) {
        let mut pos = 0.0;
        let mut out = Vec::new();
        for _ in 0..blocks {
            let r = p.render(src, pos, factor, 480);
            if r.is_empty() {
                break;
            }
            pos = p.expected_input_position().unwrap();
            out.extend_from_slice(&r);
        }
        (out, pos)
    }

    #[test]
    fn a_semitone_up_at_the_same_tempo() {
        let rate = 48000.0;
        let src = tone(rate, 440.0, 6.0);
        for (semitones, factor) in [(1.0, 1.0), (-3.0, 1.0), (2.0, 0.8), (-6.0, 1.25), (0.25, 1.0), (-1.37, 1.1)] {
            let mut p = Pitched::new(2, 48000);
            p.set_pitch(key_ratio(semitones));
            let (out, pos) = play(&mut p, &src, factor, 400);
            let frames = out.len() / 2;
            // the tempo: input consumed at the factor
            assert!((pos / frames as f64 - factor).abs() < 0.01, "{semitones} {factor}: {}", pos / frames as f64);
            let want = 440.0 * key_ratio(semitones);
            let got = pitch_of(&out, rate, frames / 3, frames / 3 + 9600, want);
            assert!((got / want - 1.0).abs() < 0.003, "{semitones} {factor}: {got} Hz, not {want}");
        }
    }

    #[test]
    fn at_a_pitch_of_one_it_is_the_stretcher() {
        let src = tone(48000.0, 440.0, 3.0);
        let mut p = Pitched::new(2, 48000);
        let mut s = Stretcher::new(2, 48000);
        let (a, _) = play(&mut p, &src, 0.8, 100);
        let mut pos = 0.0;
        let mut b = Vec::new();
        for _ in 0..100 {
            let r = s.render(&src, pos, 0.8, 480);
            if r.is_empty() {
                break;
            }
            pos = s.expected_input_position().unwrap();
            b.extend_from_slice(&r);
        }
        assert_eq!(a, b);
    }

    #[test]
    fn shifted_and_back_without_a_jump() {
        // the key shifted while playing and taken back: the reading goes on, no step in the input position (the
        // stretcher's gentle path off unity, a warm-up at unity caught up after, moves a block's advance a little)
        let src = tone(48000.0, 440.0, 4.0);
        let mut p = Pitched::new(2, 48000);
        let mut pos = 0.0;
        for k in 0..200 {
            p.set_pitch(if (50..120).contains(&k) { key_ratio(2.0) } else { 1.0 });
            let r = p.render(&src, pos, 1.0, 480);
            assert_eq!(r.len(), 960, "block {k}");
            let next = p.expected_input_position().unwrap();
            assert!((next - pos - 480.0).abs() < 0.2 * 480.0, "block {k}: {}", next - pos);
            pos = next;
        }
        assert!((pos / (200.0 * 480.0) - 1.0).abs() < 0.01, "{}", pos / (200.0 * 480.0));
    }

    #[test]
    fn a_first_shift_from_unity_keeps_the_beat() {
        // the stream's warm-up runs at the ratio: what that puts it ahead or behind is taken back, the pitch as asked
        let rate = 48000.0;
        let src = tone(rate, 440.0, 12.0);
        for semitones in [1.0, -1.0, 6.0, -6.0, 0.05] {
            let mut p = Pitched::new(2, 48000);
            let mut pos = 0.0;
            let mut out = Vec::new();
            for k in 0..800 {
                p.set_pitch(if k < 100 { 1.0 } else { key_ratio(semitones) });
                let r = p.render(&src, pos, 1.0, 480);
                assert_eq!(r.len(), 960, "{semitones}, block {k}");
                pos = p.expected_input_position().unwrap();
                out.extend_from_slice(&r);
            }
            let late = pos - 800.0 * 480.0;
            assert!(late.abs() < 0.001 * rate, "{semitones}: {} ms off the tempo after 8 s", late / rate * 1000.0);
            // while it is taken back (from about 240 ms after the shift), the pitch is the shift's
            let want = 440.0 * key_ratio(semitones);
            let got = pitch_of(&out, rate, 150 * 480, 150 * 480 + 9600, want);
            assert!((got / want - 1.0).abs() < 0.003, "{semitones}: {got} Hz, not {want}");
        }
    }

    #[test]
    fn a_sweep_follows_the_ratio_at_the_tempo_kept() {
        // a semitone up over 2 s, a little each block (10 ms): the pitch where the sweep is, the input at the tempo
        let rate = 48000.0;
        let src = tone(rate, 440.0, 6.0);
        let mut p = Pitched::new(2, 48000);
        let mut pos = 0.0;
        let mut out = Vec::new();
        for k in 0..300 {
            p.set_pitch(key_ratio((k as f64 / 200.0).min(1.0)));
            let r = p.render(&src, pos, 1.0, 480);
            assert_eq!(r.len(), 960, "block {k}");
            pos = p.expected_input_position().unwrap();
            out.extend_from_slice(&r);
        }
        assert!((pos - 300.0 * 480.0).abs() < 0.002 * rate, "{} ms off the tempo", (pos - 300.0 * 480.0) / rate * 1000.0);
        // halfway up, and at the top
        for (block, semitones) in [(100usize, 0.5), (260usize, 1.0)] {
            let want = 440.0 * key_ratio(semitones);
            let got = pitch_of(&out, rate, block * 480 - 2400, block * 480 + 2400, want);
            assert!((got / want - 1.0).abs() < 0.006, "block {block}: {got} Hz, not {want}");
        }
    }
}
