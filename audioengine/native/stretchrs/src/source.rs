//! What a stream reads: the program's [`Source`] (its track's samples, interleaved; the program holds them and their
//! timeline), read a window at a time (``read``: SPAN_MAX frames at most), so a source made as it is read (a stems'
//! mix) stands where a track's samples do without the streams changing. Inside the crate a source is a ``Src``: the
//! program's, or a slice of samples (the offline render's, the detector table's, the tests').

use std::cell::Cell;
use std::ops::Deref;

/// A read SPAN_MAX frames at most: a longer one in pieces (the stretch's windows 4.1 k frames at 44.1 kHz).
pub const SPAN_MAX: usize = 32768;

/// Which samples a source holds. ``track``: the track (a stream of one goes on reading another of the same track, a
/// stems' mix in its place, without starting again; a detector table serves every source of its track). ``version``:
/// the samples themselves (what a stream keeps of them, the detector's downmix, is made again when it changes).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct SourceId {
    pub track: u64,
    pub version: u64,
}

impl SourceId {
    pub const fn new(track: u64, version: u64) -> SourceId {
        SourceId { track, version }
    }
}

/// The samples a stream reads (interleaved, the stream's channels), the program's: a stream asks for the windows it
/// needs, anywhere within its reach (not in order: windows overlap, the attacks are looked for ahead and restored
/// behind). Read on the stream's thread, from its calls only.
pub trait Source {
    fn id(&self) -> SourceId;
    /// Its channels (1 to ``crate::CHANNELS_MAX``): a stream reads only a source of its own.
    fn channels(&self) -> usize;
    /// The frames it holds (a frame: one sample a channel).
    fn frames(&self) -> usize;
    /// Frames [a, b) (a <= b <= frames, b - a <= SPAN_MAX), interleaved: (b - a) * channels samples (a span of
    /// another length is read as silence). Two spans alive at most at once.
    fn read(&self, a: usize, b: usize) -> Span<'_>;
}

/// Told when a span it guards is let go (a source's room for a read made as it is read, reused once none is alive).
pub trait SpanGuard {
    fn release(&self);
}

/// A count of the spans alive.
impl SpanGuard for Cell<usize> {
    fn release(&self) {
        self.set(self.get().saturating_sub(1));
    }
}

/// Samples a source read, its guard told when it is let go.
pub struct Span<'a> {
    samples: &'a [f32],
    guard: Option<&'a dyn SpanGuard>,
}

impl<'a> Span<'a> {
    /// No samples (a read outside the source).
    pub const EMPTY: Span<'static> = Span { samples: &[], guard: None };

    /// Samples held elsewhere (the track's).
    pub const fn plain(samples: &'a [f32]) -> Span<'a> {
        Span { samples, guard: None }
    }

    /// Samples in a room ``guard`` keeps while the span lives.
    pub fn guarded(samples: &'a [f32], guard: &'a dyn SpanGuard) -> Span<'a> {
        Span { samples, guard: Some(guard) }
    }
}

impl Deref for Span<'_> {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        self.samples
    }
}

impl Drop for Span<'_> {
    fn drop(&mut self) {
        if let Some(g) = self.guard {
            g.release();
        }
    }
}

/// A track's samples held whole in memory (interleaved, ``channels``), as a [`Source`].
#[derive(Clone, Copy)]
pub struct Plain<'a> {
    samples: &'a [f32],
    channels: usize,
    id: SourceId,
}

impl<'a> Plain<'a> {
    pub fn new(samples: &'a [f32], channels: usize, id: SourceId) -> Plain<'a> {
        Plain { samples, channels: channels.max(1), id }
    }

    pub fn samples(&self) -> &'a [f32] {
        self.samples
    }
}

impl Source for Plain<'_> {
    fn id(&self) -> SourceId {
        self.id
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn frames(&self) -> usize {
        self.samples.len() / self.channels
    }

    fn read(&self, a: usize, b: usize) -> Span<'_> {
        let ch = self.channels;
        // within the samples whatever it is asked (the trait's contract is the caller's, the bounds held here)
        let end = self.samples.len() / ch * ch;
        let (a, b) = ((a * ch).min(end), (b * ch).min(end));
        Span::plain(&self.samples[a.min(b)..b])
    }
}

/// A source inside the crate: the program's (its channels the stream's), or a slice of samples, known by its address
/// and length (the offline render's, the detector table's, the tests').
#[derive(Clone, Copy)]
pub(crate) enum Src<'a> {
    Plain(&'a [f32]),
    Ext(&'a dyn Source, usize),
}

/// Silence a read of a span of the wrong length gives (SPAN_MAX frames of the most channels), made with the first
/// stream (``crate::warm``, ``Stream::new``: never on the deck's thread).
pub(crate) fn zeros() -> &'static [f32] {
    static ZEROS: std::sync::OnceLock<Box<[f32]>> = std::sync::OnceLock::new();
    ZEROS.get_or_init(|| vec![0.0; SPAN_MAX * crate::CHANNELS_MAX].into_boxed_slice())
}

impl<'a> Src<'a> {
    /// The program's source, its channels checked (1 to CHANNELS_MAX).
    pub(crate) fn checked(source: &'a dyn Source) -> Option<Src<'a>> {
        let ch = source.channels();
        check!((1..=crate::CHANNELS_MAX).contains(&ch), "a source's channels from 1 to CHANNELS_MAX")
            .then_some(Src::Ext(source, ch))
    }

    /// The source's samples (interleaved).
    pub(crate) fn len(&self) -> usize {
        match self {
            Src::Plain(s) => s.len(),
            Src::Ext(s, ch) => s.frames() * ch,
        }
    }

    /// Which samples it holds (a slice's: its address and length).
    pub(crate) fn id(&self) -> SourceId {
        match self {
            Src::Plain(s) => slice_id(s),
            Src::Ext(s, _) => s.id(),
        }
    }

    /// Samples [a, b) (interleaved, whole frames; within len: the caller's).
    pub(crate) fn read(&self, a: usize, b: usize) -> Span<'a> {
        match self {
            Src::Plain(s) => Span::plain(&s[a..b]),
            Src::Ext(s, ch) => {
                let n = b - a;
                if !check!(a % ch == 0 && b % ch == 0 && n <= SPAN_MAX * ch, "a source read in whole frames") {
                    return Span::plain(&zeros()[..n.min(SPAN_MAX * crate::CHANNELS_MAX)]);
                }
                let span = s.read(a / ch, b / ch);
                if check!(span.len() == n, "a source's span of the frames asked") {
                    span
                } else {
                    Span::plain(&zeros()[..n])
                }
            }
        }
    }
}

/// A slice's id: its address and length, as one track.
pub(crate) fn slice_id(s: &[f32]) -> SourceId {
    SourceId::new(s.as_ptr() as u64 ^ (s.len() as u64).rotate_left(32), 0)
}

impl<'a> From<&'a [f32]> for Src<'a> {
    fn from(s: &'a [f32]) -> Self {
        Src::Plain(s)
    }
}

impl<'a> From<&'a Vec<f32>> for Src<'a> {
    fn from(s: &'a Vec<f32>) -> Self {
        Src::Plain(s)
    }
}
