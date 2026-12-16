//! What a stream reads (stretch.rs, keyshift.rs, split.rs, resample.rs): the track's samples (interleaved). ``read``
//! is the one way to its samples, in pieces of SPAN_MAX frames at most, so another kind of source (one made as it is
//! read) can stand in its place without the streams changing.

use std::ops::Deref;

/// A read SPAN_MAX frames at most: a longer one in pieces (the stretch's windows 4.1 k frames at 44.1 kHz).
pub const SPAN_MAX: usize = 32768;

#[derive(Clone, Copy)]
pub enum Src<'a> {
    Plain(&'a [f32]),
}

impl<'a> Src<'a> {
    /// The source's samples (interleaved).
    pub fn len(&self) -> usize {
        match self {
            Src::Plain(s) => s.len(),
        }
    }

    /// Its address and length: a stream's source told from another (stretch.rs token).
    pub fn token(&self) -> (usize, usize) {
        match self {
            Src::Plain(s) => (s.as_ptr() as usize, s.len()),
        }
    }

    /// Samples [a, b) (interleaved, whole frames; within len: the caller's).
    pub fn read(&self, a: usize, b: usize) -> Span<'a> {
        match self {
            Src::Plain(s) => Span::Plain(&s[a..b]),
        }
    }
}

/// Samples a ``Src`` read (Src::read).
pub enum Span<'a> {
    Plain(&'a [f32]),
}

impl Span<'_> {
    /// No samples (a read outside the source).
    pub const EMPTY: Span<'static> = Span::Plain(&[]);
}

impl Deref for Span<'_> {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        match self {
            Span::Plain(s) => s,
        }
    }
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
