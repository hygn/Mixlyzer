//! A one-pole smoother for parameters (the mixer's knobs).

/// A parameter moved toward its target over ~``tau`` seconds, a block at a time.
#[derive(Clone, Copy)]
pub struct Smooth {
    pub value: f64,
    pole: f64,
}

impl Smooth {
    pub fn new(value: f64, tau: f64, rate: f64) -> Smooth {
        Smooth { value, pole: (-1.0 / (tau * rate).max(1.0)).exp() }
    }

    /// ``n`` frames toward ``target``; the value after them.
    #[inline]
    pub fn step(&mut self, target: f64, n: usize) -> f64 {
        self.value = target + self.pole.powi(n as i32) * (self.value - target);
        if (self.value - target).abs() < 1e-9 {
            self.value = target;
        }
        self.value
    }
}
