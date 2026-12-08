//! Fixed-capacity ring buffer used for telemetry history.

#[derive(Debug, Clone)]
pub struct Ring<T> {
    buf: Vec<T>,
    cap: usize,
    head: usize,
}

impl<T: Copy> Ring<T> {
    pub fn new(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            buf: Vec::with_capacity(cap),
            cap,
            head: 0,
        }
    }

    pub fn push(&mut self, v: T) {
        if self.buf.len() < self.cap {
            self.buf.push(v);
        } else {
            self.buf[self.head] = v;
            self.head = (self.head + 1) % self.cap;
        }
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }

    /// Most recent sample.
    pub fn last(&self) -> Option<T> {
        if self.buf.is_empty() {
            None
        } else if self.buf.len() < self.cap {
            self.buf.last().copied()
        } else {
            Some(self.buf[(self.head + self.cap - 1) % self.cap])
        }
    }

    /// Samples in chronological order (oldest first).
    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        let (a, b) = self.buf.split_at(self.head);
        b.iter().chain(a.iter()).copied()
    }

    /// The newest `n` samples, oldest first.
    pub fn tail(&self, n: usize) -> Vec<T> {
        let skip = self.len().saturating_sub(n);
        self.iter().skip(skip).collect()
    }
}

/// Map float samples onto u64 bars for a Sparkline, scaled so that the
/// window's [min, max] range fills `0..=resolution` (with a floor bar of 1 so
/// non-zero history stays visible).
pub fn sparkline_bars(samples: &[f32], resolution: u64) -> Vec<u64> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &s in samples {
        if s.is_finite() {
            lo = lo.min(s);
            hi = hi.max(s);
        }
    }
    if !lo.is_finite() {
        return vec![0; samples.len()];
    }
    let span = hi - lo;
    samples
        .iter()
        .map(|&s| {
            if !s.is_finite() {
                0
            } else if span <= f32::EPSILON {
                if s > 0.0 {
                    resolution / 2
                } else {
                    0
                }
            } else {
                1 + (((s - lo) / span) * (resolution.saturating_sub(1)) as f32).round() as u64
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_wraps_in_order() {
        let mut r = Ring::new(3);
        assert!(r.is_empty());
        for i in 1..=5 {
            r.push(i);
        }
        assert_eq!(r.len(), 3);
        assert_eq!(r.iter().collect::<Vec<_>>(), vec![3, 4, 5]);
        assert_eq!(r.last(), Some(5));
        assert_eq!(r.tail(2), vec![4, 5]);
        assert_eq!(r.tail(10), vec![3, 4, 5]);
        r.clear();
        assert_eq!(r.last(), None);
    }

    #[test]
    fn ring_partial_fill() {
        let mut r = Ring::new(4);
        r.push(1.0f32);
        r.push(2.0);
        assert_eq!(r.iter().collect::<Vec<_>>(), vec![1.0, 2.0]);
        assert_eq!(r.last(), Some(2.0));
        assert_eq!(r.capacity(), 4);
    }

    #[test]
    fn sparkline_scaling() {
        assert!(sparkline_bars(&[], 100).is_empty());
        let bars = sparkline_bars(&[0.0, 0.5, 1.0], 101);
        assert_eq!(bars, vec![1, 51, 101]);
        assert_eq!(sparkline_bars(&[0.3, 0.3], 100), vec![50, 50]);
        assert_eq!(sparkline_bars(&[0.0, 0.0], 100), vec![0, 0]);
        assert_eq!(sparkline_bars(&[f32::NAN, 1.0], 10), vec![0, 5]);
    }
}
