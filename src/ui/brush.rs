//! "Divine intervention" brushes: paint soft blobs of life or erase.

use crate::World;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Brush {
    pub channel: usize,
    pub radius: f32,
    pub strength: f32,
}

impl Default for Brush {
    fn default() -> Self {
        Self {
            channel: 0,
            radius: 4.0,
            strength: 0.55,
        }
    }
}

impl Brush {
    pub const MIN_RADIUS: f32 = 1.0;
    pub const MAX_RADIUS: f32 = 24.0;

    pub fn grow(&mut self) {
        self.radius = (self.radius + 1.0).min(Self::MAX_RADIUS);
    }

    pub fn shrink(&mut self) {
        self.radius = (self.radius - 1.0).max(Self::MIN_RADIUS);
    }

    pub fn cycle(&mut self, channels: usize) {
        self.channel = (self.channel + 1) % channels.max(1);
    }

    /// Select a channel from a number key: '1'..'9' → 0..8, '0' → 9.
    pub fn select_digit(&mut self, digit: char, channels: usize) -> bool {
        let Some(d) = digit.to_digit(10) else {
            return false;
        };
        let ch = if d == 0 { 9 } else { d as usize - 1 };
        if ch < channels {
            self.channel = ch;
            true
        } else {
            false
        }
    }
}

/// Soft radial falloff (smoothstep) in 0..1 for normalized distance `d`.
pub fn falloff(d: f32) -> f32 {
    if d >= 1.0 {
        0.0
    } else {
        let t = 1.0 - d.max(0.0);
        t * t * (3.0 - 2.0 * t)
    }
}

/// Iterate wrapped field pixels covered by an elliptical brush. `aspect` is
/// how tall a field pixel is on screen relative to its width.
fn for_each_in_brush(
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
    radius: f32,
    aspect: f32,
    mut f: impl FnMut(usize, usize, f32),
) {
    if w == 0 || h == 0 {
        return;
    }
    let rx = radius.max(0.5);
    let ry = (radius / aspect.max(0.1)).max(0.5);
    let ix = rx.ceil() as i64;
    let iy = ry.ceil() as i64;
    for dy in -iy..=iy {
        for dx in -ix..=ix {
            let nx = dx as f32 / rx;
            let ny = dy as f32 / ry;
            let k = falloff((nx * nx + ny * ny).sqrt());
            if k <= 0.0 {
                continue;
            }
            let x = (cx as i64 + dx).rem_euclid(w as i64) as usize;
            let y = (cy as i64 + dy).rem_euclid(h as i64) as usize;
            f(x, y, k);
        }
    }
}

/// Paint life into `brush.channel`, with a light sprinkle of neighbouring
/// channels so the blob carries some chemistry. `jitter` (0..1 noise source)
/// keeps strokes organic.
pub fn paint(
    world: &mut World,
    cx: usize,
    cy: usize,
    brush: &Brush,
    aspect: f32,
    mut jitter: impl FnMut() -> f32,
) {
    let (w, h, ch) = (world.w, world.h, world.channels);
    if ch == 0 {
        return;
    }
    let c = brush.channel % ch;
    let cells = &mut world.cells;
    for_each_in_brush(w, h, cx, cy, brush.radius, aspect, |x, y, k| {
        let base = (y * w + x) * ch;
        let v = brush.strength * k * (0.7 + 0.6 * jitter());
        let main = &mut cells[base + c];
        *main = (*main + v).clamp(0.0, 1.0);
        let n = (c + 1) % ch;
        if n != c {
            let side = &mut cells[base + n];
            *side = (*side + v * 0.15 * jitter()).clamp(0.0, 1.0);
        }
    });
}

/// Erase life (all channels) with a soft edge.
pub fn erase(world: &mut World, cx: usize, cy: usize, radius: f32, aspect: f32) {
    let (w, h, ch) = (world.w, world.h, world.channels);
    let cells = &mut world.cells;
    for_each_in_brush(w, h, cx, cy, radius, aspect, |x, y, k| {
        let keep = 1.0 - 0.85 * k;
        let base = (y * w + x) * ch;
        for v in &mut cells[base..base + ch] {
            *v *= keep;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_world() -> World {
        let mut w = World::from_seed(3, 32, 16, None);
        w.cells.iter_mut().for_each(|v| *v = 0.0);
        w
    }

    #[test]
    fn falloff_shape() {
        assert_eq!(falloff(0.0), 1.0);
        assert_eq!(falloff(1.0), 0.0);
        assert_eq!(falloff(2.0), 0.0);
        assert!(falloff(0.3) > falloff(0.6));
    }

    #[test]
    fn paint_and_erase() {
        let mut w = empty_world();
        let b = Brush {
            channel: 2,
            radius: 3.0,
            strength: 0.5,
        };
        paint(&mut w, 10, 8, &b, 1.0, || 0.5);
        let ch = w.channels;
        let center = w.cells[(8 * w.w + 10) * ch + 2];
        assert!((center - 0.5).abs() < 1e-5);
        assert_eq!(w.cells[(8 * w.w + 20) * ch + 2], 0.0);
        assert!(w.cells.iter().all(|v| (0.0..=1.0).contains(v)));
        erase(&mut w, 10, 8, 3.0, 1.0);
        let after = w.cells[(8 * w.w + 10) * ch + 2];
        assert!(after < center * 0.2);
    }

    #[test]
    fn paint_wraps_edges_and_respects_aspect() {
        let mut w = empty_world();
        let b = Brush {
            channel: 0,
            radius: 4.0,
            strength: 1.0,
        };
        paint(&mut w, 0, 0, &b, 2.0, || 0.5);
        let ch = w.channels;
        let at = |w: &World, x: usize, y: usize| w.cells[(y * w.w + x) * ch];
        assert!(at(&w, w.w - 1, 0) > 0.0, "wraps horizontally");
        assert!(at(&w, 0, w.h - 1) > 0.0, "wraps vertically");
        // aspect 2 → vertical radius 2: row 3 untouched, column 3 touched.
        assert_eq!(at(&w, 0, 3), 0.0);
        assert!(at(&w, 3, 0) > 0.0);
    }

    #[test]
    fn brush_controls() {
        let mut b = Brush::default();
        assert!(b.select_digit('3', 13));
        assert_eq!(b.channel, 2);
        assert!(b.select_digit('0', 13));
        assert_eq!(b.channel, 9);
        assert!(!b.select_digit('9', 4));
        b.channel = 12;
        b.cycle(13);
        assert_eq!(b.channel, 0);
        for _ in 0..100 {
            b.grow();
        }
        assert_eq!(b.radius, Brush::MAX_RADIUS);
        for _ in 0..100 {
            b.shrink();
        }
        assert_eq!(b.radius, Brush::MIN_RADIUS);
    }
}
