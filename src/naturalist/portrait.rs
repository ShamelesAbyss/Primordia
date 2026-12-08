//! Specimen portraits: tiny downsampled crops of an organism, captured at
//! first contact, suitable for terminal rendering.

use serde::{Deserialize, Serialize};

/// Maximum portrait width in terminal cells.
pub const PORTRAIT_MAX_W: usize = 16;
/// Maximum portrait height in terminal cells. Terminal glyphs are roughly
/// twice as tall as wide, so 16x8 shows a square patch of the world.
pub const PORTRAIT_MAX_H: usize = 8;

/// Shade ramp used by [`Portrait::lines`], from empty to full.
pub const SHADES: [char; 5] = [' ', '░', '▒', '▓', '█'];

/// One portrait pixel: the dominant channel and a 0..=255 intensity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortraitCell {
    pub channel: u8,
    pub intensity: u8,
}

/// Row-major `width × height` grid of [`PortraitCell`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Portrait {
    pub width: usize,
    pub height: usize,
    pub cells: Vec<PortraitCell>,
}

impl Portrait {
    /// Crop a square of half-size `radius` (in world cells) around `centre`
    /// on the `w × h` torus and box-downsample it to at most 16x8.
    ///
    /// Each output pixel covers `sx × sy` source cells with `sy = 2 sx`
    /// (aspect correction). Intensity is the mean strongest-channel value of
    /// the block, contrast-stretched between `max(floor, darkest pixel)` and
    /// the brightest pixel so that both faint organisms and organisms
    /// embedded in a dense background remain legible. Pass the census
    /// threshold as `floor`. The channel is the block's mass argmax.
    pub fn capture(
        field: &[f32],
        w: usize,
        h: usize,
        channels: usize,
        centre: (f32, f32),
        radius: f32,
        floor: f32,
    ) -> Self {
        if w == 0 || h == 0 || channels == 0 {
            return Self::default();
        }
        let side = (2.0 * radius.max(1.0)).ceil() as usize + 1;
        let side_x = side.min(w);
        let side_y = side.min(h);
        // Source cells per output pixel.
        let sx = side_x
            .div_ceil(PORTRAIT_MAX_W)
            .max(side_y.div_ceil(2 * PORTRAIT_MAX_H))
            .max(1);
        let sy = 2 * sx;
        let out_w = side_x.div_ceil(sx).clamp(1, PORTRAIT_MAX_W);
        let out_h = side_y.div_ceil(sy).clamp(1, PORTRAIT_MAX_H);
        let x0 = centre.0.round() as i64 - (out_w * sx) as i64 / 2;
        let y0 = centre.1.round() as i64 - (out_h * sy) as i64 / 2;

        let mut raw = vec![(0usize, 0f32); out_w * out_h];
        let mut mass = vec![0f32; channels];
        for oy in 0..out_h {
            for ox in 0..out_w {
                mass.iter_mut().for_each(|m| *m = 0.0);
                let mut strongest = 0f32;
                let mut n = 0usize;
                for by in 0..sy {
                    let y = (y0 + (oy * sy + by) as i64).rem_euclid(h as i64) as usize;
                    for bx in 0..sx {
                        let x = (x0 + (ox * sx + bx) as i64).rem_euclid(w as i64) as usize;
                        let i = (y * w + x) * channels;
                        let cell = &field[i..i + channels];
                        strongest += cell.iter().copied().fold(0.0, f32::max);
                        for (m, &v) in mass.iter_mut().zip(cell) {
                            *m += v;
                        }
                        n += 1;
                    }
                }
                let ch = mass
                    .iter()
                    .enumerate()
                    .fold((0, f32::MIN), |b, (c, &v)| if v > b.1 { (c, v) } else { b })
                    .0;
                raw[oy * out_w + ox] = (ch, strongest / n.max(1) as f32);
            }
        }
        let peak = raw.iter().map(|r| r.1).fold(0.0f32, f32::max);
        let low = raw
            .iter()
            .map(|r| r.1)
            .fold(f32::MAX, f32::min)
            .max(floor.max(0.0));
        let span = peak - low;
        let cells = raw
            .into_iter()
            .map(|(ch, v)| PortraitCell {
                channel: ch.min(255) as u8,
                intensity: if span > 1e-6 {
                    ((v - low) / span * 255.0).round().clamp(0.0, 255.0) as u8
                } else if peak > floor {
                    255
                } else {
                    0
                },
            })
            .collect();
        Self {
            width: out_w,
            height: out_h,
            cells,
        }
    }

    pub fn get(&self, x: usize, y: usize) -> PortraitCell {
        self.cells[y * self.width + x]
    }

    /// Plain-text rendering with the [`SHADES`] ramp (no colour).
    pub fn lines(&self) -> Vec<String> {
        (0..self.height)
            .map(|y| {
                (0..self.width)
                    .map(|x| shade(self.get(x, y).intensity))
                    .collect()
            })
            .collect()
    }
}

/// Map a 0..=255 intensity to a shade glyph. Very faint pixels are blank.
pub fn shade(intensity: u8) -> char {
    match intensity {
        0..=24 => SHADES[0],
        25..=79 => SHADES[1],
        80..=139 => SHADES[2],
        140..=199 => SHADES[3],
        _ => SHADES[4],
    }
}
