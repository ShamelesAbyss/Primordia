//! GPU detail mode: simulate the *same* universe on a grid `k` times finer
//! than the terminal field, then box-filter it back down for display.
//!
//! Lenia is a discretisation of a continuous system, so refining the grid
//! keeps the organisms (same rules, same apparent size) while resolving
//! their membranes, filaments and interference patterns far more finely:
//! * every kernel is resampled onto a `k`-times larger radius (bilinear,
//!   renormalised to the original absolute mass, so convolutions keep scale)
//! * diffusion is scaled by `k^2` (grid spacing shrinks by `k`)
//! * growth, decay, time step and noise amplitude are unchanged
//!
//! Cost grows ~`k^4` (k^2 pixels x k^2 taps), which is what the GPU is for.
//! The display-resolution [`World`] stays the source of truth for every other
//! subsystem (brush, census, telemetry, persistence): CPU-side edits to it are
//! detected and lifted onto the fine grid before each batch.

use crate::world::{KernelTap, Rule, World};

pub const MAX_DETAIL: usize = 3;

pub struct DetailField {
    pub k: usize,
    pub hi: World,
    /// Display cells exactly as last written by [`DetailField::write_display`].
    last_display: Vec<f32>,
    signature: u64,
    dims: (usize, usize, usize),
}

fn rules_signature(world: &World) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ world.seed;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x1000_0000_01b3);
    };
    mix(world.rules.len() as u64);
    for r in &world.rules {
        mix(r.from as u64);
        mix(r.to as u64);
        mix(r.mu.to_bits() as u64);
        mix(r.sigma.to_bits() as u64);
        mix(r.weight.to_bits() as u64);
        mix(r.taps.len() as u64);
        for t in &r.taps {
            mix(((t.dx as u32 as u64) << 32) | t.dy as u32 as u64);
            mix(t.weight.to_bits() as u64);
        }
    }
    h
}

/// Resample one kernel onto a grid `k` times finer.
pub fn refine_rule(rule: &Rule, k: usize) -> Rule {
    if k <= 1 {
        return rule.clone();
    }
    let reach = rule
        .taps
        .iter()
        .map(|t| t.dx.abs().max(t.dy.abs()))
        .max()
        .unwrap_or(1);
    let n = (2 * reach + 1) as usize;
    let mut grid = vec![0.0f32; n * n];
    let mut orig_abs = 0.0f32;
    for t in &rule.taps {
        grid[((t.dy + reach) as usize) * n + (t.dx + reach) as usize] = t.weight;
        orig_abs += t.weight.abs();
    }
    let at = |x: i32, y: i32| -> f32 {
        if x.abs() > reach || y.abs() > reach {
            0.0
        } else {
            grid[((y + reach) as usize) * n + (x + reach) as usize]
        }
    };
    let kf = k as f32;
    let big = reach * k as i32;
    let mut taps = Vec::new();
    let mut new_abs = 0.0f32;
    for dy in -big..=big {
        for dx in -big..=big {
            if dx == 0 && dy == 0 {
                continue;
            }
            let fx = dx as f32 / kf;
            let fy = dy as f32 / kf;
            let x0 = fx.floor() as i32;
            let y0 = fy.floor() as i32;
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let w = at(x0, y0) * (1.0 - tx) * (1.0 - ty)
                + at(x0 + 1, y0) * tx * (1.0 - ty)
                + at(x0, y0 + 1) * (1.0 - tx) * ty
                + at(x0 + 1, y0 + 1) * tx * ty;
            if w.abs() > 1e-7 {
                taps.push(KernelTap { dx, dy, weight: w });
                new_abs += w.abs();
            }
        }
    }
    let scale = if new_abs > 0.0 {
        orig_abs / new_abs
    } else {
        0.0
    };
    for t in &mut taps {
        t.weight *= scale;
    }
    Rule {
        from: rule.from,
        to: rule.to,
        mu: rule.mu,
        sigma: rule.sigma,
        weight: rule.weight,
        taps,
    }
}

/// Diffusion coefficient for a grid refined by `k`.
pub fn diffusion_for(k: usize, base: f32) -> f32 {
    base * (k * k) as f32
}

impl DetailField {
    pub fn new(display: &World, k: usize) -> Self {
        let k = k.clamp(1, MAX_DETAIL);
        let mut hi = display.clone_for_diagnose();
        hi.w = display.w * k;
        hi.h = display.h * k;
        hi.radius = display.radius * k as i32;
        hi.rules = display.rules.iter().map(|r| refine_rule(r, k)).collect();
        hi.cells = upsample(display, k);
        hi.next = vec![0.0; hi.cells.len()];
        let mut field = Self {
            k,
            hi,
            last_display: Vec::new(),
            signature: rules_signature(display),
            dims: (display.w, display.h, display.channels),
        };
        field.last_display = display.cells.clone();
        field
    }

    /// Bring CPU-side changes of the display world onto the fine grid.
    /// Returns true if the fine grid had to be rebuilt.
    pub fn sync_from_display(&mut self, display: &World) -> bool {
        let dims = (display.w, display.h, display.channels);
        if dims != self.dims || rules_signature(display) != self.signature {
            *self = Self::new(display, self.k);
            return true;
        }
        if display.cells != self.last_display {
            let (w, ch, k) = (display.w, display.channels, self.k);
            let hw = self.hi.w;
            for (i, (&now, &was)) in display.cells.iter().zip(&self.last_display).enumerate() {
                let d = now - was;
                if d == 0.0 {
                    continue;
                }
                let c = i % ch;
                let px = (i / ch) % w;
                let py = i / ch / w;
                for sy in 0..k {
                    for sx in 0..k {
                        let hi_i = ((py * k + sy) * hw + px * k + sx) * ch + c;
                        let v = &mut self.hi.cells[hi_i];
                        *v = (*v + d).clamp(0.0, 1.0);
                    }
                }
            }
            self.last_display.clone_from(&display.cells);
        }
        self.hi.tick = display.tick;
        false
    }

    /// Box-filter the fine grid into the display world's cells.
    pub fn write_display(&mut self, display: &mut World) {
        let (w, h, ch, k) = (display.w, display.h, display.channels, self.k);
        let hw = self.hi.w;
        let inv = 1.0 / (k * k) as f32;
        let hi = &self.hi.cells;
        use rayon::prelude::*;
        display
            .cells
            .par_chunks_mut(w * ch)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..w {
                    for c in 0..ch {
                        let mut acc = 0.0f32;
                        for sy in 0..k {
                            let base = ((y * k + sy) * hw + x * k) * ch + c;
                            for sx in 0..k {
                                acc += hi[base + sx * ch];
                            }
                        }
                        row[x * ch + c] = acc * inv;
                    }
                }
            });
        debug_assert_eq!(display.cells.len(), w * h * ch);
        display.tick = self.hi.tick;
        self.last_display.clone_from(&display.cells);
    }
}

/// Nearest-neighbour upsample of the display field.
fn upsample(display: &World, k: usize) -> Vec<f32> {
    let (w, h, ch) = (display.w, display.h, display.channels);
    let hw = w * k;
    let mut out = vec![0.0f32; w * k * h * k * ch];
    for hy in 0..h * k {
        for hx in 0..hw {
            let src = ((hy / k) * w + hx / k) * ch;
            let dst = (hy * hw + hx) * ch;
            out[dst..dst + ch].copy_from_slice(&display.cells[src..src + ch]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refine_preserves_kernel_mass_and_scales_radius() {
        let w = World::from_seed(5, 40, 30, None);
        for r in &w.rules {
            let f = refine_rule(r, 2);
            let a: f32 = r.taps.iter().map(|t| t.weight.abs()).sum();
            let b: f32 = f.taps.iter().map(|t| t.weight.abs()).sum();
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            let reach = r
                .taps
                .iter()
                .map(|t| t.dx.abs().max(t.dy.abs()))
                .max()
                .unwrap();
            let freach = f
                .taps
                .iter()
                .map(|t| t.dx.abs().max(t.dy.abs()))
                .max()
                .unwrap();
            assert!(freach <= reach * 2 && freach >= reach * 2 - 2);
            // Signed sum (drives excitatory vs inhibitory balance) preserved closely.
            let sa: f32 = r.taps.iter().map(|t| t.weight).sum();
            let sb: f32 = f.taps.iter().map(|t| t.weight).sum();
            assert!((sa - sb).abs() < 0.15, "signed {sa} vs {sb}");
        }
    }

    #[test]
    fn roundtrip_and_edit_lifting() {
        let mut d = World::from_seed(8, 30, 20, None);
        let mut f = DetailField::new(&d, 2);
        assert_eq!(f.hi.w, 60);
        f.write_display(&mut d);
        let before = d.cells.clone();
        // Nearest upsample + box filter is the identity.
        let orig = World::from_seed(8, 30, 20, None);
        let diff = before
            .iter()
            .zip(&orig.cells)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff < 1e-6);
        // A CPU-side brush edit reaches the fine grid.
        d.cells[0] = (d.cells[0] + 0.3).min(1.0);
        let target = d.cells[0];
        assert!(!f.sync_from_display(&d));
        f.write_display(&mut d);
        assert!((d.cells[0] - target).abs() < 1e-5);
    }

    #[test]
    fn rule_change_rebuilds() {
        let d = World::from_seed(8, 30, 20, None);
        let mut f = DetailField::new(&d, 2);
        let mut d2 = d.clone_for_diagnose();
        d2.rules[0].mu += 0.01;
        assert!(f.sync_from_display(&d2));
    }
}
