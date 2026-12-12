//! Tidal Lens, a deliberately small conservative transport experiment.
//! It is not the legacy Lenia update and does not reproduce Flow Lenia.
//! Every term transports an existing mass packet between periodic cells.

use anyhow::{ensure, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::Serialize;

pub const MAX_CELLS: usize = 147_456;
pub const MAX_AXIS: usize = 2048;
pub const MAX_HEADLESS_TICKS: u64 = 50_000;
pub const MAX_CELL_STEPS: u64 = 200_000_000;
const TRANSFER_CAP: f64 = 0.32;
const DIFFUSION_WEIGHT: f64 = 0.045;
const TIDAL_GAIN: f64 = 2.8;
const DENSITY_LIMIT: f64 = 1e6;
pub const OCCUPIED_THRESHOLD: f64 = 0.035;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    /// Same diffusion and initial density; test the effect of directed transport.
    Diffusion,
    Tidal,
}

impl Transport {
    pub fn label(self) -> &'static str {
        match self {
            Self::Diffusion => "diffusion-control",
            Self::Tidal => "tidal-lens",
        }
    }
}

pub struct Field {
    seed: u64,
    width: usize,
    height: usize,
    tick: u64,
    transport: Transport,
    density: Vec<f64>,
    next: Vec<f64>,
    potential: Vec<f64>,
    outflow: Vec<[f64; 4]>,
    initial_mass: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Observation {
    pub model: &'static str,
    pub seed: u64,
    pub tick: u64,
    pub width: usize,
    pub height: usize,
    pub mass_initial: f64,
    pub mass: f64,
    pub mass_residual: f64,
    pub minimum_density: f64,
    pub maximum_density: f64,
    pub density_variance: f64,
    pub occupied_threshold: f64,
    pub occupied_cells: usize,
    pub transported_mass: f64,
}

impl Observation {
    pub fn human(&self) -> String {
        format!(
            "{} seed={:#x} tick={} {}x{} mass={:.9} residual={:+.2e}              peak={:.5} variance={:.3e} occupied={} moved={:.6}",
            self.model,
            self.seed,
            self.tick,
            self.width,
            self.height,
            self.mass,
            self.mass_residual,
            self.maximum_density,
            self.density_variance,
            self.occupied_cells,
            self.transported_mass,
        )
    }
}

pub fn seed_from_clock() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}

pub fn validate_grid(width: usize, height: usize) -> Result<usize> {
    ensure!(
        (5..=MAX_AXIS).contains(&width)
            && (5..=MAX_AXIS).contains(&height)
            && width.saturating_mul(height) <= MAX_CELLS,
        "Tidal Lens requires at least 5 cells on each axis, at most {MAX_AXIS} per axis and {MAX_CELLS} total"
    );
    Ok(width * height)
}

impl Field {
    /// Sparse deterministic initial packets. No subsequent injections.
    pub fn seeded(seed: u64, width: usize, height: usize, transport: Transport) -> Result<Self> {
        let count = validate_grid(width, height)?;
        let mut density = vec![0.0; count];
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        let spread_limit = (width.min(height) / 4).clamp(1, 6) as isize;
        for _ in 0..rng.gen_range(4..10) {
            let x = rng.gen_range(0..width) as isize;
            let y = rng.gen_range(0..height) as isize;
            let r = rng.gen_range(1..=spread_limit);
            let height_factor = rng.gen_range(0.12..0.55);
            for dy in -r..=r {
                for dx in -r..=r {
                    let d2 = (dx * dx + dy * dy) as f64 / (r * r) as f64;
                    if d2 < 1.0 {
                        let ix = (x + dx).rem_euclid(width as isize) as usize;
                        let iy = (y + dy).rem_euclid(height as isize) as usize;
                        density[iy * width + ix] += height_factor * (1.0 - d2).powi(2);
                    }
                }
            }
        }
        Self::from_density(seed, width, height, transport, density)
    }

    pub fn from_density(
        seed: u64,
        width: usize,
        height: usize,
        transport: Transport,
        density: Vec<f64>,
    ) -> Result<Self> {
        let count = validate_grid(width, height)?;
        ensure!(
            density.len() == count,
            "density length must match Tidal grid"
        );
        ensure!(
            density.iter().all(|v| (0.0..=DENSITY_LIMIT).contains(v)),
            "initial Tidal density must be finite and in 0..={DENSITY_LIMIT}"
        );
        let initial_mass = sum(density.iter().copied());
        Ok(Self {
            seed,
            width,
            height,
            tick: 0,
            transport,
            density,
            next: vec![0.0; count],
            potential: vec![0.0; count],
            outflow: vec![[0.0; 4]; count],
            initial_mass,
        })
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn transport(&self) -> Transport {
        self.transport
    }

    pub fn density(&self) -> &[f64] {
        &self.density
    }

    /// Advance exactly one tick, returning the gross mass transported.
    /// Transfers leave one source and arrive at one target; there is no clip.
    pub fn step(&mut self) -> f64 {
        let (w, h) = (self.width, self.height);
        let n = self.density.len();
        if self.transport == Transport::Tidal {
            for y in 0..h {
                let north = (y + h - 1) % h;
                let south = (y + 1) % h;
                let far_north = (y + h - 2) % h;
                let far_south = (y + 2) % h;
                for x in 0..w {
                    let west = (x + w - 1) % w;
                    let east = (x + 1) % w;
                    let ring = [
                        y * w + (x + w - 2) % w,
                        y * w + (x + 2) % w,
                        far_north * w + x,
                        far_south * w + x,
                        north * w + west,
                        north * w + east,
                        south * w + west,
                        south * w + east,
                    ];
                    let even_shell = ring.iter().map(|&i| self.density[i]).sum::<f64>() * 0.125;
                    // The even shell alone only sees its own checkerboard
                    // parity. Mix equally with the odd nearest neighbors
                    // to cancel the alternating checkerboard mode in R.
                    let odd_shell = (self.density[north * w + x]
                        + self.density[y * w + east]
                        + self.density[south * w + x]
                        + self.density[y * w + west])
                        * 0.25;
                    let neighborhood = 0.5 * (even_shell + odd_shell);
                    let i = y * w + x;
                    let rho = self.density[i];
                    let shell = (-0.5 * ((neighborhood - 0.17) / 0.083).powi(2)).exp();
                    self.potential[i] = shell - 0.84 * rho / (rho + 0.32);
                }
            }
        }

        let mut transported = 0.0;
        for i in 0..n {
            let neighbors = neighbors(i, w, n);
            let weights = neighbors.map(|j| {
                DIFFUSION_WEIGHT + TIDAL_GAIN * (self.potential[j] - self.potential[i]).max(0.0)
            });
            let scale = TRANSFER_CAP / weights.iter().sum::<f64>().max(1.0);
            let rho = self.density[i];
            let exits = weights.map(|weight| rho * scale * weight);
            transported += exits.iter().sum::<f64>();
            self.outflow[i] = exits;
        }
        // Accumulate opposite face transfers as signed pairs rather than
        // scattering individual packets into a row-dependent sum. A uniform
        // state then has *exactly zero* face imbalance, even at the seam.
        for i in 0..n {
            let [north, east, south, west] = neighbors(i, w, n);
            let [out_n, out_e, out_s, out_w] = self.outflow[i];
            let change = (self.outflow[north][2] - out_n)
                + (self.outflow[east][3] - out_e)
                + (self.outflow[south][0] - out_s)
                + (self.outflow[west][1] - out_w);
            self.next[i] = self.density[i] + change;
        }
        std::mem::swap(&mut self.density, &mut self.next);
        self.tick += 1;
        transported
    }

    pub fn mass(&self) -> f64 {
        sum(self.density.iter().copied())
    }

    pub fn observe(&self, transported_mass: f64) -> Observation {
        let mass = self.mass();
        let mean = mass / self.density.len() as f64;
        let density_variance =
            sum(self.density.iter().map(|v| (v - mean).powi(2))) / self.density.len() as f64;
        let (minimum_density, maximum_density, occupied_cells) =
            self.density
                .iter()
                .fold((f64::INFINITY, 0.0_f64, 0), |(lo, hi, occupied), &v| {
                    (
                        lo.min(v),
                        hi.max(v),
                        occupied + usize::from(v >= OCCUPIED_THRESHOLD),
                    )
                });
        Observation {
            model: self.transport.label(),
            seed: self.seed,
            tick: self.tick,
            width: self.width,
            height: self.height,
            mass_initial: self.initial_mass,
            mass,
            mass_residual: mass - self.initial_mass,
            minimum_density,
            maximum_density,
            density_variance,
            occupied_threshold: OCCUPIED_THRESHOLD,
            occupied_cells,
            transported_mass,
        }
    }
}

#[inline]
fn neighbors(i: usize, width: usize, count: usize) -> [usize; 4] {
    let x = i % width;
    [
        (i + count - width) % count,
        if x + 1 == width { i - width + 1 } else { i + 1 },
        (i + width) % count,
        if x == 0 { i + width - 1 } else { i - 1 },
    ]
}

/// Compensated sum keeps the observer's accounting from amplifying error.
fn sum(xs: impl Iterator<Item = f64>) -> f64 {
    let (mut accum, mut correction) = (0.0_f64, 0.0_f64);
    for value in xs {
        let y = value - correction;
        let next = accum + y;
        correction = (next - accum) - y;
        accum = next;
    }
    accum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_torus_preserves_mass_and_nonnegative_density_for_1500_ticks() {
        for mode in [Transport::Tidal, Transport::Diffusion] {
            for seed in [1, 7, 0xc0ffee] {
                let mut field = Field::seeded(seed, 37, 24, mode).unwrap();
                let mut worst = 0.0_f64;
                for _ in 0..1500 {
                    let moved = field.step();
                    let report = field.observe(moved);
                    assert!(report.minimum_density >= 0.0 && report.maximum_density.is_finite());
                    assert!(moved <= report.mass_initial * (TRANSFER_CAP + 1e-12));
                    worst = worst.max(report.mass_residual.abs());
                }
                assert!(worst < 1e-9, "{mode:?} seed {seed:#x}: residual {worst}");
            }
        }
    }

    #[test]
    fn empty_and_uniform_fields_do_not_create_a_pattern() {
        for mode in [Transport::Tidal, Transport::Diffusion] {
            for initial in [0.0_f64, 0.25] {
                let mut field = Field::from_density(0, 9, 7, mode, vec![initial; 63]).unwrap();
                for _ in 0..50 {
                    field.step();
                }
                assert!(field
                    .density()
                    .iter()
                    .all(|v| v.to_bits() == initial.to_bits()));
            }
        }
    }

    #[test]
    fn diffusion_wraps_all_four_edges() {
        let mut density = vec![0.0; 35];
        density[0] = 1.0;
        let mut field = Field::from_density(0, 7, 5, Transport::Diffusion, density).unwrap();
        field.step();
        for i in [1, 6, 7, 28] {
            assert_eq!(field.density()[i], TRANSFER_CAP * DIFFUSION_WEIGHT);
        }
        assert!(field.observe(0.0).mass_residual.abs() < 1e-12);
    }

    #[test]
    fn translating_initial_conditions_translates_the_entire_field_across_the_seam() {
        let w = 21;
        let h = 14;
        let mut left = Field::seeded(9, w, h, Transport::Tidal).unwrap();
        let index = |i: usize| ((i / w + 4) % h) * w + (i % w + 3) % w;
        let mut shifted = vec![0.0; w * h];
        for (i, value) in left.density().iter().copied().enumerate() {
            shifted[index(i)] = value;
        }
        let mut right = Field::from_density(9, w, h, Transport::Tidal, shifted).unwrap();
        for _ in 0..100 {
            left.step();
            right.step();
        }
        for (i, value) in left.density().iter().copied().enumerate() {
            assert_eq!(right.density()[index(i)].to_bits(), value.to_bits());
        }
    }

    #[test]
    fn alternating_checkerboard_mode_decays_instead_of_amplifying() {
        let w = 24;
        let h = 16;
        let density = (0..w * h)
            .map(|i| if (i / w + i % w) % 2 == 0 { 0.23 } else { 0.27 })
            .collect();
        let mut field = Field::from_density(0, w, h, Transport::Tidal, density).unwrap();
        let initial = field.observe(0.0);
        for _ in 0..50 {
            field.step();
        }
        let final_state = field.observe(0.0);
        assert!(final_state.density_variance < initial.density_variance * 0.001);
        assert!(final_state.mass_residual.abs() < 1e-10);
    }

    #[test]
    fn matched_control_starts_identically_and_then_evolves_differently() {
        let mut a = Field::seeded(7, 37, 24, Transport::Tidal).unwrap();
        let mut b = Field::seeded(7, 37, 24, Transport::Diffusion).unwrap();
        assert_eq!(a.density(), b.density());
        let initial = b.observe(0.0).density_variance;
        for _ in 0..100 {
            a.step();
            b.step();
        }
        assert_ne!(a.density(), b.density());
        assert!(b.observe(0.0).density_variance < initial);
    }

    #[test]
    fn bounds_reject_invalid_workloads() {
        assert!(Field::seeded(0, usize::MAX, 6, Transport::Tidal).is_err());
        assert!(Field::from_density(0, 5, 5, Transport::Tidal, vec![f64::NAN; 25]).is_err());
        assert!(Field::from_density(0, 5, 5, Transport::Tidal, vec![-0.1; 25]).is_err());
        assert!(Field::from_density(0, 5, 5, Transport::Tidal, vec![0.5; 24]).is_err());
    }
}
