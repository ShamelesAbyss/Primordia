//! Morphospace fingerprints: a fixed-length, normalized description of an
//! organism's body and behaviour, used to cluster specimens into species.
//!
//! A fingerprint combines
//! * instantaneous morphology from the census [`Component`] (area,
//!   compactness, eccentricity, radius of gyration),
//! * a **rotation-invariant radial mass profile** sampled from the field, and
//! * behaviour integrated over the organism's tracked life ([`Track`]): mean
//!   speed, turning rate, pulsation and fission rate.
//!
//! # Feature space
//!
//! [`Fingerprint::features`] maps a fingerprint to a vector in which one unit
//! is roughly "a clearly visible difference", so that plain Euclidean
//! distance is meaningful across heterogeneous features:
//!
//! | feature            | transform                    | 1 unit ≈            |
//! |--------------------|------------------------------|---------------------|
//! | size               | `ln(area) / 1.0`             | 2.7× area           |
//! | compactness        | `c / 0.25`                   |                     |
//! | eccentricity       | `e / 0.30`                   |                     |
//! | spread             | `(Rg/√area) / 0.20`          | (scale-free)        |
//! | speed              | `ln(1 + v/0.1)`              | 2.7× (speed + 0.1)  |
//! | turning            | `ω / 0.8` (rad/tick)         |                     |
//! | pulsation          | `CV(area) / 0.25`            |                     |
//! | radial profile ×8  | `p_k / 0.35`                 |                     |
//!
//! Behavioural scales are deliberately generous: centroid jitter makes
//! speed, turning and pulsation noisy, and over-tight scales split one
//! morphotype into many "species".
//!
//! Channel composition enters [`Fingerprint::distance`] separately as a
//! total-variation term, so organisms of different "colour" separate even
//! when shaped alike.

use serde::{Deserialize, Serialize};

use crate::census::{composition_similarity, torus_delta, Organism};

/// Number of radial bins in the shape signature.
pub const RADIAL_BINS: usize = 8;

/// Weight of the composition total-variation distance in morphospace.
const COMPOSITION_SCALE: f32 = 0.3;

/// A morphospace point describing one specimen (or a species mean).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fingerprint {
    pub area: f32,
    pub compactness: f32,
    pub eccentricity: f32,
    pub radius_of_gyration: f32,
    /// Mean speed over the tracked life, cells/tick.
    pub speed: f32,
    /// Mean absolute heading change, rad/tick (only while moving).
    pub turning: f32,
    /// Coefficient of variation of area over the tracked life.
    pub pulsation: f32,
    /// Fissions per 100 ticks over the tracked life.
    pub fission_rate: f32,
    /// Mass fraction in concentric rings of width `R/8` around the centroid,
    /// where `R` is the bounding radius. Sums to 1 (or all zero).
    pub radial_profile: [f32; RADIAL_BINS],
    /// Normalized per-channel mass.
    pub composition: Vec<f32>,
    pub dominant_channel: usize,
}

/// Number of entries in [`Fingerprint::features`].
pub const FEATURE_DIM: usize = 7 + RADIAL_BINS;

impl Fingerprint {
    /// Scale-free spread `Rg / √area` (≈ 0.40 for a disc, larger for rings
    /// and filaments).
    pub fn spread(&self) -> f32 {
        self.radius_of_gyration / self.area.max(1.0).sqrt()
    }

    /// Normalized feature vector (see module docs for the scaling).
    pub fn features(&self) -> [f32; FEATURE_DIM] {
        let mut f = [0.0; FEATURE_DIM];
        f[0] = self.area.max(1.0).ln();
        f[1] = self.compactness / 0.25;
        f[2] = self.eccentricity / 0.30;
        f[3] = self.spread() / 0.20;
        f[4] = (1.0 + self.speed.max(0.0) / 0.1).ln();
        f[5] = self.turning / 0.8;
        f[6] = self.pulsation / 0.25;
        for (k, p) in self.radial_profile.iter().enumerate() {
            f[7 + k] = p / 0.35;
        }
        f
    }

    /// Morphospace distance: Euclidean over [`features`](Self::features) plus
    /// a composition term `TV(a, b) / 0.3` combined in quadrature.
    pub fn distance(&self, other: &Fingerprint) -> f32 {
        let a = self.features();
        let b = other.features();
        let mut s: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
        let tv = 1.0 - composition_similarity(&self.composition, &other.composition);
        let c = tv / COMPOSITION_SCALE;
        s += c * c;
        s.sqrt()
    }

    /// Move this fingerprint towards `other` by fraction `alpha`
    /// (incremental mean: `alpha = 1/n`).
    pub fn blend(&mut self, other: &Fingerprint, alpha: f32) {
        let mix = |a: &mut f32, b: f32| *a += (b - *a) * alpha;
        mix(&mut self.area, other.area);
        mix(&mut self.compactness, other.compactness);
        mix(&mut self.eccentricity, other.eccentricity);
        mix(&mut self.radius_of_gyration, other.radius_of_gyration);
        mix(&mut self.speed, other.speed);
        mix(&mut self.turning, other.turning);
        mix(&mut self.pulsation, other.pulsation);
        mix(&mut self.fission_rate, other.fission_rate);
        for (a, &b) in self.radial_profile.iter_mut().zip(&other.radial_profile) {
            mix(a, b);
        }
        if self.composition.len() == other.composition.len() {
            for (a, &b) in self.composition.iter_mut().zip(&other.composition) {
                mix(a, b);
            }
            self.dominant_channel = self
                .composition
                .iter()
                .enumerate()
                .fold((0, f32::MIN), |b, (c, &v)| if v > b.1 { (c, v) } else { b })
                .0;
        }
    }

    /// Stable 64-bit hash of the coarsely quantized fingerprint (FNV-1a).
    /// Nearby fingerprints usually share a hash; names derive from it.
    pub fn hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |v: i64| {
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for f in self.features() {
            eat((f * 2.0).round() as i64);
        }
        eat(self.dominant_channel as i64);
        h
    }
}

/// Rotation-invariant radial mass profile around `centroid`.
///
/// Every cell within distance `radius` (minimal-image deltas on the
/// `w × h` torus) whose strongest channel exceeds `threshold` contributes its
/// total mass to ring `⌊8 r / radius⌋`. Because the profile depends only on
/// `r = |Δ|`, it is exactly invariant under lattice rotations by 90° and
/// reflections, and approximately invariant under arbitrary rotations.
/// The result is normalized to sum to 1 (all zeros if nothing qualifies).
pub fn radial_profile(
    field: &[f32],
    w: usize,
    h: usize,
    channels: usize,
    centroid: (f32, f32),
    radius: f32,
    threshold: f32,
) -> [f32; RADIAL_BINS] {
    let mut bins = [0f64; RADIAL_BINS];
    if w == 0 || h == 0 || channels == 0 {
        return [0.0; RADIAL_BINS];
    }
    let radius = radius.max(0.5);
    let reach = radius.ceil() as i32 + 1;
    let (cx, cy) = centroid;
    let (bx, by) = (cx.round() as i32, cy.round() as i32);
    // Never visit a cell twice on small tori.
    let rx = reach.min((w as i32 - 1) / 2);
    let ry = reach.min((h as i32 - 1) / 2);
    for oy in -ry..=ry {
        let y = (by + oy).rem_euclid(h as i32) as usize;
        let dy = torus_delta(cy, y as f32, h as f32);
        for ox in -rx..=rx {
            let x = (bx + ox).rem_euclid(w as i32) as usize;
            let dx = torus_delta(cx, x as f32, w as f32);
            let r = (dx * dx + dy * dy).sqrt();
            if r > radius {
                continue;
            }
            let i = (y * w + x) * channels;
            let cell = &field[i..i + channels];
            let max = cell.iter().copied().fold(0.0f32, f32::max);
            if max <= threshold {
                continue;
            }
            let m: f32 = cell.iter().sum();
            let k = ((r / radius * RADIAL_BINS as f32) as usize).min(RADIAL_BINS - 1);
            bins[k] += m as f64;
        }
    }
    let total: f64 = bins.iter().sum();
    let mut out = [0.0; RADIAL_BINS];
    if total > 0.0 {
        for (o, b) in out.iter_mut().zip(&bins) {
            *o = (b / total) as f32;
        }
    }
    out
}

/// Running behavioural statistics for one tracked organism.
#[derive(Clone, Debug, Default)]
pub struct Track {
    /// Census `born_tick` of the organism, used to detect id reuse.
    pub born_tick: u64,
    pub observations: u32,
    pub first_tick: u64,
    pub last_tick: u64,
    sum_area: f64,
    sum_area2: f64,
    sum_compactness: f64,
    sum_eccentricity: f64,
    sum_rg: f64,
    sum_speed: f64,
    sum_turning: f64,
    turning_ticks: f64,
    last_heading: Option<f32>,
    pub fissions: u32,
    /// Species this organism was classified into, once mature.
    pub species: Option<u64>,
}

impl Track {
    pub fn new(tick: u64, born_tick: u64) -> Self {
        Self {
            born_tick,
            first_tick: tick,
            last_tick: tick,
            ..Self::default()
        }
    }

    /// Fold in one census observation of the organism.
    pub fn record(&mut self, o: &Organism, tick: u64) {
        let dt = tick.saturating_sub(self.last_tick).max(1) as f64;
        let a = o.body.area as f64;
        self.observations += 1;
        self.sum_area += a;
        self.sum_area2 += a * a;
        self.sum_compactness += o.body.compactness as f64;
        self.sum_eccentricity += o.body.eccentricity as f64;
        self.sum_rg += o.body.radius_of_gyration as f64;
        if self.observations > 1 {
            self.sum_speed += o.speed as f64;
            if o.speed > 0.05 {
                let heading = o.velocity.1.atan2(o.velocity.0);
                if let Some(prev) = self.last_heading {
                    let d = torus_delta(prev, heading, std::f32::consts::TAU).abs();
                    self.sum_turning += d as f64;
                    self.turning_ticks += dt;
                }
                self.last_heading = Some(heading);
            } else {
                self.last_heading = None;
            }
        }
        self.last_tick = tick;
    }

    /// Build the fingerprint from the accumulated history plus the current
    /// body (`o`) and its radial profile.
    pub fn fingerprint(&self, o: &Organism, radial: [f32; RADIAL_BINS]) -> Fingerprint {
        let n = self.observations.max(1) as f64;
        let mean_a = self.sum_area / n;
        let var_a = (self.sum_area2 / n - mean_a * mean_a).max(0.0);
        let moves = (self.observations.saturating_sub(1)).max(1) as f64;
        let life = (self.last_tick.saturating_sub(self.first_tick)).max(1) as f64;
        Fingerprint {
            area: mean_a as f32,
            compactness: (self.sum_compactness / n) as f32,
            eccentricity: (self.sum_eccentricity / n) as f32,
            radius_of_gyration: (self.sum_rg / n) as f32,
            speed: (self.sum_speed / moves) as f32,
            turning: if self.turning_ticks > 0.0 {
                (self.sum_turning / self.turning_ticks) as f32
            } else {
                0.0
            },
            pulsation: if mean_a > 0.0 {
                (var_a.sqrt() / mean_a) as f32
            } else {
                0.0
            },
            fission_rate: (self.fissions as f64 * 100.0 / life) as f32,
            radial_profile: radial,
            composition: o.body.composition.clone(),
            dominant_channel: o.body.dominant_channel,
        }
    }
}
