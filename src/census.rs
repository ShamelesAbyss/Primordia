//! Organism census: turning a continuous multi-channel Lenia field into
//! discrete, tracked creatures.
//!
//! The census is the "microscope" of Primordia. It runs in three stages:
//!
//! 1. **Segmentation** ([`segment`], [`segment_with_labels`]). Every cell is
//!    reduced to a scalar density (sum or max over channels), thresholded into
//!    a binary mask, and the mask is split into 8-connected components on the
//!    periodic torus with a union-find (disjoint-set) structure. Components
//!    smaller than [`CensusConfig::min_cells`] are discarded as noise.
//! 2. **Morphometry**. For every component we measure area, mass, a
//!    torus-correct mass-weighted centroid, radius of gyration, bounding
//!    radius, a normalized channel-composition vector, its dominant channel,
//!    4-connected perimeter, compactness, and eccentricity/orientation from
//!    the 2x2 inertia tensor.
//! 3. **Tracking** ([`Census::observe`]). Components in consecutive frames are
//!    matched (predicted-centroid distance + composition similarity + area
//!    overlap, greedy assignment), giving persistent IDs, velocities, ages and
//!    the lifecycle events birth, death, fission and fusion.
//!
//! # Union-find on a torus
//!
//! Each cell `i = y * w + x` starts as its own set. For every active cell we
//! union it with its active neighbours to the E, SE, S and SW, with
//! coordinates taken modulo `w` and `h`; together with the symmetric unions
//! issued by the other cells this covers all 8 neighbours, so components that
//! straddle the wrap seams are joined automatically. `find` uses *path
//! halving* and `union` links by *size*, which together give an amortized cost
//! of `O(α(N))` per operation (α = inverse Ackermann, ≤ 4 for any realistic
//! N), i.e. effectively linear segmentation.
//!
//! # Centroids on a torus
//!
//! The arithmetic mean of raw coordinates is wrong on a torus: a blob covering
//! columns `w-2, w-1, 0, 1` would average to `w/2`, the opposite side of the
//! world. Instead each axis is mapped onto a circle, `θ = 2π x / w`, and we take
//! the mass-weighted *circular mean*
//!
//! ```text
//! θ̄ = atan2( Σ mᵢ sin θᵢ , Σ mᵢ cos θᵢ ),   x̄ = w θ̄ / 2π  (mod w)
//! ```
//!
//! The circular mean is seam-independent but slightly biased for asymmetric
//! shapes (it is the mean of the *projection onto the circle*, not of the
//! positions). We therefore use it only as an anchor `a` and then refine with
//! the exact arithmetic mean of minimal-image displacements,
//! `x̄ = a + Σ mᵢ δ(xᵢ, a) / Σ mᵢ`, where `δ(p, q)` is the signed shortest
//! displacement on the circle in `[-w/2, w/2)`. For any component spanning less
//! than half the torus this is exactly the planar centre of mass of the
//! unwrapped blob. All second moments use the same minimal-image deltas.
//!
//! # Performance
//!
//! Segmentation is a handful of linear passes over the grid with no per-cell
//! allocation. On a 200x144x13 field it runs well under the 3 ms budget in
//! release builds (see the `segment_is_fast` test in `tests/census.rs`, run
//! with `cargo test --release`).

use std::collections::{HashMap, VecDeque};
use std::f64::consts::TAU;

use crate::world::World;

/// Limit for the opt-in headless census while association considers all pairs.
/// The simulation is independent of this observer budget.
pub const MAX_CENSUS_CELLS: usize = 32 * 1024;

/// Sentinel label for cells that do not belong to any (kept) component.
pub const NO_LABEL: u32 = u32::MAX;

/// How a multi-channel cell is reduced to one scalar density for thresholding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensityMeasure {
    /// Sum of all channels (can exceed 1 when channels overlap).
    Total,
    /// Strongest single channel (always in `0..=1`).
    MaxChannel,
}

/// Rule used to pick the binarization threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Threshold {
    /// Cells with density strictly greater than this value are active.
    Fixed(f32),
    /// Otsu's method over all cells whose density exceeds `floor`.
    ///
    /// Otsu picks the threshold `t` that maximizes the between-class variance
    /// `ω₀ ω₁ (μ₀ − μ₁)²` of a 256-bin histogram, which is equivalent to
    /// minimizing the within-class variance. Excluding the near-empty vacuum
    /// (`≤ floor`) keeps the overwhelmingly common background from dominating
    /// the histogram. The result is never below `floor`.
    Otsu { floor: f32 },
    /// `fraction × mean(density of cells above floor)`, never below `floor`.
    MeanFraction { fraction: f32, floor: f32 },
}

/// Tunable parameters for segmentation and tracking.
#[derive(Clone, Debug, PartialEq)]
pub struct CensusConfig {
    pub measure: DensityMeasure,
    pub threshold: Threshold,
    /// Components with fewer cells are treated as noise and dropped.
    pub min_cells: usize,
    /// Gate (in cells) on the distance between a predicted and observed
    /// centroid for two components to be considered the same organism.
    /// Pairs whose bodies overlap are always admissible.
    pub max_match_distance: f32,
    /// Weight of the composition dissimilarity (`0..=1`) in the matching cost.
    pub composition_weight: f32,
    /// Weight of the area-overlap bonus (`0..=1`) in the matching cost.
    pub overlap_weight: f32,
    /// Maximum number of events retained in [`Census::event_log`].
    pub event_log_capacity: usize,
    /// Speed (cells/tick) above which an organism counts as "moving".
    pub moving_speed: f32,
}

impl Default for CensusConfig {
    fn default() -> Self {
        Self {
            // Max-channel is the default: in dense multi-channel worlds the
            // channel *sum* forms a near-uniform percolating sea (seed 42 at
            // tick 200: 10th percentile 1.54, max 2.11), whereas the strongest
            // single channel cleanly separates bodies from background.
            measure: DensityMeasure::MaxChannel,
            threshold: Threshold::Otsu { floor: 0.05 },
            min_cells: 4,
            max_match_distance: 8.0,
            composition_weight: 0.5,
            overlap_weight: 0.5,
            event_log_capacity: 256,
            moving_speed: 0.02,
        }
    }
}

/// One connected blob of above-threshold cells and its morphometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    /// Index of this component within its segmentation (matches the label map).
    pub label: u32,
    /// Number of cells.
    pub area: usize,
    /// Total mass: sum over cells and channels of the field value.
    pub mass: f32,
    /// Mass-weighted torus centroid, `x ∈ [0, w)`, `y ∈ [0, h)`.
    pub centroid: (f32, f32),
    /// `sqrt(Σ m |r − r̄|² / Σ m)` using minimal-image deltas.
    pub radius_of_gyration: f32,
    /// Largest (unweighted) distance from the centroid to a member cell.
    pub bounding_radius: f32,
    /// Per-channel mass divided by total mass (sums to 1).
    pub composition: Vec<f32>,
    /// `argmax` of [`Component::composition`]; doubles as the "species".
    pub dominant_channel: usize,
    /// Number of 4-neighbour edges between the component and the outside.
    pub perimeter: usize,
    /// Lattice isoperimetric quotient `16 A / P²`: 1 for a square, ≈ π/4 for
    /// a digital disc, → 0 for filaments.
    pub compactness: f32,
    /// `sqrt(1 − λ₂/λ₁)` from the mass-weighted inertia (covariance) tensor:
    /// 0 for isotropic blobs, → 1 for elongated ones.
    pub eccentricity: f32,
    /// Major-axis angle in radians, `½ atan2(2 Ixy, Ixx − Iyy)`.
    pub orientation: f32,
}

/// Full output of segmentation, including the per-cell label map.
#[derive(Clone, Debug, PartialEq)]
pub struct Segmentation {
    pub w: usize,
    pub h: usize,
    /// Threshold actually used (after adaptive selection).
    pub threshold: f32,
    pub components: Vec<Component>,
    /// `labels[y * w + x]` = component index, or [`NO_LABEL`].
    pub labels: Vec<u32>,
}

/// Signed minimal-image displacement `to − from` on a circle of length `period`,
/// in `[-period/2, period/2)`.
#[inline]
pub fn torus_delta(from: f32, to: f32, period: f32) -> f32 {
    let d = (to - from).rem_euclid(period);
    if d >= period * 0.5 {
        d - period
    } else {
        d
    }
}

/// Shortest Euclidean distance between two points on a `w × h` torus.
#[inline]
pub fn torus_distance(a: (f32, f32), b: (f32, f32), w: usize, h: usize) -> f32 {
    let dx = torus_delta(a.0, b.0, w as f32);
    let dy = torus_delta(a.1, b.1, h as f32);
    (dx * dx + dy * dy).sqrt()
}

/// Shannon entropy `H = −Σ pᵢ ln pᵢ` (nats) of a count histogram.
/// Zero counts are ignored; an empty or single-class histogram gives 0.
pub fn shannon_entropy(counts: &[usize]) -> f64 {
    let total: usize = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.ln()
        })
        .sum::<f64>()
        .max(0.0)
}

/// Compact disjoint-set forest with union by size and path halving.
struct UnionFind {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            size: vec![1; n],
        }
    }

    #[inline]
    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let gp = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    #[inline]
    fn union(&mut self, a: u32, b: u32) {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.size[ra as usize] < self.size[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        self.size[ra as usize] += self.size[rb as usize];
    }
}

fn density_field(field: &[f32], channels: usize, measure: DensityMeasure) -> Vec<f32> {
    match measure {
        DensityMeasure::Total => field
            .chunks_exact(channels)
            .map(|c| c.iter().sum())
            .collect(),
        DensityMeasure::MaxChannel => field
            .chunks_exact(channels)
            .map(|c| c.iter().copied().fold(0.0f32, f32::max))
            .collect(),
    }
}

fn otsu_threshold(density: &[f32], floor: f32) -> f32 {
    const BINS: usize = 256;
    let vmax = density.iter().copied().fold(floor, f32::max);
    if vmax <= floor {
        return floor;
    }
    let width = (vmax - floor) / BINS as f32;
    let mut hist = [0u32; BINS];
    let mut n = 0u64;
    for &v in density {
        if v > floor {
            let b = (((v - floor) / width) as usize).min(BINS - 1);
            hist[b] += 1;
            n += 1;
        }
    }
    if n < 2 {
        return floor;
    }
    let total_sum: f64 = hist
        .iter()
        .enumerate()
        .map(|(i, &c)| i as f64 * c as f64)
        .sum();
    let (mut w0, mut sum0) = (0f64, 0f64);
    let (mut best, mut best_t) = (-1f64, None);
    for (t, &c) in hist.iter().enumerate().take(BINS - 1) {
        w0 += c as f64;
        sum0 += t as f64 * c as f64;
        let w1 = n as f64 - w0;
        if w0 == 0.0 || w1 == 0.0 {
            continue;
        }
        let m0 = sum0 / w0;
        let m1 = (total_sum - sum0) / w1;
        let between = w0 * w1 * (m0 - m1) * (m0 - m1);
        if between > best {
            best = between;
            best_t = Some(t);
        }
    }
    match best_t {
        // Class 0 = bins 0..=t, so the cut is the upper edge of bin t.
        Some(t) if best > 0.0 => floor + (t as f32 + 1.0) * width,
        _ => floor,
    }
}

fn pick_threshold(density: &[f32], rule: Threshold) -> f32 {
    match rule {
        Threshold::Fixed(t) => t,
        Threshold::Otsu { floor } => otsu_threshold(density, floor),
        Threshold::MeanFraction { fraction, floor } => {
            let (mut s, mut n) = (0f64, 0usize);
            for &v in density {
                if v > floor {
                    s += v as f64;
                    n += 1;
                }
            }
            if n == 0 {
                floor
            } else {
                ((s / n as f64) as f32 * fraction).max(floor)
            }
        }
    }
}

/// Segment a raw field (layout `(y * w + x) * channels + c`) into components.
/// Convenience wrapper around [`segment_with_labels`].
pub fn segment(
    field: &[f32],
    w: usize,
    h: usize,
    channels: usize,
    config: &CensusConfig,
) -> Vec<Component> {
    segment_with_labels(field, w, h, channels, config).components
}

/// Segment a field and also return the per-cell label map and threshold used.
///
/// # Panics
/// If `field.len() != w * h * channels`.
pub fn segment_with_labels(
    field: &[f32],
    w: usize,
    h: usize,
    channels: usize,
    config: &CensusConfig,
) -> Segmentation {
    let n = w * h;
    assert_eq!(field.len(), n * channels, "field size must be w*h*channels");
    if n == 0 || channels == 0 {
        return Segmentation {
            w,
            h,
            threshold: 0.0,
            components: Vec::new(),
            labels: vec![NO_LABEL; n],
        };
    }

    let density = density_field(field, channels, config.measure);
    let threshold = pick_threshold(&density, config.threshold);
    let active: Vec<bool> = density.iter().map(|&v| v > threshold).collect();

    // --- Connected components (8-connectivity, periodic) ---
    let mut uf = UnionFind::new(n);
    for y in 0..h {
        let yd = if y + 1 == h { 0 } else { y + 1 };
        for x in 0..w {
            let i = y * w + x;
            if !active[i] {
                continue;
            }
            let xr = if x + 1 == w { 0 } else { x + 1 };
            let xl = if x == 0 { w - 1 } else { x - 1 };
            for j in [y * w + xr, yd * w + xr, yd * w + x, yd * w + xl] {
                if active[j] {
                    uf.union(i as u32, j as u32);
                }
            }
        }
    }

    // Map surviving roots to dense labels, in raster order of first cell.
    let mut root_label = vec![NO_LABEL; n];
    let mut labels = vec![NO_LABEL; n];
    let mut next_label = 0u32;
    for i in 0..n {
        if !active[i] {
            continue;
        }
        let r = uf.find(i as u32) as usize;
        if uf.size[r] as usize >= config.min_cells.max(1) {
            if root_label[r] == NO_LABEL {
                root_label[r] = next_label;
                next_label += 1;
            }
            labels[i] = root_label[r];
        }
    }
    let k = next_label as usize;
    if k == 0 {
        return Segmentation {
            w,
            h,
            threshold,
            components: Vec::new(),
            labels,
        };
    }

    // --- Pass 1: area, mass, channel masses, circular sums ---
    let (wf, hf) = (w as f64, h as f64);
    let cos_x: Vec<(f64, f64)> = (0..w).map(|x| (TAU * x as f64 / wf).sin_cos()).collect();
    let cos_y: Vec<(f64, f64)> = (0..h).map(|y| (TAU * y as f64 / hf).sin_cos()).collect();
    let mut area = vec![0usize; k];
    let mut mass = vec![0f64; k];
    let mut chan = vec![0f64; k * channels];
    let mut circ = vec![[0f64; 4]; k]; // sin x, cos x, sin y, cos y
    for (y, &(sy, cy)) in cos_y.iter().enumerate() {
        for (x, &(sx, cx)) in cos_x.iter().enumerate() {
            let i = y * w + x;
            let l = labels[i];
            if l == NO_LABEL {
                continue;
            }
            let l = l as usize;
            let cell = &field[i * channels..(i + 1) * channels];
            let mut m = 0f64;
            for (acc, &v) in chan[l * channels..(l + 1) * channels].iter_mut().zip(cell) {
                *acc += v as f64;
                m += v as f64;
            }
            area[l] += 1;
            mass[l] += m;
            let c = &mut circ[l];
            c[0] += m * sx;
            c[1] += m * cx;
            c[2] += m * sy;
            c[3] += m * cy;
        }
    }
    let anchor: Vec<(f64, f64)> = circ
        .iter()
        .map(|c| {
            let ax = (c[0].atan2(c[1]) / TAU * wf).rem_euclid(wf);
            let ay = (c[2].atan2(c[3]) / TAU * hf).rem_euclid(hf);
            (ax, ay)
        })
        .collect();

    let delta = |from: f64, to: f64, p: f64| -> f64 {
        let d = (to - from).rem_euclid(p);
        if d >= p * 0.5 {
            d - p
        } else {
            d
        }
    };

    // --- Pass 2: exact centroid refinement around the anchor ---
    let mut shift = vec![(0f64, 0f64); k];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let l = labels[i];
            if l == NO_LABEL {
                continue;
            }
            let l = l as usize;
            let m: f64 = field[i * channels..(i + 1) * channels]
                .iter()
                .map(|&v| v as f64)
                .sum();
            shift[l].0 += m * delta(anchor[l].0, x as f64, wf);
            shift[l].1 += m * delta(anchor[l].1, y as f64, hf);
        }
    }
    let centroid: Vec<(f64, f64)> = (0..k)
        .map(|l| {
            let mm = mass[l].max(f64::MIN_POSITIVE);
            (
                (anchor[l].0 + shift[l].0 / mm).rem_euclid(wf),
                (anchor[l].1 + shift[l].1 / mm).rem_euclid(hf),
            )
        })
        .collect();

    // --- Pass 3: second moments, bounding radius, perimeter ---
    let mut ixx = vec![0f64; k];
    let mut iyy = vec![0f64; k];
    let mut ixy = vec![0f64; k];
    let mut rmax2 = vec![0f64; k];
    let mut perim = vec![0usize; k];
    for y in 0..h {
        let yu = if y == 0 { h - 1 } else { y - 1 };
        let yd = if y + 1 == h { 0 } else { y + 1 };
        for x in 0..w {
            let i = y * w + x;
            let lab = labels[i];
            if lab == NO_LABEL {
                continue;
            }
            let l = lab as usize;
            let m: f64 = field[i * channels..(i + 1) * channels]
                .iter()
                .map(|&v| v as f64)
                .sum();
            let dx = delta(centroid[l].0, x as f64, wf);
            let dy = delta(centroid[l].1, y as f64, hf);
            ixx[l] += m * dx * dx;
            iyy[l] += m * dy * dy;
            ixy[l] += m * dx * dy;
            rmax2[l] = rmax2[l].max(dx * dx + dy * dy);
            let xl = if x == 0 { w - 1 } else { x - 1 };
            let xr = if x + 1 == w { 0 } else { x + 1 };
            for j in [yu * w + x, yd * w + x, y * w + xl, y * w + xr] {
                if labels[j] != lab {
                    perim[l] += 1;
                }
            }
        }
    }

    let components = (0..k)
        .map(|l| {
            let mm = mass[l].max(f64::MIN_POSITIVE);
            let (cxx, cyy, cxy) = (ixx[l] / mm, iyy[l] / mm, ixy[l] / mm);
            // Eigenvalues of [[cxx, cxy], [cxy, cyy]].
            let tr = cxx + cyy;
            let disc = (((cxx - cyy) * 0.5).powi(2) + cxy * cxy).sqrt();
            let l1 = tr * 0.5 + disc;
            let l2 = (tr * 0.5 - disc).max(0.0);
            let eccentricity = if l1 > 1e-12 {
                (1.0 - l2 / l1).max(0.0).sqrt()
            } else {
                0.0
            };
            let composition: Vec<f32> = chan[l * channels..(l + 1) * channels]
                .iter()
                .map(|&c| (c / mm) as f32)
                .collect();
            let dominant_channel = composition
                .iter()
                .enumerate()
                .fold((0, f32::MIN), |b, (c, &v)| if v > b.1 { (c, v) } else { b })
                .0;
            let p = perim[l].max(1) as f64;
            Component {
                label: l as u32,
                area: area[l],
                mass: mass[l] as f32,
                centroid: (centroid[l].0 as f32, centroid[l].1 as f32),
                radius_of_gyration: tr.max(0.0).sqrt() as f32,
                bounding_radius: rmax2[l].sqrt() as f32,
                composition,
                dominant_channel,
                perimeter: perim[l],
                compactness: (16.0 * area[l] as f64 / (p * p)).min(1.0) as f32,
                eccentricity: eccentricity as f32,
                orientation: (0.5 * (2.0 * cxy).atan2(cxx - cyy)) as f32,
            }
        })
        .collect();

    Segmentation {
        w,
        h,
        threshold,
        components,
        labels,
    }
}

/// Composition similarity `1 − ½ Σ |aᵢ − bᵢ|` (one minus total-variation
/// distance) in `0..=1`; 1 means identical channel mixes.
pub fn composition_similarity(a: &[f32], b: &[f32]) -> f32 {
    let tv: f32 = a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() * 0.5;
    (1.0 - tv).clamp(0.0, 1.0)
}

/// A tracked creature: a [`Component`] plus identity and kinematics.
#[derive(Clone, Debug, PartialEq)]
pub struct Organism {
    /// Persistent identifier, unique for the lifetime of the [`Census`].
    pub id: u64,
    /// Parent organism if this one was produced by fission.
    pub parent: Option<u64>,
    pub born_tick: u64,
    /// Ticks since first observation (`tick − born_tick`).
    pub age: u64,
    /// Torus-aware centroid displacement per tick since the previous frame.
    pub velocity: (f32, f32),
    pub speed: f32,
    /// Cumulative path length of the centroid, in cells.
    pub distance_travelled: f32,
    pub body: Component,
}

/// Lifecycle events detected between consecutive observations.
#[derive(Clone, Debug, PartialEq)]
pub enum CensusEvent {
    Birth {
        tick: u64,
        id: u64,
        at: (f32, f32),
    },
    Death {
        tick: u64,
        id: u64,
        age: u64,
        at: (f32, f32),
    },
    /// `parent` split into `children`. The child that continues the parent's
    /// track keeps the parent's id and is listed first.
    Fission {
        tick: u64,
        parent: u64,
        children: Vec<u64>,
    },
    /// `parents` merged into `child`, which keeps the id of the parent listed
    /// first (the one the tracker matched).
    Fusion {
        tick: u64,
        parents: Vec<u64>,
        child: u64,
    },
}

/// Population-level summary statistics for one frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PopulationMetrics {
    pub count: usize,
    pub total_area: usize,
    pub mean_area: f32,
    pub max_area: usize,
    pub total_mass: f32,
    /// Number of organisms per dominant channel ("species").
    pub species_counts: Vec<usize>,
    /// Shannon entropy (nats) of `species_counts`.
    pub diversity: f64,
    /// Number of species with at least one organism.
    pub richness: usize,
    /// Oldest moving organism (fallback: oldest, then largest); for UI focus.
    pub most_interesting: Option<u64>,
}

/// The result of one [`Census::observe`] call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CensusFrame {
    pub tick: u64,
    pub threshold: f32,
    pub organisms: Vec<Organism>,
    /// Events detected since the previous observation.
    pub events: Vec<CensusEvent>,
    pub metrics: PopulationMetrics,
}

impl CensusFrame {
    pub fn organism(&self, id: u64) -> Option<&Organism> {
        self.organisms.iter().find(|o| o.id == id)
    }
}

/// Stateful tracker that turns successive fields into a population history.
#[derive(Clone, Debug)]
pub struct Census {
    pub config: CensusConfig,
    frame: CensusFrame,
    /// Label map of the previous frame, indexing into `frame.organisms`.
    prev_labels: Vec<u32>,
    prev_dims: (usize, usize, usize),
    has_prev: bool,
    next_id: u64,
    log: VecDeque<CensusEvent>,
}

impl Census {
    pub fn new(config: CensusConfig) -> Self {
        Self {
            config,
            frame: CensusFrame::default(),
            prev_labels: Vec::new(),
            prev_dims: (0, 0, 0),
            has_prev: false,
            next_id: 1,
            log: VecDeque::new(),
        }
    }

    /// Most recent frame (empty before the first observation).
    pub fn frame(&self) -> &CensusFrame {
        &self.frame
    }

    /// Most recent per-cell labels in row-major order. A kept label indexes
    /// the corresponding organism in `frame()`; other cells are NO_LABEL.
    pub fn labels(&self) -> &[u32] {
        &self.prev_labels
    }

    /// Bounded history of events, oldest first.
    pub fn event_log(&self) -> &VecDeque<CensusEvent> {
        &self.log
    }

    /// Forget all tracking state (e.g. after the world is reseeded/resized).
    pub fn reset(&mut self) {
        let config = self.config.clone();
        *self = Self::new(config);
    }

    /// Analyse the current world state.
    pub fn observe(&mut self, world: &World) -> &CensusFrame {
        self.observe_field(&world.cells, world.w, world.h, world.channels, world.tick)
    }

    /// Analyse a raw field observed at `tick` (no [`World`] needed).
    pub fn observe_field(
        &mut self,
        field: &[f32],
        w: usize,
        h: usize,
        channels: usize,
        tick: u64,
    ) -> &CensusFrame {
        let seg = segment_with_labels(field, w, h, channels, &self.config);
        if self.has_prev && self.prev_dims != (w, h, channels) {
            // Geometry changed: tracking across it is meaningless.
            self.has_prev = false;
            self.frame.organisms.clear();
        }
        let prev = std::mem::take(&mut self.frame.organisms);
        let dt = tick.saturating_sub(self.frame.tick);
        let (organisms, events) = if self.has_prev {
            self.track(&prev, &seg, dt, tick)
        } else {
            self.fresh(&seg, tick)
        };

        for e in &events {
            if self.log.len() >= self.config.event_log_capacity.max(1) {
                self.log.pop_front();
            }
            self.log.push_back(e.clone());
        }
        let metrics = self.metrics(&organisms, channels);
        // Organisms are stored in component order, so seg.labels indexes them.
        self.prev_labels = seg.labels;
        self.prev_dims = (w, h, channels);
        self.has_prev = true;
        self.frame = CensusFrame {
            tick,
            threshold: seg.threshold,
            organisms,
            events,
            metrics,
        };
        &self.frame
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn fresh(&mut self, seg: &Segmentation, tick: u64) -> (Vec<Organism>, Vec<CensusEvent>) {
        let mut orgs = Vec::with_capacity(seg.components.len());
        let mut events = Vec::new();
        for c in &seg.components {
            let id = self.alloc_id();
            events.push(CensusEvent::Birth {
                tick,
                id,
                at: c.centroid,
            });
            orgs.push(new_organism(id, None, tick, (0.0, 0.0), c.clone()));
        }
        (orgs, events)
    }

    fn track(
        &mut self,
        prev: &[Organism],
        seg: &Segmentation,
        dt: u64,
        tick: u64,
    ) -> (Vec<Organism>, Vec<CensusEvent>) {
        let (w, h) = (seg.w, seg.h);
        let (wf, hf) = (w as f32, h as f32);
        let comps = &seg.components;
        let cfg = &self.config;
        let dtf = dt as f32;

        // Overlap counts between previous organisms and new components.
        let mut overlap: HashMap<(u32, u32), u32> = HashMap::new();
        for (&a, &b) in self.prev_labels.iter().zip(&seg.labels) {
            if a != NO_LABEL && b != NO_LABEL {
                *overlap.entry((a, b)).or_insert(0) += 1;
            }
        }

        let predicted: Vec<(f32, f32)> = prev
            .iter()
            .map(|o| {
                (
                    (o.body.centroid.0 + o.velocity.0 * dtf).rem_euclid(wf),
                    (o.body.centroid.1 + o.velocity.1 * dtf).rem_euclid(hf),
                )
            })
            .collect();

        // Candidate pairs with costs.
        let gate = cfg.max_match_distance.max(1e-3);
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (p, po) in prev.iter().enumerate() {
            for (n, nc) in comps.iter().enumerate() {
                let d = torus_distance(predicted[p], nc.centroid, w, h);
                let ov = overlap.get(&(p as u32, n as u32)).copied().unwrap_or(0);
                if d > gate && ov == 0 {
                    continue;
                }
                let ov_frac = ov as f32 / po.body.area.min(nc.area).max(1) as f32;
                let sim = composition_similarity(&po.body.composition, &nc.composition);
                let cost =
                    d / gate + cfg.composition_weight * (1.0 - sim) - cfg.overlap_weight * ov_frac;
                pairs.push((cost, p, n));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

        let mut prev_to_new = vec![usize::MAX; prev.len()];
        let mut new_to_prev = vec![usize::MAX; comps.len()];
        for &(_, p, n) in &pairs {
            if prev_to_new[p] == usize::MAX && new_to_prev[n] == usize::MAX {
                prev_to_new[p] = n;
                new_to_prev[n] = p;
            }
        }

        // Strongest overlap partner for unmatched components / organisms,
        // falling back to spatial proximity within the partner's body radius.
        let best_prev_for = |n: usize| -> Option<usize> {
            let by_overlap = overlap
                .iter()
                .filter(|(&(_, b), _)| b as usize == n)
                .max_by_key(|(&(a, _), &c)| (c, std::cmp::Reverse(a)))
                .map(|(&(a, _), _)| a as usize);
            by_overlap.or_else(|| {
                prev.iter()
                    .enumerate()
                    .map(|(p, o)| {
                        let d = torus_distance(predicted[p], comps[n].centroid, w, h);
                        (d, p, o.body.bounding_radius + 2.0)
                    })
                    .filter(|&(d, _, r)| d <= r)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, p, _)| p)
            })
        };
        let best_new_for = |p: usize| -> Option<usize> {
            let by_overlap = overlap
                .iter()
                .filter(|(&(a, _), _)| a as usize == p)
                .max_by_key(|(&(_, b), &c)| (c, std::cmp::Reverse(b)))
                .map(|(&(_, b), _)| b as usize);
            by_overlap.or_else(|| {
                comps
                    .iter()
                    .enumerate()
                    .map(|(n, c)| {
                        let d = torus_distance(predicted[p], c.centroid, w, h);
                        (d, n, c.bounding_radius + 2.0)
                    })
                    .filter(|&(d, _, r)| d <= r)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, n, _)| n)
            })
        };

        let mut events = Vec::new();
        let mut out: Vec<Option<Organism>> = vec![None; comps.len()];

        // Continuing tracks.
        for (n, &p) in new_to_prev.iter().enumerate() {
            if p == usize::MAX {
                continue;
            }
            let o = &prev[p];
            let c = &comps[n];
            let (velocity, step) = if dt > 0 {
                let dx = torus_delta(o.body.centroid.0, c.centroid.0, wf);
                let dy = torus_delta(o.body.centroid.1, c.centroid.1, hf);
                ((dx / dtf, dy / dtf), (dx * dx + dy * dy).sqrt())
            } else {
                (o.velocity, 0.0)
            };
            out[n] = Some(Organism {
                id: o.id,
                parent: o.parent,
                born_tick: o.born_tick,
                age: tick.saturating_sub(o.born_tick),
                velocity,
                speed: (velocity.0 * velocity.0 + velocity.1 * velocity.1).sqrt(),
                distance_travelled: o.distance_travelled + step,
                body: c.clone(),
            });
        }

        // Unmatched new components: fission offspring or births.
        let mut fissions: Vec<(usize, Vec<u64>)> = Vec::new();
        for n in 0..comps.len() {
            if new_to_prev[n] != usize::MAX {
                continue;
            }
            let id = self.alloc_id();
            let c = &comps[n];
            match best_prev_for(n).filter(|&p| prev_to_new[p] != usize::MAX) {
                Some(p) => {
                    let parent = &prev[p];
                    out[n] = Some(new_organism(
                        id,
                        Some(parent.id),
                        tick,
                        parent.velocity,
                        c.clone(),
                    ));
                    match fissions.iter_mut().find(|(fp, _)| *fp == p) {
                        Some((_, kids)) => kids.push(id),
                        None => fissions.push((p, vec![parent.id, id])),
                    }
                }
                None => {
                    events.push(CensusEvent::Birth {
                        tick,
                        id,
                        at: c.centroid,
                    });
                    out[n] = Some(new_organism(id, None, tick, (0.0, 0.0), c.clone()));
                }
            }
        }
        for (p, children) in fissions {
            events.push(CensusEvent::Fission {
                tick,
                parent: prev[p].id,
                children,
            });
        }

        // Unmatched previous organisms: absorbed (fusion) or dead.
        let mut fusions: Vec<(usize, Vec<u64>)> = Vec::new();
        for (p, o) in prev.iter().enumerate() {
            if prev_to_new[p] != usize::MAX {
                continue;
            }
            match best_new_for(p).filter(|&n| new_to_prev[n] != usize::MAX) {
                Some(n) => match fusions.iter_mut().find(|(fnn, _)| *fnn == n) {
                    Some((_, parents)) => parents.push(o.id),
                    None => fusions.push((n, vec![prev[new_to_prev[n]].id, o.id])),
                },
                None => events.push(CensusEvent::Death {
                    tick,
                    id: o.id,
                    age: tick.saturating_sub(o.born_tick),
                    at: o.body.centroid,
                }),
            }
        }
        for (n, parents) in fusions {
            let child = out[n].as_ref().map(|o| o.id).unwrap_or(parents[0]);
            events.push(CensusEvent::Fusion {
                tick,
                parents,
                child,
            });
        }

        (out.into_iter().flatten().collect(), events)
    }

    fn metrics(&self, orgs: &[Organism], channels: usize) -> PopulationMetrics {
        let mut species_counts = vec![0usize; channels];
        let mut total_area = 0;
        let mut max_area = 0;
        let mut total_mass = 0.0;
        for o in orgs {
            if let Some(s) = species_counts.get_mut(o.body.dominant_channel) {
                *s += 1;
            }
            total_area += o.body.area;
            max_area = max_area.max(o.body.area);
            total_mass += o.body.mass;
        }
        let count = orgs.len();
        let key = |o: &&Organism| (o.age, o.body.area, std::cmp::Reverse(o.id));
        let most_interesting = orgs
            .iter()
            .filter(|o| o.speed >= self.config.moving_speed)
            .max_by_key(key)
            .or_else(|| orgs.iter().max_by_key(key))
            .map(|o| o.id);
        PopulationMetrics {
            count,
            total_area,
            mean_area: if count > 0 {
                total_area as f32 / count as f32
            } else {
                0.0
            },
            max_area,
            total_mass,
            diversity: shannon_entropy(&species_counts),
            richness: species_counts.iter().filter(|&&c| c > 0).count(),
            species_counts,
            most_interesting,
        }
    }
}

fn new_organism(
    id: u64,
    parent: Option<u64>,
    tick: u64,
    velocity: (f32, f32),
    body: Component,
) -> Organism {
    Organism {
        id,
        parent,
        born_tick: tick,
        age: 0,
        velocity,
        speed: (velocity.0 * velocity.0 + velocity.1 * velocity.1).sqrt(),
        distance_travelled: 0.0,
        body,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> CensusConfig {
        CensusConfig {
            threshold: Threshold::Fixed(0.1),
            min_cells: 3,
            ..CensusConfig::default()
        }
    }

    struct Field {
        w: usize,
        h: usize,
        ch: usize,
        data: Vec<f32>,
    }

    impl Field {
        fn new(w: usize, h: usize, ch: usize) -> Self {
            Self {
                w,
                h,
                ch,
                data: vec![0.0; w * h * ch],
            }
        }
        fn set(&mut self, x: i32, y: i32, c: usize, v: f32) {
            let x = x.rem_euclid(self.w as i32) as usize;
            let y = y.rem_euclid(self.h as i32) as usize;
            self.data[(y * self.w + x) * self.ch + c] = v;
        }
        /// Filled square of side `2r+1` centred on (cx, cy), wrapping.
        fn square(&mut self, cx: i32, cy: i32, r: i32, c: usize, v: f32) {
            for dy in -r..=r {
                for dx in -r..=r {
                    self.set(cx + dx, cy + dy, c, v);
                }
            }
        }
        fn disc(&mut self, cx: i32, cy: i32, r: i32, c: usize, v: f32) {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dy * dy <= r * r {
                        self.set(cx + dx, cy + dy, c, v);
                    }
                }
            }
        }
        fn seg(&self, cfg: &CensusConfig) -> Vec<Component> {
            segment(&self.data, self.w, self.h, self.ch, cfg)
        }
    }

    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn empty_field_has_no_organisms() {
        let f = Field::new(32, 20, 3);
        assert!(f.seg(&cfg()).is_empty());
        assert!(f.seg(&CensusConfig::default()).is_empty());
        let mut census = Census::new(cfg());
        let frame = census.observe_field(&f.data, f.w, f.h, f.ch, 0);
        assert_eq!(frame.metrics.count, 0);
        assert_eq!(frame.metrics.diversity, 0.0);
        assert_eq!(frame.metrics.most_interesting, None);
    }

    #[test]
    fn single_blob_morphometry() {
        let mut f = Field::new(40, 30, 3);
        f.square(10, 12, 2, 1, 0.8);
        f.square(10, 12, 2, 2, 0.2);
        let comps = f.seg(&cfg());
        assert_eq!(comps.len(), 1);
        let c = &comps[0];
        assert_eq!(c.area, 25);
        assert!(approx(c.mass, 25.0, 1e-4));
        assert!(approx(c.centroid.0, 10.0, 1e-4) && approx(c.centroid.1, 12.0, 1e-4));
        assert_eq!(c.dominant_channel, 1);
        assert!(approx(c.composition[1], 0.8, 1e-5));
        assert!(approx(c.composition[2], 0.2, 1e-5));
        assert!(approx(c.composition.iter().sum::<f32>(), 1.0, 1e-5));
        assert_eq!(c.perimeter, 20);
        assert!(approx(c.compactness, 1.0, 1e-6));
        assert!(c.eccentricity < 1e-3);
        // Rg² of a 5x5 square = 2 * mean(d²) = 2 * 2 = 4.
        assert!(approx(c.radius_of_gyration, 2.0, 1e-4));
        assert!(approx(c.bounding_radius, 8f32.sqrt(), 1e-4));
    }

    #[test]
    fn elongated_blob_is_eccentric() {
        let mut f = Field::new(40, 30, 1);
        for x in 5..25 {
            for y in 10..13 {
                f.set(x, y, 0, 1.0);
            }
        }
        let c = &f.seg(&cfg())[0];
        assert!(c.eccentricity > 0.95, "{}", c.eccentricity);
        assert!(c.orientation.abs() < 1e-3);
        assert!(c.compactness < 0.5);
    }

    #[test]
    fn two_separated_blobs() {
        let mut f = Field::new(40, 30, 2);
        f.square(8, 8, 2, 0, 1.0);
        f.square(28, 20, 3, 1, 1.0);
        let comps = f.seg(&cfg());
        assert_eq!(comps.len(), 2);
        let mut areas: Vec<_> = comps.iter().map(|c| c.area).collect();
        areas.sort();
        assert_eq!(areas, vec![25, 49]);
    }

    #[test]
    fn blob_straddling_both_wrap_edges_is_one_organism() {
        let (w, h) = (40, 30);
        let mut f = Field::new(w, h, 1);
        // Centre exactly on the corner (0,0): cells -3..=3 on both axes.
        f.square(0, 0, 3, 0, 1.0);
        let comps = f.seg(&cfg());
        assert_eq!(comps.len(), 1, "{comps:?}");
        let c = &comps[0];
        assert_eq!(c.area, 49);
        let d = torus_distance(c.centroid, (0.0, 0.0), w, h);
        assert!(d < 1e-3, "centroid {:?}", c.centroid);
        assert!(approx(
            c.radius_of_gyration,
            4f32.sqrt() * 2f32.sqrt(),
            1e-3
        ));

        // Off-corner and asymmetric: exact unwrapped mean.
        let mut g = Field::new(w, h, 1);
        for x in -2..=4 {
            for y in -1..=0 {
                g.set(x, y, 0, 1.0);
            }
        }
        g.set(-2, -2, 0, 1.0);
        let c = &g.seg(&cfg())[0];
        // Unwrapped mean: x = (2*sum(-2..=4) - 2)/15 = (14-2)/15, y = (-7-2)/15.
        let ex = (12.0f32 / 15.0).rem_euclid(w as f32);
        let ey = (-9.0f32 / 15.0).rem_euclid(h as f32);
        assert!(
            torus_distance(c.centroid, (ex, ey), w, h) < 1e-3,
            "{:?}",
            c.centroid
        );
    }

    #[test]
    fn diagonal_cells_are_8_connected() {
        let mut f = Field::new(20, 20, 1);
        for i in 0..6 {
            f.set(3 + i, 3 + i, 0, 1.0);
        }
        // Anti-diagonal across the wrap seam.
        for i in 0..5 {
            f.set(18 + i, 15 - i, 0, 1.0);
        }
        let comps = f.seg(&cfg());
        assert_eq!(comps.len(), 2);
        assert!(comps.iter().any(|c| c.area == 6));
        assert!(comps.iter().any(|c| c.area == 5));
    }

    #[test]
    fn tiny_noise_is_filtered_by_min_cells() {
        let mut f = Field::new(30, 30, 1);
        f.square(15, 15, 2, 0, 1.0);
        f.set(2, 2, 0, 1.0);
        f.set(25, 5, 0, 1.0);
        f.set(26, 5, 0, 1.0);
        let mut c = cfg();
        c.min_cells = 3;
        assert_eq!(f.seg(&c).len(), 1);
        c.min_cells = 1;
        assert_eq!(f.seg(&c).len(), 3);
    }

    #[test]
    fn threshold_rules() {
        // Background at 0.2, blob at 0.9: Otsu must separate them.
        let mut f = Field::new(30, 30, 1);
        for v in f.data.iter_mut() {
            *v = 0.2;
        }
        f.square(10, 10, 3, 0, 0.9);
        let seg = segment_with_labels(&f.data, 30, 30, 1, &CensusConfig::default());
        assert!(
            seg.threshold > 0.2 && seg.threshold < 0.9,
            "{}",
            seg.threshold
        );
        assert_eq!(seg.components.len(), 1);
        assert_eq!(seg.components[0].area, 49);

        let mf = CensusConfig {
            threshold: Threshold::MeanFraction {
                fraction: 1.0,
                floor: 0.05,
            },
            ..CensusConfig::default()
        };
        let seg = segment_with_labels(&f.data, 30, 30, 1, &mf);
        assert_eq!(seg.components.len(), 1);
        assert_eq!(seg.components[0].area, 49);
    }

    #[test]
    fn max_channel_measure() {
        let mut f = Field::new(20, 20, 4);
        // Each channel 0.06: total 0.24 > 0.1, max 0.06 < 0.1.
        for c in 0..4 {
            f.square(10, 10, 2, c, 0.06);
        }
        let mut t = cfg();
        t.measure = DensityMeasure::Total;
        assert_eq!(f.seg(&t).len(), 1);
        let mut m = cfg();
        m.measure = DensityMeasure::MaxChannel;
        assert!(f.seg(&m).is_empty());
    }

    #[test]
    fn shannon_known_values() {
        assert_eq!(shannon_entropy(&[]), 0.0);
        assert_eq!(shannon_entropy(&[0, 0]), 0.0);
        assert_eq!(shannon_entropy(&[7]), 0.0);
        assert!((shannon_entropy(&[1, 1]) - 2f64.ln()).abs() < 1e-12);
        assert!((shannon_entropy(&[3, 3, 3, 3, 0]) - 4f64.ln()).abs() < 1e-12);
        // p = (1/2, 1/4, 1/4): H = 1.5 ln 2.
        assert!((shannon_entropy(&[2, 1, 1]) - 1.5 * 2f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn torus_delta_wraps() {
        assert!(approx(torus_delta(39.0, 1.0, 40.0), 2.0, 1e-6));
        assert!(approx(torus_delta(1.0, 39.0, 40.0), -2.0, 1e-6));
        assert!(approx(torus_delta(5.0, 8.0, 40.0), 3.0, 1e-6));
        assert!(approx(
            torus_distance((0.5, 0.5), (39.5, 29.5), 40, 30),
            2f32.sqrt(),
            1e-5
        ));
    }

    #[test]
    fn tracking_translation_across_wrap_keeps_id_and_velocity() {
        let (w, h) = (40, 30);
        let mut census = Census::new(cfg());
        let mut id = None;
        // Start near the right/top edges so the blob crosses both seams.
        let (mut cx, mut cy) = (30i32, 6i32);
        for step in 0..12u64 {
            let mut f = Field::new(w, h, 2);
            f.disc(cx, cy, 3, 0, 1.0);
            let frame = census.observe_field(&f.data, w, h, 2, step * 2);
            assert_eq!(frame.organisms.len(), 1, "step {step}");
            let o = &frame.organisms[0];
            match id {
                None => id = Some(o.id),
                Some(i) => {
                    assert_eq!(o.id, i, "id changed at step {step}");
                    assert!(approx(o.velocity.0, 1.5, 1e-3), "{:?}", o.velocity);
                    assert!(approx(o.velocity.1, -1.0, 1e-3), "{:?}", o.velocity);
                    assert_eq!(o.age, step * 2);
                    assert!(frame.events.is_empty(), "{:?}", frame.events);
                }
            }
            cx += 3;
            cy -= 2;
        }
        // 11 steps × (3,-2) ⇒ crossed x seam (30+33) and y seam (6-22).
        let o = &census.frame().organisms[0];
        assert!(approx(o.distance_travelled, 11.0 * 13f32.sqrt(), 1e-2));
        assert_eq!(census.frame().metrics.most_interesting, Some(o.id));
        assert_eq!(census.event_log().len(), 1); // the initial birth only
    }

    #[test]
    fn split_triggers_fission() {
        let (w, h) = (48, 30);
        let mut census = Census::new(cfg());
        let mut f = Field::new(w, h, 1);
        for x in 10..30 {
            for y in 10..16 {
                f.set(x, y, 0, 1.0);
            }
        }
        let parent = census.observe_field(&f.data, w, h, 1, 0).organisms[0].id;

        let mut g = Field::new(w, h, 1);
        for y in 10..16 {
            for x in (10..19).chain(21..30) {
                g.set(x, y, 0, 1.0);
            }
        }
        let frame = census.observe_field(&g.data, w, h, 1, 1);
        assert_eq!(frame.organisms.len(), 2);
        let fission = frame
            .events
            .iter()
            .find_map(|e| match e {
                CensusEvent::Fission {
                    parent: p,
                    children,
                    ..
                } => Some((*p, children.clone())),
                _ => None,
            })
            .expect("fission event");
        assert_eq!(fission.0, parent);
        assert_eq!(fission.1.len(), 2);
        assert_eq!(fission.1[0], parent);
        let ids: Vec<u64> = frame.organisms.iter().map(|o| o.id).collect();
        assert!(fission.1.iter().all(|c| ids.contains(c)));
        let child = frame.organism(fission.1[1]).unwrap();
        assert_eq!(child.parent, Some(parent));
        assert!(!frame
            .events
            .iter()
            .any(|e| matches!(e, CensusEvent::Birth { .. } | CensusEvent::Death { .. })));

        // And merging them back is a fusion.
        let frame = census.observe_field(&f.data, w, h, 1, 2);
        assert_eq!(frame.organisms.len(), 1);
        assert!(frame.events.iter().any(|e| matches!(
            e,
            CensusEvent::Fusion { parents, .. } if parents.len() == 2
        )));
    }

    #[test]
    fn births_and_deaths() {
        let (w, h) = (40, 30);
        let mut census = Census::new(cfg());
        let mut a = Field::new(w, h, 1);
        a.square(5, 5, 2, 0, 1.0);
        census.observe_field(&a.data, w, h, 1, 0);
        let mut b = Field::new(w, h, 1);
        b.square(25, 20, 2, 0, 1.0);
        let frame = census.observe_field(&b.data, w, h, 1, 1);
        assert!(frame
            .events
            .iter()
            .any(|e| matches!(e, CensusEvent::Death { id: 1, .. })));
        assert!(frame
            .events
            .iter()
            .any(|e| matches!(e, CensusEvent::Birth { id: 2, .. })));
    }

    #[test]
    fn event_log_is_bounded() {
        let (w, h) = (40, 30);
        let mut census = Census::new(CensusConfig {
            event_log_capacity: 5,
            ..cfg()
        });
        for t in 0..20u64 {
            let mut f = Field::new(w, h, 1);
            if t % 2 == 0 {
                f.square(10, 10, 2, 0, 1.0);
            }
            census.observe_field(&f.data, w, h, 1, t);
        }
        assert_eq!(census.event_log().len(), 5);
    }

    #[test]
    fn diversity_over_species() {
        let (w, h) = (60, 30);
        let mut f = Field::new(w, h, 3);
        f.square(5, 5, 2, 0, 1.0);
        f.square(20, 5, 2, 1, 1.0);
        f.square(35, 5, 2, 2, 1.0);
        f.square(50, 5, 2, 2, 1.0);
        let mut census = Census::new(cfg());
        let m = &census.observe_field(&f.data, w, h, 3, 0).metrics;
        assert_eq!(m.count, 4);
        assert_eq!(m.species_counts, vec![1, 1, 2]);
        assert_eq!(m.richness, 3);
        assert!((m.diversity - 1.5 * 2f64.ln()).abs() < 1e-9);
        assert_eq!(m.max_area, 25);
        assert!(approx(m.mean_area, 25.0, 1e-6));
    }
}
