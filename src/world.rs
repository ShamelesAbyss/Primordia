//! The Primordia world: a randomized multi-channel Lenia field.

use crate::chronicle::{unix_now, ChronicleBias, RunRecord};
use crate::genome::{GenomeSnapshot, KernelTapGenome, RuleGenome};
use rand::{rngs::StdRng, Rng, SeedableRng};
use ratatui::style::Color;
use rayon::prelude::*;
use std::time::{SystemTime, UNIX_EPOCH};

pub const MIN_CHANNELS: usize = 13;
pub const MAX_CHANNELS: usize = 13;
pub const MIN_RULES: usize = 4;
pub const MAX_RULES: usize = 24;
pub const MIN_RADIUS: i32 = 4;
pub const MAX_RADIUS: i32 = 8;
pub const DT: f32 = 0.048;

#[derive(Clone)]
pub struct KernelTap {
    pub dx: i32,
    pub dy: i32,
    pub weight: f32,
}

#[derive(Clone)]
pub struct Rule {
    pub from: usize,
    pub to: usize,
    pub mu: f32,
    pub sigma: f32,
    pub weight: f32,
    pub taps: Vec<KernelTap>,
}

pub struct World {
    pub seed: u64,
    pub tick: u64,
    pub w: usize,
    pub h: usize,
    pub channels: usize,
    pub base_rules: usize,
    pub radius: i32,
    pub cells: Vec<f32>,
    pub next: Vec<f32>,
    pub rules: Vec<Rule>,
    pub rng: StdRng,
    pub last_center_x: f32,
    pub last_center_y: f32,
    pub motion_score: f32,
    pub entropy_score: f32,
}

#[derive(Clone, Copy)]
pub enum KernelArchetype {
    Orbium,
    Manta,
    Medusa,
    Reef,
    Spiral,
    Predator,
}

impl KernelArchetype {
    pub fn random(rng: &mut StdRng) -> Self {
        match rng.gen_range(0..6) {
            0 => Self::Orbium,
            1 => Self::Manta,
            2 => Self::Medusa,
            3 => Self::Reef,
            4 => Self::Spiral,
            _ => Self::Predator,
        }
    }

    pub fn shape(&self, rng: &mut StdRng) -> (usize, f32, f32, f32, f32, f32) {
        match self {
            Self::Orbium => (
                rng.gen_range(2..5),
                rng.gen_range(0.02..0.12),
                rng.gen_range(0.03..0.08),
                rng.gen_range(0.00..0.16),
                rng.gen_range(0.00..0.08),
                1.0,
            ),
            Self::Manta => (
                rng.gen_range(3..6),
                rng.gen_range(0.08..0.28),
                rng.gen_range(0.035..0.095),
                rng.gen_range(0.18..0.46),
                rng.gen_range(0.00..0.12),
                2.0,
            ),
            Self::Medusa => (
                rng.gen_range(2..5),
                rng.gen_range(0.00..0.18),
                rng.gen_range(0.065..0.140),
                rng.gen_range(0.04..0.24),
                rng.gen_range(0.00..0.10),
                1.0,
            ),
            Self::Reef => (
                rng.gen_range(3..6),
                rng.gen_range(0.00..0.10),
                rng.gen_range(0.030..0.075),
                rng.gen_range(0.00..0.12),
                rng.gen_range(0.02..0.18),
                3.0,
            ),
            Self::Spiral => (
                rng.gen_range(3..6),
                rng.gen_range(0.06..0.24),
                rng.gen_range(0.035..0.090),
                rng.gen_range(0.22..0.55),
                rng.gen_range(0.02..0.16),
                rng.gen_range(3.0..6.0),
            ),
            Self::Predator => (
                rng.gen_range(2..5),
                rng.gen_range(0.10..0.34),
                rng.gen_range(0.022..0.060),
                rng.gen_range(0.16..0.42),
                rng.gen_range(0.04..0.22),
                rng.gen_range(2.0..5.0),
            ),
        }
    }

    pub fn ring_weight(&self, ring: usize, rng: &mut StdRng) -> f32 {
        match self {
            Self::Orbium => rng.gen_range(0.18..1.00),
            Self::Manta => {
                let sign = if ring % 3 == 1 { -1.0 } else { 1.0 };
                sign * rng.gen_range(0.20..1.10)
            }
            Self::Medusa => {
                let falloff = 1.0 / (ring as f32 + 1.0).sqrt();
                rng.gen_range(0.25..1.15) * falloff
            }
            Self::Reef => {
                let sign = if ring % 2 == 0 { 1.0 } else { -0.45 };
                sign * rng.gen_range(0.25..0.95)
            }
            Self::Spiral => {
                let sign = if ring % 2 == 0 { 1.0 } else { -1.0 };
                sign * rng.gen_range(0.25..1.20)
            }
            Self::Predator => {
                let sign = if ring == 0 { -1.0 } else { 1.0 };
                sign * rng.gen_range(0.35..1.35)
            }
        }
    }
}

impl Rule {
    pub fn random(
        rng: &mut StdRng,
        channels: usize,
        radius: i32,
        bias: Option<&ChronicleBias>,
    ) -> Self {
        let from = rng.gen_range(0..channels);
        let to = rng.gen_range(0..channels);
        let archetype = KernelArchetype::random(rng);
        let (ring_count, center_jitter, base_width, asymmetry, noise_mix, angular_lobes) =
            archetype.shape(rng);

        let phase = rng.gen_range(0.0..std::f32::consts::TAU);
        let swirl = rng.gen_range(-1.0..1.0);

        let mut ring_weights = Vec::with_capacity(ring_count);
        for ring in 0..ring_count {
            ring_weights.push(archetype.ring_weight(ring, rng));
        }

        let mut taps = Vec::new();
        let mut total_abs = 0.0;

        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx == 0 && dy == 0 {
                    continue;
                }

                let dist_cells = ((dx * dx + dy * dy) as f32).sqrt();
                let dist = dist_cells / radius as f32;

                if dist > 1.0 {
                    continue;
                }

                let angle = (dy as f32).atan2(dx as f32);
                let mut weight = 0.0;

                for ring in 0..ring_count {
                    let center = ((ring as f32 + 0.55) / ring_count as f32)
                        + rng.gen_range(-center_jitter..center_jitter);
                    let width = (base_width * rng.gen_range(0.72..1.34)).max(0.012);
                    let shell = (-((dist - center).powi(2)) / (2.0 * width * width)).exp();

                    let angular_wave = 1.0
                        + asymmetry * ((angle * angular_lobes + phase + ring as f32 * swirl).cos());

                    let directional_bias = match archetype {
                        KernelArchetype::Manta => 1.0 + asymmetry * 0.65 * angle.cos(),
                        KernelArchetype::Spiral => {
                            1.0 + asymmetry * 0.45 * (angle + dist * 6.0).sin()
                        }
                        KernelArchetype::Predator => 1.0 + asymmetry * 0.55 * (angle * 2.0).cos(),
                        _ => 1.0,
                    };

                    weight += shell * ring_weights[ring] * angular_wave * directional_bias;
                }

                if rng.gen_bool(noise_mix as f64) {
                    weight += rng.gen_range(-0.20..0.20);
                }

                if weight.abs() > 0.0001 {
                    taps.push(KernelTap { dx, dy, weight });
                    total_abs += weight.abs();
                }
            }
        }

        for tap in taps.iter_mut() {
            tap.weight /= total_abs.max(0.0001);
        }

        let mut mu = rng.gen_range(0.12..0.46);
        let mut sigma = rng.gen_range(0.022..0.095);
        let mut weight = rng.gen_range(-0.46..0.60);

        match archetype {
            KernelArchetype::Orbium => {
                sigma *= rng.gen_range(0.85..1.10);
            }
            KernelArchetype::Manta => {
                mu *= rng.gen_range(0.82..1.05);
                weight += rng.gen_range(0.02..0.12);
            }
            KernelArchetype::Medusa => {
                sigma *= rng.gen_range(1.05..1.35);
                weight *= rng.gen_range(0.78..1.05);
            }
            KernelArchetype::Reef => {
                weight *= rng.gen_range(0.65..0.95);
            }
            KernelArchetype::Spiral => {
                mu *= rng.gen_range(0.90..1.18);
                sigma *= rng.gen_range(0.85..1.18);
            }
            KernelArchetype::Predator => {
                weight += rng.gen_range(-0.16..0.08);
                sigma *= rng.gen_range(0.70..0.98);
            }
        }

        if let Some(memory) = bias {
            if rng.gen_bool(memory.strength as f64) {
                mu = blend(mu, memory.target_mu, memory.strength).clamp(0.12, 0.46);
                sigma = blend(sigma, memory.target_sigma, memory.strength).clamp(0.022, 0.095);
                weight = blend(weight, memory.target_weight, memory.strength).clamp(-0.46, 0.60);
            }
        }

        Self {
            from,
            to,
            mu: mu.clamp(0.08, 0.55),
            sigma: sigma.clamp(0.012, 0.140),
            weight: weight.clamp(-0.85, 0.85),
            taps,
        }
    }
}
impl World {
    pub fn new(w: usize, h: usize, bias: Option<ChronicleBias>) -> Self {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;

        Self::from_seed(seed, w, h, bias)
    }

    pub fn from_seed(seed: u64, w: usize, h: usize, bias: Option<ChronicleBias>) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);

        let mut channels = rng.gen_range(MIN_CHANNELS..=MAX_CHANNELS);
        let mut base_rules = rng.gen_range(MIN_RULES..=MAX_RULES);
        let mut radius = rng.gen_range(MIN_RADIUS..=MAX_RADIUS);

        if let Some(memory) = &bias {
            if rng.gen_bool(memory.strength as f64) {
                channels = memory.target_channels.clamp(MIN_CHANNELS, MAX_CHANNELS);
            }
            if rng.gen_bool(memory.strength as f64) {
                base_rules = memory.target_base_rules.clamp(MIN_RULES, MAX_RULES);
            }
            if rng.gen_bool(memory.strength as f64) {
                radius = memory.target_radius.clamp(MIN_RADIUS, MAX_RADIUS);
            }
        }

        let w = w.max(24);
        let h = h.max(12);

        let mut rules = Vec::new();

        for _ in 0..base_rules {
            rules.push(Rule::random(&mut rng, channels, radius, bias.as_ref()));
        }

        for c in 0..channels {
            let mut self_rule = Rule::random(&mut rng, channels, radius, bias.as_ref());
            self_rule.from = c;
            self_rule.to = c;
            rules.push(self_rule);
        }

        let mut world = Self {
            seed,
            tick: 0,
            w,
            h,
            channels,
            base_rules,
            radius,
            cells: vec![0.0; w * h * channels],
            next: vec![0.0; w * h * channels],
            rules,
            rng,
            last_center_x: 0.0,
            last_center_y: 0.0,
            motion_score: 0.0,
            entropy_score: 0.0,
        };

        world.seed_life();
        world.refresh_motion_baseline();
        world
    }

    pub fn from_genome_snapshot(snapshot: GenomeSnapshot, w: usize, h: usize) -> Self {
        let channels = snapshot.channels.clamp(MIN_CHANNELS, MAX_CHANNELS);

        let saved_w = snapshot.field_w.max(24);
        let saved_h = snapshot.field_h.max(12);
        let w = if snapshot.cells.is_empty() {
            w.max(24)
        } else {
            saved_w
        };
        let h = if snapshot.cells.is_empty() {
            h.max(12)
        } else {
            saved_h
        };

        let rng = StdRng::seed_from_u64(snapshot.seed ^ 0x6D65_6D6F_7279);

        let rules = snapshot
            .rules
            .into_iter()
            .map(|rule| Rule {
                from: rule.from.min(channels - 1),
                to: rule.to.min(channels - 1),
                mu: rule.mu,
                sigma: rule.sigma,
                weight: rule.weight,
                taps: rule
                    .taps
                    .into_iter()
                    .map(|tap| KernelTap {
                        dx: tap.dx,
                        dy: tap.dy,
                        weight: tap.weight,
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();

        let expected_len = w * h * channels;
        let mut world = Self {
            seed: snapshot.seed,
            tick: snapshot.tick,
            w,
            h,
            channels,
            base_rules: snapshot.base_rules,
            radius: snapshot.kernel_radius,
            cells: if snapshot.cells.len() == expected_len {
                snapshot.cells
            } else {
                vec![0.0; expected_len]
            },
            next: vec![0.0; expected_len],
            rules,
            rng,
            last_center_x: 0.0,
            last_center_y: 0.0,
            motion_score: snapshot.motion_score,
            entropy_score: snapshot.entropy_score,
        };

        if world.cells.iter().all(|v| *v <= 0.0) {
            world.seed_life();
        }

        world.refresh_motion_baseline();
        world
    }

    pub fn resize(&mut self, new_w: usize, new_h: usize) {
        let new_w = new_w.max(24).max(self.w);
        let new_h = new_h.max(12).max(self.h);

        if new_w == self.w && new_h == self.h {
            return;
        }

        let mut new_cells = vec![0.0; new_w * new_h * self.channels];
        let copy_w = self.w.min(new_w);
        let copy_h = self.h.min(new_h);

        for y in 0..copy_h {
            for x in 0..copy_w {
                for c in 0..self.channels {
                    let old_idx = self.idx(x, y, c);
                    let new_idx = (y * new_w + x) * self.channels + c;
                    new_cells[new_idx] = self.cells[old_idx];
                }
            }
        }

        self.w = new_w;
        self.h = new_h;
        self.cells = new_cells;
        self.next = vec![0.0; self.w * self.h * self.channels];
        self.seed_life();
        self.refresh_motion_baseline();
    }

    pub fn idx(&self, x: usize, y: usize, c: usize) -> usize {
        (y * self.w + x) * self.channels + c
    }

    pub fn wrap_x(&self, x: i32) -> usize {
        x.rem_euclid(self.w as i32) as usize
    }

    pub fn wrap_y(&self, y: i32) -> usize {
        y.rem_euclid(self.h as i32) as usize
    }

    pub fn step(&mut self) {
        let w = self.w;
        let h = self.h;
        let channels = self.channels;
        let tick = self.tick;
        let seed = self.seed;
        let rules = &self.rules;
        let cells = &self.cells;

        self.next
            .par_chunks_mut(channels)
            .enumerate()
            .for_each(|(cell_i, out)| {
                let x = cell_i % w;
                let y = cell_i / w;
                let mut delta = vec![0.0_f32; channels];

                for rule in rules {
                    let mut conv = 0.0;

                    for tap in &rule.taps {
                        let nx = wrap_dim(x as i32 + tap.dx, w);
                        let ny = wrap_dim(y as i32 + tap.dy, h);
                        let idx = (ny * w + nx) * channels + rule.from;
                        conv += cells[idx] * tap.weight;
                    }

                    let growth = bell(conv, rule.mu, rule.sigma) * 2.0 - 1.0;
                    delta[rule.to] += growth * rule.weight;
                }

                for c in 0..channels {
                    let idx = (y * w + x) * channels + c;
                    let old = cells[idx];

                    let up = wrap_dim(y as i32 - 1, h);
                    let down = wrap_dim(y as i32 + 1, h);
                    let left = wrap_dim(x as i32 - 1, w);
                    let right = wrap_dim(x as i32 + 1, w);

                    let mut lap = 0.0;
                    lap += cells[(up * w + x) * channels + c];
                    lap += cells[(down * w + x) * channels + c];
                    lap += cells[(y * w + left) * channels + c];
                    lap += cells[(y * w + right) * channels + c];
                    lap -= old * 4.0;

                    let pressure = old * old * 0.060;
                    let noise = deterministic_noise(seed, tick, x, y, c) * 0.0007;

                    out[c] = (old + DT * delta[c] + lap * 0.007 + noise - pressure).clamp(0.0, 1.0);
                }
            });

        std::mem::swap(&mut self.cells, &mut self.next);
        self.update_motion_memory();
        self.tick += 1;

        if self.tick % 2400 == 0 && !self.field_is_zero() {
            self.seed_life();
        }
    }

    pub fn seed_life(&mut self) {
        let clusters = self.rng.gen_range(4..10);

        for _ in 0..clusters {
            let cx = self.rng.gen_range(4..self.w - 4) as i32;
            let cy = self.rng.gen_range(3..self.h - 3) as i32;
            let radius = self.rng.gen_range(3..9) as i32;

            for y in -radius..=radius {
                for x in -radius..=radius {
                    let d = ((x * x + y * y) as f32).sqrt();
                    if d <= radius as f32 {
                        let softness = 1.0 - d / radius as f32;
                        let px = self.wrap_x(cx + x);
                        let py = self.wrap_y(cy + y);

                        for c in 0..self.channels {
                            if self.rng.gen_bool(0.72) {
                                let idx = self.idx(px, py, c);
                                let v = self.rng.gen_range(0.06..0.85) * softness;
                                self.cells[idx] = (self.cells[idx] + v).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn mass(&self) -> f32 {
        self.cells.iter().sum::<f32>() / self.cells.len() as f32
    }

    pub fn channel_mass(&self, c: usize) -> f32 {
        let mut total = 0.0;
        for y in 0..self.h {
            for x in 0..self.w {
                total += self.cells[self.idx(x, y, c)];
            }
        }
        total / (self.w * self.h) as f32
    }

    pub fn visible_cells(&self) -> usize {
        let mut visible = 0usize;

        for y in 0..self.h {
            for x in 0..self.w {
                let mut strongest = 0.0f32;

                for c in 0..self.channels {
                    strongest = strongest.max(self.cells[self.idx(x, y, c)]);
                }

                if strongest >= 0.008 {
                    visible += 1;
                }
            }
        }

        visible
    }

    pub fn center_of_mass(&self) -> (f32, f32, f32) {
        let mut total = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;

        for y in 0..self.h {
            for x in 0..self.w {
                let mut cell_mass = 0.0;
                for c in 0..self.channels {
                    cell_mass += self.cells[self.idx(x, y, c)];
                }

                total += cell_mass;
                sx += x as f32 * cell_mass;
                sy += y as f32 * cell_mass;
            }
        }

        if total <= 0.0001 {
            (self.w as f32 * 0.5, self.h as f32 * 0.5, 0.0)
        } else {
            (
                sx / total,
                sy / total,
                total / (self.w * self.h * self.channels) as f32,
            )
        }
    }

    pub fn refresh_motion_baseline(&mut self) {
        let (cx, cy, _) = self.center_of_mass();
        self.last_center_x = cx;
        self.last_center_y = cy;
        self.motion_score = 0.0;
        self.entropy_score = 0.0;
    }

    pub fn field_is_zero(&self) -> bool {
        self.cells.iter().all(|v| *v == 0.0)
    }

    pub fn update_motion_memory(&mut self) {
        if self.field_is_zero() {
            self.motion_score = 0.0;
            self.entropy_score = 0.0;
            let (cx, cy, _) = self.center_of_mass();
            self.last_center_x = cx;
            self.last_center_y = cy;
            return;
        }

        let (cx, cy, _) = self.center_of_mass();

        let dx = (cx - self.last_center_x).abs();
        let dy = (cy - self.last_center_y).abs();
        let raw_motion = ((dx * dx + dy * dy).sqrt() / self.w.max(self.h) as f32) * 20.0;

        self.motion_score = self.motion_score * 0.985 + raw_motion.clamp(0.0, 1.0) * 0.015;
        self.last_center_x = cx;
        self.last_center_y = cy;

        let mut active = 0usize;
        let mut saturated = 0usize;
        let mut dead = 0usize;

        for v in &self.cells {
            if *v > 0.03 {
                active += 1;
            }
            if *v > 0.82 {
                saturated += 1;
            }
            if *v < 0.01 {
                dead += 1;
            }
        }

        let len = self.cells.len().max(1) as f32;
        let active_ratio = active as f32 / len;
        let saturated_ratio = saturated as f32 / len;
        let dead_ratio = dead as f32 / len;

        let lively = (active_ratio * 2.2).clamp(0.0, 1.0);
        let not_saturated = (1.0 - saturated_ratio * 4.0).clamp(0.0, 1.0);
        let not_dead = (1.0 - dead_ratio * 0.85).clamp(0.0, 1.0);

        let raw_entropy = (lively * 0.45 + not_saturated * 0.35 + not_dead * 0.20).clamp(0.0, 1.0);
        self.entropy_score = self.entropy_score * 0.985 + raw_entropy * 0.015;
    }

    pub fn is_extinct(&self) -> bool {
        if !self.field_is_zero() {
            return false;
        }

        if self.mass() != 0.0 {
            return false;
        }

        if self.motion_score != 0.0 {
            return false;
        }

        for c in 0..self.channels {
            if self.channel_mass(c) != 0.0 {
                return false;
            }
        }

        true
    }

    pub fn channel_display_name(&self, c: usize) -> &'static str {
        Self::channel_name(c)
    }

    pub fn channel_display_color(&self, c: usize) -> Color {
        Self::channel_color(c)
    }

    pub fn channel_name(c: usize) -> &'static str {
        match c % 13 {
            0 => "cyan",
            1 => "green",
            2 => "magenta",
            3 => "red",
            4 => "blue",
            5 => "gold",
            6 => "violet",
            7 => "orange",
            8 => "teal",
            9 => "lime",
            10 => "pink",
            11 => "black",
            _ => "white",
        }
    }

    pub fn channel_color(c: usize) -> Color {
        match c % 13 {
            0 => Color::Cyan,
            1 => Color::Green,
            2 => Color::Magenta,
            3 => Color::Red,
            4 => Color::Blue,
            5 => Color::Yellow,
            6 => Color::Rgb(170, 90, 255),
            7 => Color::Rgb(255, 140, 40),
            8 => Color::Rgb(0, 220, 180),
            9 => Color::LightGreen,
            10 => Color::LightMagenta,
            11 => Color::Black,
            _ => Color::White,
        }
    }

    pub fn cell_visual(&self, x: usize, y: usize) -> (&'static str, Color) {
        let mut dominant = 0usize;
        let mut strongest = 0.0f32;
        let mut total = 0.0f32;
        let mut second = 0.0f32;

        for c in 0..self.channels {
            let v = self.cells[self.idx(x, y, c)];
            total += v;

            if v > strongest {
                second = strongest;
                strongest = v;
                dominant = c;
            } else if v > second {
                second = v;
            }
        }

        let glyph = match strongest {
            v if v < 0.008 => " ",
            v if v < 0.020 => "·",
            v if v < 0.035 => "•",
            v if v < 0.050 => "◦",
            v if v < 0.070 => "○",
            v if v < 0.095 => "◌",
            v if v < 0.120 => "◍",
            v if v < 0.150 => "◎",
            v if v < 0.180 => "●",
            v if v < 0.210 => "◇",
            v if v < 0.240 => "◈",
            v if v < 0.275 => "◆",
            v if v < 0.310 => "△",
            v if v < 0.345 => "▲",
            v if v < 0.380 => "□",
            v if v < 0.420 => "▣",
            v if v < 0.460 => "■",
            v if v < 0.500 => "✦",
            v if v < 0.540 => "✧",
            v if v < 0.580 => "✶",
            v if v < 0.620 => "✸",
            v if v < 0.660 => "✹",
            v if v < 0.700 => "❀",
            v if v < 0.740 => "✿",
            v if v < 0.780 => "❂",
            v if v < 0.820 => "⬡",
            v if v < 0.860 => "⬢",
            v if v < 0.900 => "◐",
            v if v < 0.935 => "◑",
            v if v < 0.970 => "◒",
            _ => "◓",
        };

        let blend = second > strongest * 0.72 && total > 0.25;
        let color = if total > self.channels as f32 * 0.70 {
            Color::White
        } else if blend && dominant == 0 {
            Color::LightCyan
        } else if blend && dominant == 1 {
            Color::LightGreen
        } else if blend && dominant == 2 {
            Color::LightMagenta
        } else if blend && dominant == 3 {
            Color::LightRed
        } else if blend && dominant == 4 {
            Color::LightBlue
        } else {
            Self::channel_color(dominant)
        };

        (glyph, color)
    }

    #[allow(dead_code)]
    pub fn inject_genome_snapshot(&mut self, snapshot: GenomeSnapshot) {
        let target_channels = self
            .channels
            .max(snapshot.channels)
            .clamp(MIN_CHANNELS, MAX_CHANNELS);

        if target_channels != self.channels {
            let mut new_cells = vec![0.0; self.w * self.h * target_channels];

            for y in 0..self.h {
                for x in 0..self.w {
                    for c in 0..self.channels {
                        let old_idx = self.idx(x, y, c);
                        let new_idx = (y * self.w + x) * target_channels + c;
                        new_cells[new_idx] = self.cells[old_idx];
                    }
                }
            }

            self.channels = target_channels;
            self.cells = new_cells;
            self.next = vec![0.0; self.w * self.h * self.channels];
        }

        let available_slots = 72usize.saturating_sub(self.rules.len());
        let take_rules = available_slots.min(snapshot.rules.len()).min(18);

        for rule in snapshot.rules.into_iter().take(take_rules) {
            self.rules.push(Rule {
                from: rule.from.min(self.channels - 1),
                to: rule.to.min(self.channels - 1),
                mu: rule.mu,
                sigma: rule.sigma,
                weight: rule.weight,
                taps: rule
                    .taps
                    .into_iter()
                    .map(|tap| KernelTap {
                        dx: tap.dx,
                        dy: tap.dy,
                        weight: tap.weight,
                    })
                    .collect(),
            });
        }

        self.base_rules = self
            .base_rules
            .max(self.rules.len().saturating_sub(self.channels));
        self.radius = self
            .radius
            .max(snapshot.kernel_radius)
            .clamp(MIN_RADIUS, MAX_RADIUS);

        for _ in 0..8 {
            self.seed_life();
        }

        self.refresh_motion_baseline();
    }

    pub fn genome_snapshot(&self, reason: &str) -> GenomeSnapshot {
        let mut rules = Vec::with_capacity(self.rules.len());

        for rule in &self.rules {
            let taps = rule
                .taps
                .iter()
                .map(|tap| KernelTapGenome {
                    dx: tap.dx,
                    dy: tap.dy,
                    weight: tap.weight,
                })
                .collect();

            rules.push(RuleGenome {
                from: rule.from,
                to: rule.to,
                mu: rule.mu,
                sigma: rule.sigma,
                weight: rule.weight,
                taps,
            });
        }

        GenomeSnapshot {
            version: 4,
            genome_id: String::new(),
            parent_id: None,
            co_parent_id: None,
            generation: 0,
            branch_label: String::new(),
            mutation_strength: 0.0,
            seed: self.seed,
            saved_at_unix: unix_now(),
            reason: reason.to_string(),
            tick: self.tick,
            field_w: self.w,
            field_h: self.h,
            channels: self.channels,
            base_rules: self.base_rules,
            kernel_radius: self.radius,
            motion_score: self.motion_score,
            entropy_score: self.entropy_score,
            mass: self.mass(),
            rules,
            cells: self.cells.clone(),
        }
    }

    pub fn chronicle_record(&self, reason: &str) -> RunRecord {
        let mut channel_masses = Vec::with_capacity(self.channels);
        for c in 0..self.channels {
            channel_masses.push(self.channel_mass(c));
        }

        let mut mu_total = 0.0;
        let mut sigma_total = 0.0;
        let mut weight_total = 0.0;
        let mut positive_rules = 0;
        let mut negative_rules = 0;
        let mut tap_total = 0usize;

        for rule in &self.rules {
            mu_total += rule.mu;
            sigma_total += rule.sigma;
            weight_total += rule.weight;
            tap_total += rule.taps.len();

            if rule.weight >= 0.0 {
                positive_rules += 1;
            } else {
                negative_rules += 1;
            }
        }

        let rule_count = self.rules.len().max(1) as f32;
        let mass = self.mass();
        let ideal_mass = 0.18;
        let mass_health = (1.0 - (mass - ideal_mass).abs() * 4.0).clamp(0.0, 1.0);
        let channel_balance = if channel_masses.is_empty() {
            0.0
        } else {
            let avg = channel_masses.iter().sum::<f32>() / channel_masses.len() as f32;
            let variance = channel_masses
                .iter()
                .map(|v| (v - avg).powi(2))
                .sum::<f32>()
                / channel_masses.len() as f32;
            (1.0 - variance * 30.0).clamp(0.0, 1.0)
        };

        let activity = if self.tick > 300 {
            1.0
        } else {
            self.tick as f32 / 300.0
        };

        let score = (mass_health * 0.28
            + channel_balance * 0.22
            + activity * 0.14
            + self.motion_score * 0.20
            + self.entropy_score * 0.16)
            .clamp(0.0, 1.0);

        RunRecord {
            seed: self.seed,
            saved_at_unix: unix_now(),
            reason: reason.to_string(),
            tick: self.tick,
            field_w: self.w,
            field_h: self.h,
            channels: self.channels,
            rules: self.rules.len(),
            base_rules: self.base_rules,
            kernel_radius: self.radius,
            mass,
            mass_variance_hint: 1.0 - channel_balance,
            channel_masses,
            avg_rule_mu: mu_total / rule_count,
            avg_rule_sigma: sigma_total / rule_count,
            avg_rule_weight: weight_total / rule_count,
            positive_rules,
            negative_rules,
            avg_kernel_taps: tap_total as f32 / rule_count,
            center_x: self.last_center_x,
            center_y: self.last_center_y,
            motion_score: self.motion_score,
            entropy_score: self.entropy_score,
            score,
        }
    }
}

pub fn wrap_dim(v: i32, max: usize) -> usize {
    v.rem_euclid(max as i32) as usize
}

pub fn deterministic_noise(seed: u64, tick: u64, x: usize, y: usize, c: usize) -> f32 {
    let mut n = seed
        ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (y as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ (c as u64).wrapping_mul(0xD6E8_FD9D_AA35_558D);

    n ^= n >> 30;
    n = n.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    n ^= n >> 27;
    n = n.wrapping_mul(0x94D0_49BB_1331_11EB);
    n ^= n >> 31;

    let unit = (n as f32 / u64::MAX as f32).clamp(0.0, 1.0);
    unit * 2.0 - 1.0
}

pub fn blend(a: f32, b: f32, amount: f32) -> f32 {
    a * (1.0 - amount) + b * amount
}

pub fn bell(x: f32, mu: f32, sigma: f32) -> f32 {
    (-((x - mu).powi(2)) / (2.0 * sigma * sigma)).exp()
}
