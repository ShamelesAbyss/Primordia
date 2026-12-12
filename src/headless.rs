//! Headless simulation runner: reproducible, scriptable, CI-friendly.

use crate::census::{Census, CensusConfig, CensusEvent, CensusFrame, Organism, MAX_CENSUS_CELLS};
use crate::cli::Options;
use crate::World;
use serde::Serialize;
use std::fmt::Write;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub seed: u64,
    pub tick: u64,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub rules: usize,
    pub kernel_radius: i32,
    pub mass: f32,
    pub visible_cells: usize,
    pub motion: f32,
    pub entropy: f32,
    pub score: f32,
    pub channel_masses: Vec<f32>,
    pub ticks_per_second: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub census: Option<CensusStudy>,
}

pub fn report(world: &World, tps: f64) -> Report {
    let record = world.chronicle_record("headless");
    Report {
        seed: world.seed,
        tick: world.tick,
        width: world.w,
        height: world.h,
        channels: world.channels,
        rules: world.rules.len(),
        kernel_radius: world.radius,
        mass: record.mass,
        visible_cells: world.visible_cells(),
        motion: world.motion_score,
        entropy: world.entropy_score,
        score: record.score,
        channel_masses: record.channel_masses,
        ticks_per_second: tps,
        census: None,
    }
}

impl Report {
    pub fn human(&self) -> String {
        let mut line = format!(
            "seed={:#x} tick={} field={}x{} channels={} rules={} radius={} mass={:.4} visible={} motion={:.3} entropy={:.3} score={:.3} tps={:.1}",
            self.seed,
            self.tick,
            self.width,
            self.height,
            self.channels,
            self.rules,
            self.kernel_radius,
            self.mass,
            self.visible_cells,
            self.motion,
            self.entropy,
            self.score,
            self.ticks_per_second
        );
        match &self.census {
            Some(CensusStudy::Observed { observation, .. }) => {
                let _ = write!(
                    line,
                    " candidates={} diversity={:.3} threshold={:.3}",
                    observation.candidates,
                    observation.channel_diversity_nats,
                    observation.threshold
                );
            }
            Some(CensusStudy::FieldTooLarge { max_cells }) => {
                let _ = write!(line, " census=skipped(limit={max_cells})");
            }
            None => {}
        }
        line
    }
}

/// Serializable observation, not a claim that a component is a biological organism.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CensusStudy {
    Observed { observation: PopulationObservation },
    FieldTooLarge { max_cells: usize },
}

#[derive(Debug, Clone, Serialize)]
pub struct PopulationObservation {
    /// No previous frame means the initial detections are not counted as births.
    pub previous_tick: Option<u64>,
    pub threshold: f32,
    pub candidates: usize,
    pub covered_cells: usize,
    pub channel_richness: usize,
    pub channel_diversity_nats: f64,
    pub dominant_channel_counts: Vec<usize>,
    pub births: usize,
    pub deaths: usize,
    pub fissions: usize,
    pub fusions: usize,
    pub specimen: Option<SpecimenObservation>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SpecimenObservation {
    /// Run-local tracking identifier.
    pub id: u64,
    pub parent: Option<u64>,
    pub age_ticks: u64,
    pub area_cells: usize,
    pub centroid: (f32, f32),
    pub speed_cells_per_tick: f32,
    pub dominant_channel: usize,
    pub compactness: f32,
    pub eccentricity: f32,
}

impl From<&Organism> for SpecimenObservation {
    fn from(candidate: &Organism) -> Self {
        Self {
            id: candidate.id,
            parent: candidate.parent,
            age_ticks: candidate.age,
            area_cells: candidate.body.area,
            centroid: candidate.body.centroid,
            speed_cells_per_tick: candidate.speed,
            dominant_channel: candidate.body.dominant_channel,
            compactness: candidate.body.compactness,
            eccentricity: candidate.body.eccentricity,
        }
    }
}

fn summarize(frame: &CensusFrame, previous_tick: Option<u64>) -> CensusStudy {
    let mut observation = PopulationObservation {
        previous_tick,
        threshold: frame.threshold,
        candidates: frame.metrics.count,
        covered_cells: frame.metrics.total_area,
        channel_richness: frame.metrics.richness,
        channel_diversity_nats: frame.metrics.diversity,
        dominant_channel_counts: frame.metrics.species_counts.clone(),
        births: 0,
        deaths: 0,
        fissions: 0,
        fusions: 0,
        specimen: frame
            .metrics
            .most_interesting
            .and_then(|id| frame.organism(id))
            .map(Into::into),
    };
    if previous_tick.is_some() {
        for event in &frame.events {
            match event {
                CensusEvent::Birth { .. } => observation.births += 1,
                CensusEvent::Death { .. } => observation.deaths += 1,
                CensusEvent::Fission { .. } => observation.fissions += 1,
                CensusEvent::Fusion { .. } => observation.fusions += 1,
            }
        }
    }
    CensusStudy::Observed { observation }
}

/// Run a headless simulation, calling `emit` for every report produced.
pub fn run(opts: &Options, emit: impl FnMut(&Report)) -> World {
    let world = match opts.seed {
        Some(seed) => World::from_seed(seed, opts.width, opts.height, None),
        None => World::new(opts.width, opts.height, None),
    };
    run_until(world, opts.ticks, opts, emit)
}

/// Advance a loaded CPU world by `opts.ticks` additional ticks.
pub fn resume(world: World, opts: &Options, emit: impl FnMut(&Report)) -> anyhow::Result<World> {
    use anyhow::Context;
    anyhow::ensure!(
        !opts.gpu && opts.detail == 1,
        "CPU checkpoints require CPU continuation"
    );
    let target = world
        .tick
        .checked_add(opts.ticks)
        .context("requested final tick overflows u64")?;
    Ok(run_until(world, target, opts, emit))
}

fn run_until(
    mut world: World,
    target: u64,
    opts: &Options,
    mut emit: impl FnMut(&Report),
) -> World {
    let mut stepper = Stepper::new(opts.gpu);
    stepper.set_detail(opts.detail);
    let mut observer = opts.census.then(|| Census::new(CensusConfig::default()));
    let mut previous_tick = None;
    let start = Instant::now();
    let start_tick = world.tick;
    let mut emit_report = |world: &World| {
        let mut observation = report(world, tps(world.tick - start_tick, start));
        if let Some(observer) = &mut observer {
            observation.census = Some(if world.w.saturating_mul(world.h) <= MAX_CENSUS_CELLS {
                let measurement = summarize(observer.observe(world), previous_tick);
                previous_tick = Some(world.tick);
                measurement
            } else {
                CensusStudy::FieldTooLarge {
                    max_cells: MAX_CENSUS_CELLS,
                }
            });
        }
        emit(&observation);
    };
    while world.tick < target {
        let mut n = target - world.tick;
        if opts.report_every > 0 {
            n = n.min(opts.report_every - world.tick % opts.report_every);
        }
        stepper.advance(&mut world, n);
        if opts.report_every > 0
            && world.tick.is_multiple_of(opts.report_every)
            && world.tick < target
        {
            emit_report(&world);
        }
    }
    emit_report(&world);
    world
}

/// CPU or GPU tick driver with automatic CPU fallback.
pub struct Stepper {
    cpu_scratch: crate::world::CpuScratch,
    #[cfg(feature = "gpu")]
    gpu: Option<crate::gpu::GpuSim>,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    detail: usize,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    field: Option<crate::detail::DetailField>,
}

impl Stepper {
    #[allow(unused_variables)]
    pub fn new(want_gpu: bool) -> Self {
        #[cfg(feature = "gpu")]
        {
            let gpu = if want_gpu {
                match crate::gpu::GpuSim::new() {
                    Ok(sim) => {
                        eprintln!("backend: gpu {}", sim.adapter_label());
                        Some(sim)
                    }
                    Err(err) => {
                        eprintln!("backend: cpu (GPU unavailable: {err})");
                        None
                    }
                }
            } else {
                None
            };
            Self {
                gpu,
                cpu_scratch: crate::world::CpuScratch::default(),
                detail: 1,
                field: None,
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            if want_gpu {
                eprintln!("backend: cpu (built without --features gpu)");
            }
            Self {
                cpu_scratch: crate::world::CpuScratch::default(),
                detail: 1,
                field: None,
            }
        }
    }

    /// Choose the GPU detail factor (ignored on the CPU backend).
    pub fn set_detail(&mut self, k: usize) {
        self.detail = k.clamp(1, crate::detail::MAX_DETAIL);
        self.field = None;
    }

    /// (submissions, readbacks, uploads, max detail for `world`) on the GPU.
    #[allow(unused_variables)]
    pub fn gpu_counters(&self, world: &World) -> Option<(u64, u64, u64, usize)> {
        #[cfg(feature = "gpu")]
        {
            self.gpu
                .as_ref()
                .map(|g| (g.submits, g.readbacks, g.uploads, g.max_detail_for(world)))
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    pub fn is_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// Advance exactly `n` ticks.
    pub fn advance(&mut self, world: &mut World, n: u64) {
        let target = world.tick + n;
        #[cfg(feature = "gpu")]
        if let Some(sim) = self.gpu.as_mut() {
            while world.tick < target {
                let chunk = (target - world.tick).min(crate::gpu::MAX_BATCH as u64) as u32;
                let res = sim.advance_detailed(world, &mut self.field, self.detail, chunk);
                if let Err(err) = res {
                    eprintln!("GPU fault: {err}; continuing on CPU");
                    self.gpu = None;
                    self.field = None;
                    break;
                }
            }
        }
        while world.tick < target {
            world.step_with_scratch(&mut self.cpu_scratch);
        }
    }
}

fn tps(ticks: u64, start: Instant) -> f64 {
    let secs = start.elapsed().as_secs_f64();
    if secs > 0.0 {
        ticks as f64 / secs
    } else {
        0.0
    }
}
