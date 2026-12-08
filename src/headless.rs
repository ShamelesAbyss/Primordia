//! Headless simulation runner: reproducible, scriptable, CI-friendly.

use crate::cli::Options;
use crate::World;
use serde::Serialize;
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
    }
}

impl Report {
    pub fn human(&self) -> String {
        format!(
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
        )
    }
}

/// Run a headless simulation, calling `emit` for every report produced.
pub fn run(opts: &Options, mut emit: impl FnMut(&Report)) -> World {
    let mut world = match opts.seed {
        Some(seed) => World::from_seed(seed, opts.width, opts.height, None),
        None => World::new(opts.width, opts.height, None),
    };
    let start = Instant::now();
    for _ in 0..opts.ticks {
        world.step();
        if opts.report_every > 0 && world.tick % opts.report_every == 0 && world.tick < opts.ticks {
            emit(&report(&world, tps(world.tick, start)));
        }
    }
    emit(&report(&world, tps(world.tick, start)));
    world
}

fn tps(ticks: u64, start: Instant) -> f64 {
    let secs = start.elapsed().as_secs_f64();
    if secs > 0.0 {
        ticks as f64 / secs
    } else {
        0.0
    }
}
