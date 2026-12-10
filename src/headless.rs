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
    let mut stepper = Stepper::new(opts.gpu);
    stepper.set_detail(opts.detail);
    let start = Instant::now();
    while world.tick < opts.ticks {
        let mut n = opts.ticks - world.tick;
        if opts.report_every > 0 {
            n = n.min(opts.report_every - world.tick % opts.report_every);
        }
        stepper.advance(&mut world, n);
        if opts.report_every > 0 && world.tick % opts.report_every == 0 && world.tick < opts.ticks {
            emit(&report(&world, tps(world.tick, start)));
        }
    }
    emit(&report(&world, tps(world.tick, start)));
    world
}

/// CPU or GPU tick driver with automatic CPU fallback.
pub struct Stepper {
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
            world.step();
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
