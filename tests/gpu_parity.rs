//! GPU backend must reproduce the CPU simulation. Skips (passes) when no
//! adapter is present so CI without a GPU stays green.
#![cfg(feature = "gpu")]

use primordia::gpu::GpuSim;
use primordia::World;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
}

fn sim() -> Option<GpuSim> {
    match GpuSim::new() {
        Ok(s) => Some(s),
        Err(e) => {
            assert!(
                std::env::var("PRIMORDIA_REQUIRE_GPU").as_deref() != Ok("1"),
                "GPU verification requires an actual adapter: {e}"
            );
            eprintln!("skipping: {e}");
            None
        }
    }
}

#[test]
fn gpu_matches_cpu_single_and_batched() {
    let Some(mut gpu) = sim() else { return };
    for (seed, w, h) in [(7u64, 61, 37), (0xC0FFEE, 48, 24)] {
        let mut cpu = World::from_seed(seed, w, h, None);
        let mut g1 = World::from_seed(seed, w, h, None);
        let mut gb = World::from_seed(seed, w, h, None);
        for _ in 0..12 {
            cpu.step();
            gpu.advance(&mut g1, 1).unwrap();
        }
        gpu.advance(&mut gb, 12).unwrap();
        assert_eq!(cpu.tick, g1.tick);
        assert_eq!(cpu.tick, gb.tick);
        let d1 = max_abs_diff(&cpu.cells, &g1.cells);
        let db = max_abs_diff(&cpu.cells, &gb.cells);
        assert!(d1 < 1e-4, "seed {seed}: single-step drift {d1}");
        assert!(db < 1e-4, "seed {seed}: batched drift {db}");
        // Single-tick telemetry is identical in form to the CPU path.
        assert!((cpu.motion_score - g1.motion_score).abs() < 1e-4);
    }
}

#[test]
fn cpu_edits_are_picked_up_and_reuse_is_safe() {
    let Some(mut gpu) = sim() else { return };
    let mut cpu = World::from_seed(3, 40, 30, None);
    let mut g = World::from_seed(3, 40, 30, None);
    gpu.advance(&mut g, 3).unwrap();
    for _ in 0..3 {
        cpu.step();
    }
    // Simulate a brush stroke / reseed on the CPU side.
    for v in cpu.cells.iter_mut().take(500) {
        *v = 0.5;
    }
    for v in g.cells.iter_mut().take(500) {
        *v = 0.5;
    }
    cpu.step();
    gpu.advance(&mut g, 1).unwrap();
    assert!(max_abs_diff(&cpu.cells, &g.cells) < 1e-4);

    // A different world (shape + rules) on the same engine: no stale state.
    let mut cpu2 = World::from_seed(99, 52, 26, None);
    let mut g2 = World::from_seed(99, 52, 26, None);
    cpu2.step();
    cpu2.step();
    gpu.advance(&mut g2, 2).unwrap();
    assert!(max_abs_diff(&cpu2.cells, &g2.cells) < 1e-4);
}

#[test]
fn reseed_boundary_matches_cpu() {
    let Some(mut gpu) = sim() else { return };
    let mut cpu = World::from_seed(11, 32, 20, None);
    let mut g = World::from_seed(11, 32, 20, None);
    cpu.tick = 2395;
    g.tick = 2395;
    for _ in 0..8 {
        cpu.step();
    }
    gpu.advance(&mut g, 8).unwrap();
    assert_eq!(cpu.tick, g.tick);
    assert!(max_abs_diff(&cpu.cells, &g.cells) < 1e-4);
}

#[test]
fn resident_batches_avoid_field_transfers_until_observed() {
    let Some(gpu) = sim() else { return };
    let mut cpu = World::from_seed(47, 39, 25, None);
    let mut resident = gpu
        .into_resident(World::from_seed(47, 39, 25, None))
        .unwrap();
    assert_eq!(resident.field_transfers(), (1, 0));
    assert!(resident.advance(primordia::gpu::MAX_BATCH + 1).is_err());
    for steps in [1, 4, 3, 2, 7] {
        resident.advance(steps).unwrap();
        for _ in 0..steps {
            cpu.step();
        }
    }
    assert_eq!(resident.tick(), cpu.tick);
    assert_eq!(resident.field_transfers(), (1, 0));
    let cells = resident.snapshot_cells().unwrap();
    assert!(cells.iter().all(|v| v.is_finite()));
    assert!(max_abs_diff(&cpu.cells, cells) < 1e-4);
    assert_eq!(resident.field_transfers(), (1, 1));
    resident.snapshot_cells().unwrap();
    assert_eq!(resident.field_transfers(), (1, 1));
}

#[test]
fn resident_reseed_is_synchronized_without_resetting_gpu_progress() {
    let Some(gpu) = sim() else { return };
    let mut cpu = World::from_seed(11, 32, 20, None);
    let mut world = World::from_seed(11, 32, 20, None);
    cpu.tick = 2395;
    world.tick = 2395;
    let mut resident = gpu.into_resident(world).unwrap();
    resident.advance(8).unwrap();
    for _ in 0..8 {
        cpu.step();
    }
    assert_eq!(resident.tick(), 2403);
    assert_eq!(resident.field_transfers(), (2, 1));
    assert!(max_abs_diff(&cpu.cells, resident.snapshot_cells().unwrap()) < 1e-4);
    assert_eq!(resident.field_transfers(), (2, 2));
}
