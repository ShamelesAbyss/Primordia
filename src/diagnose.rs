//! `primordia --gpu-diagnose`: reproducible GPU health, correctness and speed
//! check. Every number printed is measured on the machine running it.

use crate::cli::Options;
use crate::headless::Stepper;
use crate::World;
use std::time::Instant;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// Returns true when the GPU is usable and matches the CPU.
pub fn run(opts: &Options) -> bool {
    let status = crate::gpu::probe_gpu();
    println!("primordia {} gpu-diagnose", env!("CARGO_PKG_VERSION"));
    println!("probe: {}", status.note);
    println!(
        "adapter: {} backend: {}",
        status.adapter_name, status.backend
    );
    if !status.available {
        println!("result: GPU UNAVAILABLE (CPU backend will be used)");
        return false;
    }

    let seed = opts.seed.unwrap_or(0xC0FFEE);
    let (w, h) = (opts.width, opts.height);
    let check_ticks = 48u64;
    let bench_ticks = opts.ticks.max(60);

    // 1. Correctness: identical seed, size and rules on both backends.
    let mut cpu = World::from_seed(seed, w, h, None);
    let mut gpu_world = cpu.clone_for_diagnose();
    let mut gpu = Stepper::new(true);
    if !gpu.is_gpu() {
        println!("result: GPU ENGINE FAILED TO START");
        return false;
    }
    let mut worst = 0.0f32;
    for t in 0..check_ticks {
        cpu.step();
        gpu.advance(&mut gpu_world, 1);
        let d = max_abs_diff(&cpu.cells, &gpu_world.cells);
        worst = worst.max(d);
        if t == 0 || t + 1 == check_ticks {
            println!("check tick {:>3}: max |cpu-gpu| = {:.3e}", cpu.tick, d);
        }
    }
    let tol = 1e-3;
    let correct = worst <= tol && gpu.is_gpu();
    println!(
        "correctness: {} (worst {:.3e}, tolerance {:.0e}, {} ticks, seed {:#x}, {}x{}x{} rules={})",
        if correct { "PASS" } else { "FAIL" },
        worst,
        tol,
        check_ticks,
        seed,
        w,
        h,
        cpu.channels,
        cpu.rules.len()
    );

    // 2. Throughput on identical workloads.
    let mut a = World::from_seed(seed, w, h, None);
    let mut cpu_stepper = Stepper::new(false);
    let t0 = Instant::now();
    cpu_stepper.advance(&mut a, bench_ticks);
    let cpu_tps = bench_ticks as f64 / t0.elapsed().as_secs_f64();

    let mut b = World::from_seed(seed, w, h, None);
    gpu.advance(&mut b, 8); // warm-up (pipeline + allocation)
    let c0 = gpu.gpu_counters(&b).unwrap_or_default();
    let t1 = Instant::now();
    gpu.advance(&mut b, bench_ticks);
    let gpu_tps = bench_ticks as f64 / t1.elapsed().as_secs_f64();
    let c1 = gpu.gpu_counters(&b).unwrap_or_default();
    println!(
        "transfers over {} gpu ticks: {} submits, {} readbacks, {} uploads",
        bench_ticks,
        c1.0 - c0.0,
        c1.1 - c0.1,
        c1.2 - c0.2
    );
    println!(
        "throughput ({} ticks, {}x{}): cpu {:.1} tps, gpu {:.1} tps, ratio {:.2}x",
        bench_ticks,
        w,
        h,
        cpu_tps,
        gpu_tps,
        gpu_tps / cpu_tps.max(1e-9)
    );

    // 3. Detail mode: same universe on a finer grid (GPU only).
    let max_k = gpu.gpu_counters(&b).map_or(1, |c| c.3);
    let detail_ticks = (bench_ticks / 4).max(16);
    for k in 2..=max_k.min(opts.detail.max(2)) {
        let mut d = World::from_seed(seed, w, h, None);
        gpu.set_detail(k);
        gpu.advance(&mut d, 2);
        let t = Instant::now();
        gpu.advance(&mut d, detail_ticks);
        let tps = detail_ticks as f64 / t.elapsed().as_secs_f64();
        println!(
            "detail {k}x: {}x{} sim grid, {:.1} tps ({} ticks), mass {:.4}",
            w * k,
            h * k,
            tps,
            detail_ticks,
            d.mass()
        );
    }
    gpu.set_detail(1);
    println!("max detail on this device: {max_k}x");

    println!(
        "result: {}",
        if correct && gpu.is_gpu() {
            "GPU OK"
        } else {
            "GPU NOT USABLE"
        }
    );
    correct && gpu.is_gpu()
}
