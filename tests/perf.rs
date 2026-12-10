//! Lightweight performance regression guard (no criterion / benches).
//!
//! Ignored by default because timing is meaningless in debug builds. Run:
//!
//!     cargo test --release --test perf -- --ignored --nocapture
//!
//! Override the floor with `PRIMORDIA_MIN_TPS` (e.g. on slow CI runners).

use primordia::cli::Options;
use primordia::headless;
use std::time::Instant;

const DEFAULT_MIN_TPS: f64 = 60.0;

#[test]
#[ignore = "perf guard: run with --release --ignored"]
fn release_tps_at_default_size() {
    if cfg!(debug_assertions) {
        eprintln!("skipping perf guard: build with --release");
        return;
    }
    let min_tps = std::env::var("PRIMORDIA_MIN_TPS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(DEFAULT_MIN_TPS);

    let ticks = 120;
    let mut results = Vec::new();
    // Several seeds (rule count and kernel radius vary per universe). Each
    // seed takes its best of 3 runs to shrug off scheduler noise, and the
    // guard checks the median across seeds.
    for seed in [1u64, 2, 3, 0xC0FFEE, 0xDEAD_BEEF] {
        let opts = Options {
            seed: Some(seed),
            ticks,
            width: 132,
            height: 72,
            json: true,
            report_every: 0,
            ..Default::default()
        };
        let mut best = 0.0f64;
        let mut shape = (0, 0);
        for _ in 0..3 {
            let start = Instant::now();
            let world = headless::run(&opts, |_| {});
            best = best.max(ticks as f64 / start.elapsed().as_secs_f64());
            shape = (world.rules.len(), world.radius);
        }
        eprintln!(
            "seed {seed:#x}: best {best:.1} tps (rules={}, radius={})",
            shape.0, shape.1
        );
        results.push(best);
    }
    results.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = results[results.len() / 2];
    eprintln!("median {median:.1} tps (floor {min_tps})");
    assert!(
        median >= min_tps,
        "perf regression: median {median:.1} tps < {min_tps} at 132x72 ({results:?})"
    );
}
