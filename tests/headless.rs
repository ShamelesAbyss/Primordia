//! Headless simulation: determinism and numerical bounds.

use primordia::cli::Options;
use primordia::headless::{self, Report};

fn opts(seed: u64, ticks: u64, w: usize, h: usize) -> Options {
    Options {
        seed: Some(seed),
        ticks,
        width: w,
        height: h,
        json: true,
        report_every: 0,
        ..Default::default()
    }
}

/// Report as JSON with the wall-clock-dependent field removed.
fn stable(report: &Report) -> serde_json::Value {
    let mut v = serde_json::to_value(report).unwrap();
    v.as_object_mut().unwrap().remove("ticks_per_second");
    v
}

fn run(o: &Options) -> (Vec<serde_json::Value>, primordia::World) {
    let mut reports = Vec::new();
    let world = headless::run(o, |r| reports.push(stable(r)));
    (reports, world)
}

#[test]
fn same_seed_same_universe() {
    let o = opts(0xC0FFEE, 20, 32, 16);
    let (ra, wa) = run(&o);
    let (rb, wb) = run(&o);
    assert_eq!(ra, rb, "reports differ for identical seed");
    assert_eq!(wa.tick, 20);
    assert_eq!(wa.rules.len(), wb.rules.len());
    assert_eq!(wa.cells.len(), wb.cells.len());
    let first_diff = wa
        .cells
        .iter()
        .zip(&wb.cells)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(first_diff, None, "cells differ bitwise for identical seed");
}

#[test]
fn different_seeds_differ() {
    let (ra, _) = run(&opts(1, 5, 32, 16));
    let (rb, _) = run(&opts(2, 5, 32, 16));
    assert_ne!(ra, rb);
}

#[test]
fn fields_stay_finite_and_bounded() {
    // World::step is heavy in debug builds; one full-size run plus two
    // smaller ones keeps this under ~15s on 2 cores.
    for (seed, ticks, w, h) in [
        (7u64, 50, 48, 32),
        (42, 20, 32, 16),
        (0xDEAD_BEEF, 20, 24, 12),
    ] {
        let (reports, world) = run(&opts(seed, ticks, w, h));
        assert_eq!(world.tick, ticks);
        assert_eq!(world.cells.len(), w * h * world.channels);
        if let Some(bad) = world
            .cells
            .iter()
            .position(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            panic!("seed {seed}: cell {bad} = {}", world.cells[bad]);
        }
        let r = reports.last().unwrap();
        for key in ["mass", "motion", "entropy", "score"] {
            let v = r[key].as_f64().unwrap();
            assert!(v.is_finite(), "seed {seed}: {key} = {v}");
        }
        assert!(r["mass"].as_f64().unwrap() >= 0.0);
        assert_eq!(
            r["channel_masses"].as_array().unwrap().len(),
            world.channels
        );
    }
}

#[test]
fn report_every_emits_intermediate_reports() {
    let mut o = opts(3, 10, 32, 16);
    o.report_every = 4;
    let (reports, _) = run(&o);
    let ticks: Vec<u64> = reports
        .iter()
        .map(|r| r["tick"].as_u64().unwrap())
        .collect();
    assert_eq!(ticks, vec![4, 8, 10]);
}

#[test]
fn zero_ticks_reports_initial_state() {
    let (reports, world) = run(&opts(9, 0, 32, 16));
    assert_eq!(reports.len(), 1);
    assert_eq!(world.tick, 0);
    assert_eq!(reports[0]["seed"].as_u64(), Some(9));
}
