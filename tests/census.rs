//! Integration tests for the organism census against the real simulation.

use std::collections::HashSet;
use std::time::Instant;

use primordia::census::{segment, Census, CensusConfig, CensusEvent};
use primordia::World;

#[test]
fn census_on_live_world_holds_invariants() {
    let mut world = World::from_seed(42, 64, 48, None);
    let mut census = Census::new(CensusConfig::default());
    let mut seen_ids = HashSet::new();
    for _ in 0..30 {
        world.step();
        let frame = census.observe(&world);
        let (w, h) = (world.w, world.h);
        let area: usize = frame.organisms.iter().map(|o| o.body.area).sum();
        assert!(area <= w * h);
        assert_eq!(frame.metrics.count, frame.organisms.len());
        assert_eq!(frame.metrics.total_area, area);
        let ids: HashSet<u64> = frame.organisms.iter().map(|o| o.id).collect();
        assert_eq!(ids.len(), frame.organisms.len(), "ids must be unique");
        for o in &frame.organisms {
            let c = &o.body;
            assert!(c.area >= CensusConfig::default().min_cells);
            assert!(c.centroid.0 >= 0.0 && c.centroid.0 < w as f32);
            assert!(c.centroid.1 >= 0.0 && c.centroid.1 < h as f32);
            assert!((c.composition.iter().sum::<f32>() - 1.0).abs() < 1e-3);
            assert!(c.mass > 0.0 && c.mass.is_finite());
            assert!((0.0..=1.0).contains(&c.compactness));
            assert!((0.0..=1.0).contains(&c.eccentricity));
            assert!(o.age <= world.tick);
            seen_ids.insert(o.id);
        }
        assert!((0.0..=(world.channels as f64).ln() + 1e-9).contains(&frame.metrics.diversity));
        if let Some(id) = frame.metrics.most_interesting {
            assert!(frame.organism(id).is_some());
        }
        for e in &frame.events {
            if let CensusEvent::Birth { id, .. } = e {
                assert!(ids.contains(id));
            }
        }
    }
    assert!(census.event_log().len() <= census.config.event_log_capacity);
}

/// Performance budget: < 3 ms for a 200x144x13 field in release builds.
/// Run `cargo test --release --test census -- --nocapture` to see timings.
#[test]
fn segment_is_fast() {
    let mut world = World::from_seed(7, 200, 144, None);
    for _ in 0..5 {
        world.step();
    }
    let cfg = CensusConfig::default();
    let mut census = Census::new(cfg.clone());
    let iters = 50;
    let mut best_seg = f64::MAX;
    let mut best_obs = f64::MAX;
    let mut n = 0;
    for _ in 0..iters {
        let t = Instant::now();
        n = segment(&world.cells, world.w, world.h, world.channels, &cfg).len();
        best_seg = best_seg.min(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        census.observe(&world);
        best_obs = best_obs.min(t.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "census 200x144x{}: segment {best_seg:.3} ms, observe {best_obs:.3} ms, {n} components",
        world.channels
    );
    if !cfg!(debug_assertions) {
        assert!(best_seg < 3.0, "segment took {best_seg:.3} ms");
        assert!(best_obs < 3.0, "observe took {best_obs:.3} ms");
    }
}

/// Sample report: `cargo test --release --test census -- --ignored --nocapture`.
#[test]
#[ignore]
fn report_seed_42() {
    let mut world = World::from_seed(42, 132, 72, None);
    let mut census = Census::new(CensusConfig::default());
    for t in 1..=200 {
        world.step();
        if t % 10 == 0 {
            census.observe(&world);
        }
    }
    let f = census.frame();
    let m = &f.metrics;
    println!(
        "seed 42 @ tick {} (132x72): threshold {:.3}, organisms {}, mean area {:.1}, max area {}, richness {}, diversity {:.3} nats",
        f.tick, f.threshold, m.count, m.mean_area, m.max_area, m.richness, m.diversity
    );
    println!("species counts {:?}", m.species_counts);
    let mut orgs = f.organisms.clone();
    orgs.sort_by_key(|o| std::cmp::Reverse(o.body.area));
    for o in orgs.iter().take(6) {
        println!(
            "  #{} age {} area {} mass {:.1} at ({:.1},{:.1}) v ({:.2},{:.2}) rg {:.1} ecc {:.2} compact {:.2} species {}",
            o.id, o.age, o.body.area, o.body.mass, o.body.centroid.0, o.body.centroid.1,
            o.velocity.0, o.velocity.1, o.body.radius_of_gyration, o.body.eccentricity,
            o.body.compactness, o.body.dominant_channel
        );
    }
    println!("most interesting: {:?}", m.most_interesting);
    let mut kinds = std::collections::BTreeMap::new();
    for e in census.event_log() {
        let k = match e {
            CensusEvent::Birth { .. } => "birth",
            CensusEvent::Death { .. } => "death",
            CensusEvent::Fission { .. } => "fission",
            CensusEvent::Fusion { .. } => "fusion",
        };
        *kinds.entry(k).or_insert(0) += 1;
    }
    println!("event log: {kinds:?}");
}
