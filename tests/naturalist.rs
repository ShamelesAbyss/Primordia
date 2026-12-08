//! Naturalist integration tests against the real simulation.

use primordia::census::{Census, CensusConfig};
use primordia::naturalist::{portrait_lines, FieldGuide, NaturalistConfig};
use primordia::World;

#[test]
fn field_guide_on_live_world() {
    let mut world = World::from_seed(42, 64, 48, None);
    let mut census = Census::new(CensusConfig::default());
    let mut guide = FieldGuide::new(NaturalistConfig::default());
    let mut discoveries = Vec::new();
    for t in 1..=60 {
        world.step();
        if t % 5 == 0 {
            let frame = census.observe(&world);
            discoveries.extend(guide.observe(frame, &world, "seed-42"));
        }
    }
    assert_eq!(discoveries.len(), guide.species.len());
    let mut names = std::collections::HashSet::new();
    for s in &guide.species {
        assert!(
            names.insert(s.name.clone()),
            "duplicate binomial {}",
            s.name
        );
        assert!(s.portrait.width <= 16 && s.portrait.height <= 8);
        assert!(guide.genus(s.genus_id).is_some());
        assert!(guide.family_of(s).is_some());
    }
    let classified: u64 = guide.species.iter().map(|s| s.sightings).sum();
    assert_eq!(classified, guide.total_sightings);
}

/// Sample output: `cargo test --release --test naturalist -- --ignored --nocapture`.
#[test]
#[ignore]
fn report_field_guide_seed_42() {
    let mut guide = FieldGuide::new(NaturalistConfig::default());
    for seed in [42u64, 7, 1234] {
        let name = format!("seed-{seed}");
        let mut world = World::from_seed(seed, 132, 72, None);
        let mut census = Census::new(CensusConfig::default());
        for t in 1..=400 {
            world.step();
            if t % 5 == 0 {
                let frame = census.observe(&world);
                for d in guide.observe(frame, &world, &name) {
                    println!("{}", d.text);
                }
            }
        }
    }
    println!(
        "\n{} species / {} genera / {} families, {} sightings\n",
        guide.species.len(),
        guide.genera.len(),
        guide.families.len(),
        guide.total_sightings
    );
    let mut sp: Vec<_> = guide.species.iter().collect();
    sp.sort_by_key(|s| std::cmp::Reverse(s.sightings));
    for s in sp.iter().take(4) {
        println!(
            "{} ({}) [{}] family {}: {}",
            s.name,
            s.common_name,
            guide.rarity(s).label(),
            guide.family_of(s).map(|f| f.name.as_str()).unwrap_or("?"),
            s.description
        );
        println!(
            "  sightings {} in {:?}; first seen {} t{}",
            s.sightings, s.universes, s.first_seen.universe, s.first_seen.tick
        );
        for l in portrait_lines(s) {
            println!("  |{l}|");
        }
    }
    let dir = std::env::temp_dir().join("primordia-field-guide-report");
    guide.save_to(dir.join("field_guide.json")).unwrap();
    guide.export_markdown(dir.join("FIELD_GUIDE.md")).unwrap();
    println!("wrote {}", dir.display());
}
