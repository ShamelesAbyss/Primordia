//! End-to-end persistence: a real World's genome and run record survive a
//! save/reload cycle in an isolated save root.

use primordia::bestiary::Bestiary;
use primordia::chronicle::Chronicle;
use primordia::genome::GenomeVault;
use primordia::World;
use std::path::PathBuf;

struct TempRoot(PathBuf);

impl TempRoot {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p =
            std::env::temp_dir().join(format!("primordia-it-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn world_genome_round_trips_through_vault() {
    let root = TempRoot::new("vault");
    let mut world = World::from_seed(1234, 32, 16, None);
    for _ in 0..3 {
        world.step();
    }
    let snap = world.genome_snapshot("integration");

    let mut vault = GenomeVault::load_or_new_in(&root.0);
    let id = vault.save_snapshot(&snap).unwrap();
    assert!(root.0.join("genomes").join(format!("{id}.json")).exists());
    assert!(root.0.join("genomes/index.json").exists());

    let mut vault = GenomeVault::load_or_new_in(&root.0);
    let (loaded_id, loaded) = vault.load_best_snapshot().unwrap().unwrap();
    assert_eq!(loaded_id, id);
    assert_eq!(loaded.seed, 1234);
    assert_eq!(loaded.channels, world.channels);
    assert_eq!(loaded.rules.len(), world.rules.len());
    assert_eq!(loaded.cells, world.cells);

    // A vault genome can seed a new world that runs and stays bounded.
    let mut revived = World::from_genome_snapshot(loaded, 32, 16);
    for _ in 0..5 {
        revived.step();
    }
    assert!(revived
        .cells
        .iter()
        .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
}

#[test]
fn chronicle_and_bestiary_persist_in_custom_root() {
    let root = TempRoot::new("chron");
    let world = World::from_seed(99, 32, 16, None);
    let mut record = world.chronicle_record("integration");

    let mut chronicle = Chronicle::load_or_new_in(&root.0);
    chronicle.record(record.clone());
    chronicle.save().unwrap();
    assert_eq!(Chronicle::load_or_new_in(&root.0).total_runs_recorded, 1);

    record.score = 0.95; // force promotion
    let mut bestiary = Bestiary::load_or_new_in(&root.0);
    assert!(bestiary.consider(&record).unwrap().is_some());
    let reloaded = Bestiary::load_or_new_in(&root.0);
    assert_eq!(reloaded.entries.len(), 1);
    assert_eq!(reloaded.entries[0].seed, 99);

    // Nothing leaked into the default ./saves relative to this root.
    assert!(!root.0.join("saves").exists());
}
