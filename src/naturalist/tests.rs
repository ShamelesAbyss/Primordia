use super::*;
use crate::census::{segment, Census, CensusConfig, Threshold};

const CH: usize = 4;

struct Field {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl Field {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h * CH],
        }
    }
    fn set(&mut self, x: i32, y: i32, c: usize, v: f32) {
        let x = x.rem_euclid(self.w as i32) as usize;
        let y = y.rem_euclid(self.h as i32) as usize;
        self.data[(y * self.w + x) * CH + c] = v;
    }
    fn disc(&mut self, cx: i32, cy: i32, r: i32, c: usize) {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    let v = 1.0 - 0.5 * ((dx * dx + dy * dy) as f32 / (r * r) as f32);
                    self.set(cx + dx, cy + dy, c, v);
                }
            }
        }
    }
    fn bar(&mut self, x0: i32, y0: i32, len: i32, c: usize) {
        for x in x0..x0 + len {
            self.set(x, y0, c, 0.9);
            self.set(x, y0 + 1, c, 0.9);
        }
    }
}

fn census_cfg() -> CensusConfig {
    CensusConfig {
        threshold: Threshold::Fixed(0.1),
        min_cells: 3,
        ..CensusConfig::default()
    }
}

fn fp(area: f32, speed: f32) -> Fingerprint {
    Fingerprint {
        area,
        compactness: 0.7,
        eccentricity: 0.2,
        radius_of_gyration: area.sqrt() * 0.4,
        speed,
        turning: 0.0,
        pulsation: 0.05,
        fission_rate: 0.0,
        radial_profile: [0.2, 0.2, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05],
        composition: vec![1.0, 0.0, 0.0, 0.0],
        dominant_channel: 0,
    }
}

/// Run a moving disc (and optionally a bar) through census + guide for `frames`.
fn run(guide: &mut FieldGuide, universe: &str, frames: u64, with_bar: bool) -> Vec<Discovery> {
    let mut census = Census::new(census_cfg());
    let mut found = Vec::new();
    for t in 0..frames {
        let mut f = Field::new(64, 48);
        f.disc(10 + t as i32, 20, 4, 1);
        if with_bar {
            f.bar(30, 5 + t as i32 % 3, 24, 2);
        }
        let frame = census.observe_field(&f.data, f.w, f.h, CH, t * 5);
        found.extend(guide.observe_field(frame, &f.data, f.w, f.h, CH, universe));
    }
    found
}

#[test]
fn names_are_deterministic() {
    let a = fp(40.0, 0.4);
    let b = a.clone();
    assert_eq!(names::genus_name(&a), names::genus_name(&b));
    let g = names::genus_name(&a);
    assert_eq!(
        names::epithet_candidates(&a, &g),
        names::epithet_candidates(&b, &g)
    );
    assert_eq!(
        names::common_name(&a, "teal"),
        names::common_name(&b, "teal")
    );
    assert_eq!(names::describe(&a), names::describe(&b));
    assert!(g.chars().next().unwrap().is_uppercase());
    assert!(names::family_name(&g).ends_with("idae"));

    // Two independent guides fed identical runs produce identical catalogues.
    let mut g1 = FieldGuide::default();
    let mut g2 = FieldGuide::default();
    let d1 = run(&mut g1, "alpha", 12, true);
    let d2 = run(&mut g2, "alpha", 12, true);
    assert_eq!(d1, d2);
    let n1: Vec<_> = g1.species.iter().map(|s| s.name.clone()).collect();
    let n2: Vec<_> = g2.species.iter().map(|s| s.name.clone()).collect();
    assert_eq!(n1, n2);
}

#[test]
fn gender_agreement() {
    assert_eq!(names::gender_of("Cyclodermis"), names::Gender::Feminine);
    assert_eq!(names::gender_of("Sphaerococcus"), names::Gender::Masculine);
    assert_eq!(names::gender_of("Nematozoon"), names::Gender::Neuter);
    let mut f = fp(40.0, 0.0);
    f.eccentricity = 0.95;
    let e = names::epithet_candidates(&f, "Nematozoon");
    assert!(e.contains(&"elongatum".to_string()), "{e:?}");
    let e = names::epithet_candidates(&f, "Spirodermis");
    assert!(e.contains(&"elongata".to_string()), "{e:?}");
}

#[test]
fn same_morphotype_is_one_species_across_universes() {
    let mut guide = FieldGuide::default();
    let mut discoveries = Vec::new();
    for u in 0..5 {
        discoveries.extend(run(&mut guide, &format!("universe-{u}"), 10, false));
    }
    assert_eq!(guide.species.len(), 1, "{:#?}", guide.species);
    assert_eq!(discoveries.len(), 1);
    assert!(discoveries[0].new_family && discoveries[0].new_genus);
    assert!(discoveries[0].text.contains(&discoveries[0].binomial));
    let s = &guide.species[0];
    assert_eq!(s.sightings, 5);
    assert_eq!(s.universes.len(), 5);
    assert_eq!(s.first_seen.universe, "universe-0");
    assert_eq!(s.last_seen.universe, "universe-4");
}

#[test]
fn different_shapes_are_different_species() {
    let mut guide = FieldGuide::default();
    let d = run(&mut guide, "alpha", 10, true);
    assert_eq!(guide.species.len(), 2, "{:#?}", guide.species);
    assert_eq!(d.len(), 2);
    assert_ne!(d[0].binomial, d[1].binomial);
    let a = &guide.species[0].mean;
    let b = &guide.species[1].mean;
    assert!(a.distance(b) > guide.config.species_threshold);
}

#[test]
fn radial_profile_is_rotation_invariant() {
    let (w, h) = (40, 40);
    // Asymmetric blob: an L with a blob on one arm.
    let mut cells: Vec<(i32, i32)> = Vec::new();
    for i in 0..8 {
        cells.push((i, 0));
        cells.push((0, i));
    }
    for dy in -1..=1 {
        for dx in -1..=1 {
            cells.push((7 + dx, 1 + dy));
        }
    }
    let make = |rot: bool| {
        let mut f = Field::new(w, h);
        for &(x, y) in &cells {
            // 90° rotation about the origin: (x, y) -> (-y, x).
            let (x, y) = if rot { (-y, x) } else { (x, y) };
            f.set(38 + x, 37 + y, 0, 0.5 + 0.05 * (x.abs() + y.abs()) as f32);
        }
        f
    };
    let profile = |f: &Field| {
        let c = segment(&f.data, w, h, CH, &census_cfg()).remove(0);
        radial_profile(&f.data, w, h, CH, c.centroid, c.bounding_radius + 0.5, 0.1)
    };
    let (a, b) = (profile(&make(false)), profile(&make(true)));
    assert!((a.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    for k in 0..RADIAL_BINS {
        assert!((a[k] - b[k]).abs() < 1e-4, "bin {k}: {a:?} vs {b:?}");
    }
}

#[test]
fn portrait_size_bounds() {
    for &(w, h, r) in &[
        (64usize, 48usize, 1.0f32),
        (64, 48, 4.0),
        (200, 144, 60.0),
        (30, 12, 40.0),
    ] {
        let mut f = vec![0.0f32; w * h * CH];
        for (i, v) in f.iter_mut().enumerate() {
            *v = ((i * 7919) % 100) as f32 / 100.0;
        }
        let p = Portrait::capture(&f, w, h, CH, (w as f32 / 2.0, h as f32 / 2.0), r, 0.1);
        assert!(
            p.width >= 1 && p.width <= PORTRAIT_MAX_W,
            "{} for r {r}",
            p.width
        );
        assert!(
            p.height >= 1 && p.height <= PORTRAIT_MAX_H,
            "{} for r {r}",
            p.height
        );
        assert_eq!(p.cells.len(), p.width * p.height);
        let lines = p.lines();
        assert_eq!(lines.len(), p.height);
        assert!(lines.iter().all(|l| l.chars().count() == p.width));
        assert!(p.cells.iter().all(|c| (c.channel as usize) < CH));
    }
    let empty = Portrait::capture(&[], 0, 0, CH, (0.0, 0.0), 3.0, 0.1);
    assert!(empty.lines().is_empty());
}

#[test]
fn portrait_shows_the_specimen() {
    let mut guide = FieldGuide::default();
    run(&mut guide, "alpha", 8, false);
    let lines = portrait_lines(&guide.species[0]);
    let joined = lines.join("\n");
    assert!(joined.contains('█'), "{joined}");
    assert!(guide.species[0]
        .portrait
        .cells
        .iter()
        .any(|c| c.channel == 1));
}

#[test]
fn save_load_round_trip() {
    let dir = std::env::temp_dir().join(format!(
        "primordia-naturalist-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let path = dir.join("saves").join("field_guide.json");
    let mut guide = FieldGuide::default();
    run(&mut guide, "alpha", 10, true);
    guide.save_to(&path).unwrap();
    assert!(path.exists());
    assert!(!dir.join("saves").join("field_guide.json.tmp").exists());
    let loaded = FieldGuide::load(&path, NaturalistConfig::default()).unwrap();
    assert_eq!(loaded.species, guide.species);
    assert_eq!(loaded.genera, guide.genera);
    assert_eq!(loaded.families, guide.families);
    assert_eq!(loaded.total_sightings, guide.total_sightings);

    // Resuming: the next new species must not reuse ids.
    let mut resumed = loaded;
    let (id, d) = resumed.classify(
        fp(900.0, 1.5),
        Sighting {
            universe: "beta".into(),
            tick: 1,
        },
        1,
        Portrait::default,
    );
    assert!(d.is_some());
    assert!(guide.species.iter().all(|s| s.id != id));

    let md = dir.join("saves").join("FIELD_GUIDE.md");
    guide.export_markdown(&md).unwrap();
    let text = std::fs::read_to_string(&md).unwrap();
    for s in &guide.species {
        assert!(text.contains(&s.name));
    }
    assert!(text.contains("```"));
    assert!(text.contains("First seen: alpha"));

    assert!(FieldGuide::load(dir.join("missing.json"), NaturalistConfig::default()).is_err());
    let fresh = FieldGuide::load_or_new(dir.join("missing.json"), NaturalistConfig::default());
    assert!(fresh.species.is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn catalogue_is_bounded() {
    let mut guide = FieldGuide::new(NaturalistConfig {
        max_species: 10,
        species_threshold: 0.01,
        ..NaturalistConfig::default()
    });
    for k in 0..50 {
        let (_, d) = guide.classify(
            fp(10.0 * 1.2f32.powi(k), 0.0),
            Sighting {
                universe: "u".into(),
                tick: k as u64,
            },
            k as u64,
            Portrait::default,
        );
        assert!(d.is_some());
        assert!(guide.species.len() <= 10);
    }
    assert_eq!(guide.species.len(), 10);
    // Taxonomy stays consistent after eviction.
    for s in &guide.species {
        let g = guide.genus(s.genus_id).expect("genus");
        assert!(guide.family(g.family_id).is_some());
    }
    for g in &guide.genera {
        assert!(guide.species.iter().any(|s| s.genus_id == g.id));
    }
    let names: std::collections::HashSet<_> = guide.species.iter().map(|s| &s.name).collect();
    assert_eq!(names.len(), guide.species.len(), "binomials must be unique");
}

#[test]
fn taxonomy_groups_similar_species() {
    let mut guide = FieldGuide::default();
    let s = |t| Sighting {
        universe: "u".into(),
        tick: t,
    };
    // Same body, different speeds: distinct species, same genus.
    let (a, _) = guide.classify(fp(40.0, 0.0), s(0), 1, Portrait::default);
    let (b, _) = guide.classify(fp(40.0, 1.0), s(1), 2, Portrait::default);
    // Radically different: new genus.
    let mut far = fp(2000.0, 2.0);
    far.composition = vec![0.0, 0.0, 0.0, 1.0];
    far.dominant_channel = 3;
    far.eccentricity = 0.99;
    far.compactness = 0.05;
    let (c, _) = guide.classify(far, s(2), 3, Portrait::default);
    let sp = |id| guide.species_by_id(id).unwrap();
    assert_ne!(a, b);
    assert_eq!(sp(a).genus_id, sp(b).genus_id);
    assert_ne!(sp(a).genus_id, sp(c).genus_id);
    let ga = guide.genus(sp(a).genus_id).unwrap().name.clone();
    assert!(sp(a).name.starts_with(&ga) && sp(b).name.starts_with(&ga));
}

#[test]
fn rarity_tiers() {
    assert_eq!(Rarity::from_share(50, 100), Rarity::Common);
    assert_eq!(Rarity::from_share(5, 100), Rarity::Uncommon);
    assert_eq!(Rarity::from_share(1, 100), Rarity::Rare);
    assert_eq!(Rarity::from_share(1, 1000), Rarity::Legendary);
    assert_eq!(Rarity::from_share(1, 1), Rarity::Uncommon);
}

#[test]
fn observe_is_fast_for_60_organisms() {
    let (w, h) = (200, 144);
    let mut census = Census::new(census_cfg());
    let mut guide = FieldGuide::default();
    let mut worst = 0f64;
    let mut total = 0f64;
    for t in 0..12u64 {
        let mut f = Field::new(w, h);
        for k in 0..60i32 {
            let (gx, gy) = (k % 10, k / 10);
            let r = 2 + (k % 4);
            f.disc(
                10 + gx * 19 + t as i32 % 3,
                12 + gy * 22,
                r,
                (k % CH as i32) as usize,
            );
        }
        let frame = census.observe_field(&f.data, w, h, CH, t);
        assert_eq!(frame.organisms.len(), 60);
        let start = std::time::Instant::now();
        guide.observe_field(frame, &f.data, w, h, CH, "bench");
        let ms = start.elapsed().as_secs_f64() * 1e3;
        worst = worst.max(ms);
        total += ms;
    }
    println!(
        "naturalist observe, 60 organisms: worst {worst:.3} ms, mean {:.3} ms, {} species",
        total / 12.0,
        guide.species.len()
    );
    assert!(guide.species.len() >= 4);
    if !cfg!(debug_assertions) {
        assert!(worst < 1.0, "observe took {worst:.3} ms");
    }
}
