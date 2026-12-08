use anyhow::Result;
use serde::{Deserialize, Serialize};
#[cfg(test)]
use std::fs;
use std::path::{Path, PathBuf};

use crate::chronicle::{
    default_root, read_json_or_quarantine, unix_now, write_atomic, RunRecord, DEFAULT_SAVE_ROOT,
};

const BESTIARY_SUBDIR: &str = "bestiary";
const INDEX_FILE: &str = "index.json";
const MAX_ENTRIES: usize = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BestiaryEntry {
    pub version: u32,
    pub id: String,
    pub species_name: String,
    pub discovered_at_unix: u64,
    pub discovery_rank: u64,
    pub promotion_reason: String,
    pub morphology: String,
    pub rarity: String,
    pub tags: Vec<String>,
    pub record: RunRecord,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BestiaryIndexEntry {
    pub id: String,
    pub species_name: String,
    pub seed: u64,
    pub score: f32,
    pub motion_score: f32,
    pub entropy_score: f32,
    pub mass: f32,
    pub channels: usize,
    pub rules: usize,
    pub kernel_radius: i32,
    pub morphology: String,
    pub rarity: String,
    pub tags: Vec<String>,
    pub discovered_at_unix: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bestiary {
    pub version: u32,
    pub created_at_unix: u64,
    pub updated_at_unix: u64,
    pub total_discoveries: u64,
    pub entries: Vec<BestiaryIndexEntry>,
    /// Save root this bestiary persists into (files live in `<root>/bestiary`).
    #[serde(skip, default = "default_root")]
    pub root: PathBuf,
}

impl Bestiary {
    /// Load from (or create in) the default `saves/` directory.
    pub fn load_or_new() -> Self {
        Self::load_or_new_in(Path::new(DEFAULT_SAVE_ROOT))
    }

    /// Load from (or create in) an arbitrary save root.
    pub fn load_or_new_in(root: &Path) -> Self {
        let index_path = root.join(BESTIARY_SUBDIR).join(INDEX_FILE);
        if let Some(mut index) = read_json_or_quarantine::<Bestiary>(&index_path) {
            index.version = 2;
            index.root = root.to_path_buf();
            return index;
        }

        let now = unix_now();
        Self {
            version: 2,
            created_at_unix: now,
            updated_at_unix: now,
            total_discoveries: 0,
            entries: Vec::new(),
            root: root.to_path_buf(),
        }
    }

    pub fn dir(&self) -> PathBuf {
        self.root.join(BESTIARY_SUBDIR)
    }

    pub fn index_path(&self) -> PathBuf {
        self.dir().join(INDEX_FILE)
    }

    pub fn consider(&mut self, record: &RunRecord) -> Result<Option<String>> {
        if self.entries.iter().any(|entry| entry.seed == record.seed) {
            return Ok(None);
        }

        let Some(reason) = promotion_reason(record) else {
            return Ok(None);
        };

        // A full bestiary only admits species that beat its current worst;
        // otherwise the new entry would be written and immediately pruned.
        if self.entries.len() >= MAX_ENTRIES {
            let worst = self
                .entries
                .iter()
                .map(|entry| entry.score)
                .fold(f32::INFINITY, f32::min);
            if record.score.is_nan() || record.score <= worst {
                return Ok(None);
            }
        }

        let now = unix_now();
        let morphology = morphology(record);
        let rarity = rarity(record);
        let tags = tags(record);
        let species_name = species_name(
            record.seed,
            record.channels,
            record.motion_score,
            record.entropy_score,
            &morphology,
        );
        let id = species_id(&species_name, record.seed, self.total_discoveries + 1);

        let entry = BestiaryEntry {
            version: 2,
            id: id.clone(),
            species_name: species_name.clone(),
            discovered_at_unix: now,
            discovery_rank: self.total_discoveries + 1,
            promotion_reason: reason.clone(),
            morphology: morphology.clone(),
            rarity: rarity.clone(),
            tags: tags.clone(),
            record: record.clone(),
        };

        let json = serde_json::to_string_pretty(&entry)?;
        write_atomic(&self.dir().join(format!("{}.json", id)), json.as_bytes())?;

        self.entries.push(BestiaryIndexEntry {
            id: id.clone(),
            species_name: species_name.clone(),
            seed: record.seed,
            score: record.score,
            motion_score: record.motion_score,
            entropy_score: record.entropy_score,
            mass: record.mass,
            channels: record.channels,
            rules: record.rules,
            kernel_radius: record.kernel_radius,
            morphology,
            rarity,
            tags,
            discovered_at_unix: now,
        });

        self.entries.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Evict the lowest-scoring species and delete their entry files so
        // the bestiary directory stays bounded by MAX_ENTRIES.
        if self.entries.len() > MAX_ENTRIES {
            for pruned in self.entries.split_off(MAX_ENTRIES) {
                let _ = std::fs::remove_file(self.dir().join(format!("{}.json", pruned.id)));
            }
        }
        self.total_discoveries += 1;
        self.updated_at_unix = now;
        self.save()?;

        Ok(Some(format!(
            "bestiary discovered: {} [{} / {}]",
            species_name, reason, entry.rarity
        )))
    }

    pub fn save(&self) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        write_atomic(&self.index_path(), json.as_bytes())
    }

    pub fn status(&self) -> String {
        let rare = self
            .entries
            .iter()
            .filter(|entry| entry.rarity == "rare" || entry.rarity == "mythic")
            .count();

        format!("bestiary species={} rare+={}", self.entries.len(), rare)
    }
}

fn promotion_reason(record: &RunRecord) -> Option<String> {
    if record.score >= 0.60 {
        return Some("high survival score".to_string());
    }

    if record.motion_score >= 0.045 && record.entropy_score >= 0.280 && record.score >= 0.38 {
        return Some("mobile complex behavior".to_string());
    }

    if record.entropy_score >= 0.460 && record.score >= 0.40 {
        return Some("high living complexity".to_string());
    }

    if record.motion_score >= 0.075 && record.score >= 0.32 {
        return Some("strong drift signature".to_string());
    }

    if active_channels(record) >= 8 && record.entropy_score >= 0.380 && record.mass >= 0.055 {
        return Some("multi-channel ecological bloom".to_string());
    }

    None
}

fn morphology(record: &RunRecord) -> String {
    if record.motion_score >= 0.140 && record.entropy_score >= 0.420 {
        "swimmer".to_string()
    } else if record.motion_score >= 0.095 {
        "drifter".to_string()
    } else if record.entropy_score >= 0.600 {
        "bloom".to_string()
    } else if record.mass >= 0.340 {
        "reef".to_string()
    } else if record.mass <= 0.070 && record.entropy_score >= 0.250 {
        "spore".to_string()
    } else if record.positive_rules >= record.negative_rules * 2 {
        "radiant".to_string()
    } else if record.negative_rules >= record.positive_rules * 2 {
        "shadow".to_string()
    } else {
        "orbium".to_string()
    }
}

fn rarity(record: &RunRecord) -> String {
    if record.score >= 0.78
        || (record.motion_score >= 0.120 && record.entropy_score >= 0.500)
        || (active_channels(record) >= 10 && record.entropy_score >= 0.620 && record.mass >= 0.080)
    {
        "mythic".to_string()
    } else if record.score >= 0.620
        || record.motion_score >= 0.085
        || record.entropy_score >= 0.540
        || (active_channels(record) >= 8 && record.entropy_score >= 0.430 && record.mass >= 0.050)
    {
        "rare".to_string()
    } else if record.score >= 0.480 || record.entropy_score >= 0.340 || record.motion_score >= 0.045
    {
        "uncommon".to_string()
    } else {
        "common".to_string()
    }
}

fn tags(record: &RunRecord) -> Vec<String> {
    let mut tags = Vec::new();

    if record.motion_score >= 0.100 {
        tags.push("mobile".to_string());
    }
    if record.entropy_score >= 0.450 {
        tags.push("complex".to_string());
    }
    if record.mass >= 0.300 {
        tags.push("dense".to_string());
    }
    if record.mass <= 0.080 {
        tags.push("sparse".to_string());
    }
    // Every world runs all 13 channels, so describe how many actually carry
    // life and how evenly the biomass is spread across them.
    let active = active_channels(record);
    match active {
        0 => {}
        1 => tags.push("monochrome".to_string()),
        2..=3 => tags.push("few-channel".to_string()),
        4..=9 => tags.push("multi-channel".to_string()),
        _ => tags.push("polychromatic".to_string()),
    }
    if let Some(share) = dominant_channel_share(record) {
        if active > 1 && share >= 0.5 {
            tags.push("dominated".to_string());
        } else if active >= 6 && share <= 2.0 / active as f32 {
            tags.push("balanced".to_string());
        }
    }
    if record.rules >= 14 {
        tags.push("rule-rich".to_string());
    }
    if record.kernel_radius >= 6 {
        tags.push("wide-kernel".to_string());
    }
    if record.positive_rules > record.negative_rules {
        tags.push("growth-biased".to_string());
    }
    if record.negative_rules > record.positive_rules {
        tags.push("decay-biased".to_string());
    }

    if tags.is_empty() {
        tags.push("stable".to_string());
    }

    tags
}

/// Minimum share of total channel mass for a channel to count as "alive".
const ACTIVE_CHANNEL_SHARE: f32 = 0.03;

/// Number of channels holding a meaningful share of the biomass. Falls back
/// to the configured channel count for old records without channel masses.
fn active_channels(record: &RunRecord) -> usize {
    let total: f32 = record
        .channel_masses
        .iter()
        .filter(|m| m.is_finite() && **m > 0.0)
        .sum();
    if record.channel_masses.is_empty() {
        return record.channels;
    }
    if total <= 0.0 {
        return 0;
    }
    record
        .channel_masses
        .iter()
        .filter(|m| m.is_finite() && **m / total >= ACTIVE_CHANNEL_SHARE)
        .count()
}

/// Fraction of total channel mass held by the heaviest channel.
fn dominant_channel_share(record: &RunRecord) -> Option<f32> {
    let masses = record
        .channel_masses
        .iter()
        .filter(|m| m.is_finite() && **m > 0.0);
    let total: f32 = masses.clone().sum();
    if total <= 0.0 {
        return None;
    }
    Some(masses.fold(0.0, |a: f32, &m| a.max(m)) / total)
}

fn species_name(seed: u64, channels: usize, motion: f32, entropy: f32, morphology: &str) -> String {
    let prefixes = [
        "Abyssal",
        "Neon",
        "Crystal",
        "Void",
        "Radiant",
        "Lunar",
        "Echo",
        "Plasma",
        "Ghost",
        "Prismatic",
        "Ancient",
        "Iridescent",
        "Feral",
        "Oceanic",
        "Violet",
        "Solar",
    ];

    let bodies = match morphology {
        "swimmer" => [
            "Manta", "Ray", "Glider", "Serpent", "Nautilus", "Medusa", "Drifter", "Tide",
        ],
        "drifter" => [
            "Drifter", "Wisp", "Mote", "Lantern", "Pulse", "Orbium", "Ray", "Tide",
        ],
        "bloom" => [
            "Bloom", "Spore", "Reef", "Halo", "Pulse", "Medusa", "Wisp", "Orbium",
        ],
        "reef" => [
            "Reef", "Bloom", "Nautilus", "Halo", "Orbium", "Lantern", "Spore", "Medusa",
        ],
        "spore" => [
            "Spore", "Mote", "Wisp", "Lantern", "Pulse", "Bloom", "Orbium", "Drifter",
        ],
        "shadow" => [
            "Umbra", "Ghost", "Wraith", "Nocturne", "Abyss", "Mote", "Wisp", "Serpent",
        ],
        _ => [
            "Orbium", "Pulse", "Bloom", "Drifter", "Wisp", "Halo", "Nautilus", "Mote",
        ],
    };

    let suffixes = [
        "Prime", "Minor", "Major", "Vesper", "Aster", "Umbra", "Pelagic", "Nocturne", "Genesis",
        "Eidolon", "Fractal", "Lucent", "Abyss", "Halo", "Myriad", "Nova",
    ];

    let a = prefixes[(seed as usize) % prefixes.len()];
    let b = bodies[((seed >> 11) as usize).wrapping_add(channels) % bodies.len()];
    let c = suffixes[((seed >> 23) as usize)
        .wrapping_add((motion * 1000.0) as usize)
        .wrapping_add((entropy * 1000.0) as usize)
        % suffixes.len()];

    format!("{} {} {}", a, b, c)
}

fn species_id(name: &str, seed: u64, count: u64) -> String {
    let slug = name
        .to_lowercase()
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");

    format!("{}-{:03}-{:x}", slug, count, seed & 0xffff)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chronicle::test_support::{record, TempDir};

    #[test]
    fn promotion_thresholds() {
        assert!(promotion_reason(&record(1, 0.2)).is_none());
        assert_eq!(
            promotion_reason(&record(1, 0.6)).as_deref(),
            Some("high survival score")
        );
        let mut r = record(1, 0.38);
        r.motion_score = 0.045;
        r.entropy_score = 0.28;
        assert_eq!(
            promotion_reason(&r).as_deref(),
            Some("mobile complex behavior")
        );
        let mut r = record(1, 0.0);
        r.entropy_score = 0.38;
        r.mass = 0.055;
        assert_eq!(
            promotion_reason(&r).as_deref(),
            Some("multi-channel ecological bloom")
        );
    }

    #[test]
    fn rarity_ladder() {
        assert_eq!(rarity(&record(1, 0.1)), "common");
        assert_eq!(rarity(&record(1, 0.5)), "uncommon");
        assert_eq!(rarity(&record(1, 0.65)), "rare");
        assert_eq!(rarity(&record(1, 0.8)), "mythic");
        let mut r = record(1, 0.0);
        r.motion_score = 0.13;
        r.entropy_score = 0.55;
        assert_eq!(rarity(&r), "mythic");
    }

    #[test]
    fn morphology_and_tags() {
        let mut r = record(1, 0.0);
        r.motion_score = 0.15;
        r.entropy_score = 0.45;
        assert_eq!(morphology(&r), "swimmer");
        let mut r = record(1, 0.0);
        r.positive_rules = 10;
        r.negative_rules = 10;
        assert_eq!(morphology(&r), "orbium");
        r.positive_rules = 0;
        r.negative_rules = 0;
        // 0 >= 0*2: an empty rule set is classed "radiant".
        assert_eq!(morphology(&r), "radiant");
        let mut r = record(1, 0.0);
        r.mass = 0.05;
        let t = tags(&r);
        assert!(t.contains(&"sparse".to_string()));
        assert!(t.contains(&"rule-rich".to_string()));
    }

    #[test]
    fn channel_tags_reflect_active_channels() {
        let with = |masses: Vec<f32>| {
            let mut r = record(1, 0.0);
            r.channel_masses = masses;
            r
        };
        // Uniform over 13 channels.
        let t = tags(&with(vec![0.01; 13]));
        assert!(t.contains(&"polychromatic".to_string()));
        assert!(t.contains(&"balanced".to_string()));
        assert!(!t.iter().any(|t| t == "six-channel"));

        // One channel carries everything (others below 3%).
        let mut m = vec![0.0001; 13];
        m[4] = 0.2;
        let r = with(m);
        assert_eq!(active_channels(&r), 1);
        assert!(tags(&r).contains(&"monochrome".to_string()));

        // Three live channels, one dominant.
        let mut m = vec![0.0; 13];
        m[0] = 0.6;
        m[1] = 0.2;
        m[2] = 0.2;
        let t = tags(&with(m));
        assert!(t.contains(&"few-channel".to_string()));
        assert!(t.contains(&"dominated".to_string()));

        // Extinct and legacy (no channel masses) records.
        assert_eq!(active_channels(&with(vec![0.0; 13])), 0);
        assert_eq!(active_channels(&with(Vec::new())), 13);
        assert_eq!(active_channels(&with(vec![f32::NAN, 0.1])), 1);

        // Bloom promotion requires many *active* channels, not just 13 slots.
        let mut r = with(vec![0.0; 13]);
        r.channel_masses[0] = 0.1;
        r.entropy_score = 0.38;
        r.mass = 0.055;
        assert!(promotion_reason(&r).is_none());
    }

    #[test]
    fn full_bestiary_prunes_entries_and_files() {
        let tmp = TempDir::new("bestiary-prune");
        let mut b = Bestiary::load_or_new_in(&tmp.0);
        fs::create_dir_all(b.dir()).unwrap();
        // Fill to capacity cheaply with placeholder entries + files.
        let seed_entry = |b: &mut Bestiary, i: u64, score: f32| {
            let id = format!("filler-{i}");
            fs::write(b.dir().join(format!("{id}.json")), "{}").unwrap();
            b.entries.push(BestiaryIndexEntry {
                id,
                species_name: String::new(),
                seed: 1_000_000 + i,
                score,
                motion_score: 0.0,
                entropy_score: 0.0,
                mass: 0.0,
                channels: 13,
                rules: 0,
                kernel_radius: 4,
                morphology: String::new(),
                rarity: String::new(),
                tags: Vec::new(),
                discovered_at_unix: 0,
            });
        };
        for i in 0..MAX_ENTRIES as u64 {
            seed_entry(&mut b, i, 0.70 + i as f32 * 0.0001);
        }

        // Promotable, but no better than the current worst: rejected, no file.
        assert!(b.consider(&record(7, 0.65)).unwrap().is_none());
        assert_eq!(b.entries.len(), MAX_ENTRIES);

        // Better than the worst: admitted, worst evicted along with its file.
        assert!(b.consider(&record(8, 0.9)).unwrap().is_some());
        assert_eq!(b.entries.len(), MAX_ENTRIES);
        assert!(b.entries.iter().all(|e| e.id != "filler-0"));
        assert!(!b.dir().join("filler-0.json").exists());
        let files = fs::read_dir(b.dir())
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_name() != "index.json")
            .count();
        assert_eq!(files, MAX_ENTRIES);
    }

    #[test]
    fn species_naming_is_deterministic() {
        let r = record(0xDEAD_BEEF, 0.7);
        let m = morphology(&r);
        let a = species_name(r.seed, r.channels, r.motion_score, r.entropy_score, &m);
        let b = species_name(r.seed, r.channels, r.motion_score, r.entropy_score, &m);
        assert_eq!(a, b);
        assert_eq!(a.split(' ').count(), 3);
        // Golden value: changing the naming tables renames every saved species.
        assert_eq!(
            species_name(0, 0, 0.0, 0.0, "orbium"),
            "Abyssal Orbium Prime"
        );
        assert_eq!(
            species_id("Abyssal Orbium Prime", 0x1_2345, 7),
            "abyssal-orbium-prime-007-2345"
        );
        // Degenerate scores must not panic.
        let _ = species_name(u64::MAX, usize::MAX, f32::NAN, -1.0, "swimmer");
    }

    #[test]
    fn consider_promotes_once_per_seed_and_persists() {
        let tmp = TempDir::new("bestiary");
        let mut b = Bestiary::load_or_new_in(&tmp.0);
        assert!(b.consider(&record(1, 0.1)).unwrap().is_none());
        assert!(b.entries.is_empty());

        let msg = b.consider(&record(2, 0.9)).unwrap().expect("promoted");
        assert!(msg.contains("high survival score"));
        assert!(b.consider(&record(2, 0.95)).unwrap().is_none(), "dup seed");
        b.consider(&record(3, 0.7)).unwrap().unwrap();
        assert_eq!(b.total_discoveries, 2);
        assert_eq!(b.entries[0].seed, 2);

        let files = fs::read_dir(b.dir()).unwrap().count();
        assert_eq!(files, 3, "2 entries + index.json");

        let back = Bestiary::load_or_new_in(&tmp.0);
        assert_eq!(back.entries.len(), 2);
        assert_eq!(back.status(), "bestiary species=2 rare+=2");
    }
}
