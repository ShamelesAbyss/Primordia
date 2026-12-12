use anyhow::Result;
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::chronicle::{
    default_root, read_json_or_quarantine, unix_now, write_atomic, DEFAULT_SAVE_ROOT,
};
use crate::world::{MAX_CHANNELS, MAX_RADIUS, MAX_RULES, MIN_CHANNELS, MIN_RADIUS, MIN_RULES};

const GENOME_SUBDIR: &str = "genomes";
const INDEX_FILE: &str = "index.json";
pub const MAX_GENOMES: usize = 512;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelTapGenome {
    pub dx: i32,
    pub dy: i32,
    pub weight: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleGenome {
    pub from: usize,
    pub to: usize,
    pub mu: f32,
    pub sigma: f32,
    pub weight: f32,
    pub taps: Vec<KernelTapGenome>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenomeSnapshot {
    pub version: u32,
    #[serde(default)]
    pub genome_id: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub co_parent_id: Option<String>,
    #[serde(default)]
    pub generation: u32,
    #[serde(default)]
    pub branch_label: String,
    #[serde(default)]
    pub mutation_strength: f32,

    pub seed: u64,
    pub saved_at_unix: u64,
    pub reason: String,
    pub tick: u64,
    pub field_w: usize,
    pub field_h: usize,
    pub channels: usize,
    pub base_rules: usize,
    pub kernel_radius: i32,
    pub motion_score: f32,
    pub entropy_score: f32,
    pub mass: f32,
    pub rules: Vec<RuleGenome>,

    #[serde(default)]
    pub cells: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenomeIndexEntry {
    pub id: String,
    pub seed: u64,
    pub saved_at_unix: u64,
    pub reason: String,
    pub channels: usize,
    pub rules: usize,
    pub kernel_radius: i32,
    pub motion_score: f32,
    pub entropy_score: f32,
    pub mass: f32,
    #[serde(default)]
    pub has_body_snapshot: bool,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub co_parent_id: Option<String>,
    #[serde(default)]
    pub generation: u32,
    #[serde(default)]
    pub branch_label: String,
    #[serde(default)]
    pub mutation_strength: f32,
    #[serde(default)]
    pub children_count: u32,
    #[serde(default)]
    pub times_loaded: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenomeVault {
    pub version: u32,
    pub created_at_unix: u64,
    pub updated_at_unix: u64,
    pub total_saved: u64,
    pub entries: Vec<GenomeIndexEntry>,
    /// Save root this vault persists into (files live in `<root>/genomes`).
    #[serde(skip, default = "default_root")]
    pub root: PathBuf,
}

impl GenomeVault {
    /// Load from (or create in) the default `saves/` directory.
    pub fn load_or_new() -> Self {
        Self::load_or_new_in(Path::new(DEFAULT_SAVE_ROOT))
    }

    /// Load from (or create in) an arbitrary save root.
    pub fn load_or_new_in(root: &Path) -> Self {
        let index_path = root.join(GENOME_SUBDIR).join(INDEX_FILE);
        if let Some(mut vault) = read_json_or_quarantine::<GenomeVault>(&index_path) {
            vault.version = 5;
            vault.root = root.to_path_buf();
            for entry in &mut vault.entries {
                if entry.branch_label.is_empty() {
                    entry.branch_label = branch_label(entry.seed);
                }
            }
            return vault;
        }

        let now = unix_now();
        Self {
            version: 5,
            created_at_unix: now,
            updated_at_unix: now,
            total_saved: 0,
            entries: Vec::new(),
            root: root.to_path_buf(),
        }
    }

    pub fn dir(&self) -> PathBuf {
        self.root.join(GENOME_SUBDIR)
    }

    pub fn index_path(&self) -> PathBuf {
        self.dir().join(INDEX_FILE)
    }

    fn snapshot_path(&self, id: &str) -> PathBuf {
        self.dir().join(format!("{}.json", sanitize_id(id)))
    }

    pub fn save_snapshot(&mut self, snapshot: &GenomeSnapshot) -> Result<String> {
        let id = if snapshot.genome_id.is_empty() {
            genome_id(
                snapshot.seed,
                snapshot.tick,
                self.total_saved + 1,
                &snapshot.reason,
            )
        } else {
            sanitize_id(&snapshot.genome_id)
        };

        let mut snapshot = snapshot.clone();
        snapshot.version = 5;
        snapshot.genome_id = id.clone();
        snapshot.saved_at_unix = unix_now();

        if snapshot.branch_label.is_empty() {
            snapshot.branch_label = branch_label(snapshot.seed);
        }

        let json = serde_json::to_string_pretty(&snapshot)?;
        write_atomic(&self.snapshot_path(&id), json.as_bytes())?;

        for parent_id in [snapshot.parent_id.as_ref(), snapshot.co_parent_id.as_ref()]
            .into_iter()
            .flatten()
        {
            if let Some(parent) = self.entries.iter_mut().find(|entry| &entry.id == parent_id) {
                parent.children_count = parent.children_count.saturating_add(1);
            }
        }

        if let Some(existing) = self.entries.iter_mut().find(|entry| entry.id == id) {
            existing.saved_at_unix = snapshot.saved_at_unix;
            existing.reason = snapshot.reason.clone();
            existing.channels = snapshot.channels;
            existing.rules = snapshot.rules.len();
            existing.kernel_radius = snapshot.kernel_radius;
            existing.motion_score = snapshot.motion_score;
            existing.entropy_score = snapshot.entropy_score;
            existing.mass = snapshot.mass;
            existing.has_body_snapshot = !snapshot.cells.is_empty();
            existing.parent_id = snapshot.parent_id.clone();
            existing.co_parent_id = snapshot.co_parent_id.clone();
            existing.generation = snapshot.generation;
            existing.branch_label = snapshot.branch_label.clone();
            existing.mutation_strength = snapshot.mutation_strength;
        } else {
            self.entries.push(GenomeIndexEntry {
                id: id.clone(),
                seed: snapshot.seed,
                saved_at_unix: snapshot.saved_at_unix,
                reason: snapshot.reason.clone(),
                channels: snapshot.channels,
                rules: snapshot.rules.len(),
                kernel_radius: snapshot.kernel_radius,
                motion_score: snapshot.motion_score,
                entropy_score: snapshot.entropy_score,
                mass: snapshot.mass,
                has_body_snapshot: !snapshot.cells.is_empty(),
                parent_id: snapshot.parent_id.clone(),
                co_parent_id: snapshot.co_parent_id.clone(),
                generation: snapshot.generation,
                branch_label: snapshot.branch_label.clone(),
                mutation_strength: snapshot.mutation_strength,
                children_count: 0,
                times_loaded: 0,
            });
        }

        self.entries.sort_by(|a, b| {
            score_entry(b)
                .partial_cmp(&score_entry(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Prune the lowest-scoring genomes and delete their body files so the
        // vault directory does not grow without bound.
        if self.entries.len() > MAX_GENOMES {
            let pruned: Vec<GenomeIndexEntry> = self.entries.split_off(MAX_GENOMES);
            for entry in pruned {
                let _ = fs::remove_file(self.snapshot_path(&entry.id));
            }
        }
        self.total_saved += 1;
        self.updated_at_unix = unix_now();
        self.save()?;

        Ok(id)
    }

    pub fn load_random_snapshot(&mut self) -> Result<Option<(String, GenomeSnapshot)>> {
        if self.entries.is_empty() {
            return Ok(None);
        }

        let seed = unix_now() ^ self.total_saved ^ self.entries.len() as u64;
        let mut rng = StdRng::seed_from_u64(seed);
        let index = rng.gen_range(0..self.entries.len());
        self.load_snapshot_by_index(index)
    }

    pub fn load_best_snapshot(&mut self) -> Result<Option<(String, GenomeSnapshot)>> {
        if self.entries.is_empty() {
            return Ok(None);
        }

        self.load_snapshot_by_index(0)
    }

    pub fn mutated_best_snapshot(&mut self) -> Result<Option<(String, GenomeSnapshot)>> {
        let Some((parent_id, parent)) = self.load_best_snapshot()? else {
            return Ok(None);
        };

        let seed =
            unix_now() ^ parent.seed ^ parent.tick ^ self.total_saved ^ 0xA17E_5EED_DA7A_BA5E;

        let mut rng = StdRng::seed_from_u64(seed);
        let strength = rng.gen_range(0.015..0.085);
        let mut child = parent.clone();

        child.version = 5;
        child.genome_id = genome_id(seed, 0, self.total_saved + 1, "mutated_offspring");
        child.parent_id = Some(parent_id.clone());
        child.co_parent_id = None;
        child.generation = parent.generation.saturating_add(1);
        child.branch_label = if parent.branch_label.is_empty() {
            branch_label(parent.seed)
        } else {
            parent.branch_label.clone()
        };
        child.mutation_strength = strength;
        child.seed = seed;
        child.reason = "mutated_offspring".to_string();
        child.tick = 0;
        child.motion_score = 0.0;
        child.entropy_score = 0.0;
        child.mass = 0.0;
        child.saved_at_unix = unix_now();

        mutate_rules(&mut child, &mut rng, strength);

        if rng.gen_bool(0.55) {
            child.cells.clear();
        } else {
            for cell in &mut child.cells {
                let drift = rng.gen_range(-strength..strength) * 0.35;
                *cell = (*cell + drift).clamp(0.0, 1.0);
            }
        }

        Ok(Some((parent_id, child)))
    }

    pub fn mutated_current_snapshot(
        &mut self,
        snapshot: &GenomeSnapshot,
    ) -> Result<GenomeSnapshot> {
        let seed = unix_now()
            ^ snapshot.seed
            ^ snapshot.tick
            ^ self.total_saved
            ^ 0xC0DE_C0DE_A11F_EE17_u64;

        let mut rng = StdRng::seed_from_u64(seed);
        let strength = rng.gen_range(0.012..0.075);
        let mut child = snapshot.clone();

        child.version = 5;
        child.genome_id = genome_id(seed, 0, self.total_saved + 1, "mutated_current");
        child.parent_id = if snapshot.genome_id.is_empty() {
            None
        } else {
            Some(snapshot.genome_id.clone())
        };
        child.co_parent_id = None;
        child.generation = snapshot.generation.saturating_add(1);
        child.branch_label = if snapshot.branch_label.is_empty() {
            branch_label(snapshot.seed)
        } else {
            snapshot.branch_label.clone()
        };
        child.mutation_strength = strength;
        child.seed = seed;
        child.reason = "mutated_current".to_string();
        child.tick = 0;
        child.motion_score = 0.0;
        child.entropy_score = 0.0;
        child.mass = 0.0;
        child.saved_at_unix = unix_now();

        mutate_rules(&mut child, &mut rng, strength);

        child.cells.clear();

        Ok(child)
    }
    pub fn breed_best_two(&mut self) -> Result<Option<(String, String, GenomeSnapshot)>> {
        if self.entries.len() < 2 {
            return Ok(None);
        }

        let Some((id_a, parent_a)) = self.load_snapshot_by_index(0)? else {
            return Ok(None);
        };
        let Some((id_b, parent_b)) = self.load_snapshot_by_index(1)? else {
            return Ok(None);
        };

        let child = breed_snapshots(
            &id_a,
            &parent_a,
            &id_b,
            &parent_b,
            self.total_saved + 1,
            false,
        );
        Ok(Some((id_a, id_b, child)))
    }

    pub fn breed_random_two(&mut self) -> Result<Option<(String, String, GenomeSnapshot)>> {
        if self.entries.len() < 2 {
            return Ok(None);
        }

        let seed = unix_now() ^ self.total_saved ^ 0xBEE5_B1EED;
        let mut rng = StdRng::seed_from_u64(seed);

        let a = rng.gen_range(0..self.entries.len());
        let mut b = rng.gen_range(0..self.entries.len());
        while b == a {
            b = rng.gen_range(0..self.entries.len());
        }

        let Some((id_a, parent_a)) = self.load_snapshot_by_index(a)? else {
            return Ok(None);
        };
        let Some((id_b, parent_b)) = self.load_snapshot_by_index(b)? else {
            return Ok(None);
        };

        let child = breed_snapshots(
            &id_a,
            &parent_a,
            &id_b,
            &parent_b,
            self.total_saved + 1,
            true,
        );
        Ok(Some((id_a, id_b, child)))
    }

    fn load_snapshot_by_index(&mut self, index: usize) -> Result<Option<(String, GenomeSnapshot)>> {
        let Some(entry) = self.entries.get_mut(index) else {
            return Ok(None);
        };

        entry.times_loaded = entry.times_loaded.saturating_add(1);
        let id = entry.id.clone();

        let data = fs::read_to_string(self.snapshot_path(&id))?;
        let mut snapshot = serde_json::from_str::<GenomeSnapshot>(&data)?;
        snapshot.version = snapshot.version.max(5);

        if snapshot.genome_id.is_empty() {
            snapshot.genome_id = id.clone();
        }
        if snapshot.branch_label.is_empty() {
            snapshot.branch_label = branch_label(snapshot.seed);
        }

        self.updated_at_unix = unix_now();
        self.save()?;

        Ok(Some((id, snapshot)))
    }

    pub fn save(&self) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        write_atomic(&self.index_path(), json.as_bytes())
    }

    pub fn status(&self) -> String {
        let body_count = self
            .entries
            .iter()
            .filter(|entry| entry.has_body_snapshot)
            .count();

        let max_generation = self
            .entries
            .iter()
            .map(|entry| entry.generation)
            .max()
            .unwrap_or(0);

        let hybrid_count = self
            .entries
            .iter()
            .filter(|entry| entry.co_parent_id.is_some())
            .count();

        format!(
            "genomes={} bodies={} hybrids={} max_gen={}",
            self.entries.len(),
            body_count,
            hybrid_count,
            max_generation
        )
    }
}

fn breed_snapshots(
    id_a: &str,
    parent_a: &GenomeSnapshot,
    id_b: &str,
    parent_b: &GenomeSnapshot,
    count: u64,
    random_pair: bool,
) -> GenomeSnapshot {
    let seed = unix_now()
        ^ parent_a.seed.rotate_left(13)
        ^ parent_b.seed.rotate_right(7)
        ^ count
        ^ if random_pair {
            0xBADC_0FFEE
        } else {
            0xE117_EC7E
        };

    let mut rng = StdRng::seed_from_u64(seed);
    let strength = rng.gen_range(0.018..0.095);

    // Bounds follow the live world so hybrids are not silently squashed into
    // a smaller channel space than their parents (the world runs 13 channels).
    let channels = parent_a
        .channels
        .max(parent_b.channels)
        .clamp(MIN_CHANNELS, MAX_CHANNELS);
    let base_rules = ((parent_a.base_rules + parent_b.base_rules) / 2).clamp(MIN_RULES, MAX_RULES);
    let kernel_radius =
        ((parent_a.kernel_radius + parent_b.kernel_radius) / 2).clamp(MIN_RADIUS, MAX_RADIUS);

    let mut rules = Vec::new();
    // Each world has `base_rules + channels` rules (one self-rule per channel).
    let max_rules = parent_a
        .rules
        .len()
        .max(parent_b.rules.len())
        .clamp(MIN_RULES, MAX_RULES + MAX_CHANNELS);

    for i in 0..max_rules {
        let source = match (parent_a.rules.get(i), parent_b.rules.get(i)) {
            (Some(a), Some(b)) => {
                if rng.gen_bool(0.45) {
                    blend_rule(a, b, channels, &mut rng, strength)
                } else if rng.gen_bool(0.5) {
                    clone_rule_for_channels(a, channels)
                } else {
                    clone_rule_for_channels(b, channels)
                }
            }
            (Some(a), None) => clone_rule_for_channels(a, channels),
            (None, Some(b)) => clone_rule_for_channels(b, channels),
            (None, None) => continue,
        };

        rules.push(source);
    }

    if rules.is_empty() {
        rules.extend(
            parent_a
                .rules
                .iter()
                .map(|rule| clone_rule_for_channels(rule, channels)),
        );
    }

    let branch_label = hybrid_branch_label(parent_a, parent_b);
    let generation = parent_a
        .generation
        .max(parent_b.generation)
        .saturating_add(1);

    let mut child = GenomeSnapshot {
        version: 5,
        genome_id: genome_id(
            seed,
            0,
            count,
            if random_pair {
                "random_hybrid"
            } else {
                "elite_hybrid"
            },
        ),
        parent_id: Some(id_a.to_string()),
        co_parent_id: Some(id_b.to_string()),
        generation,
        branch_label,
        mutation_strength: strength,
        seed,
        saved_at_unix: unix_now(),
        reason: if random_pair {
            "random_hybrid".to_string()
        } else {
            "elite_hybrid".to_string()
        },
        tick: 0,
        field_w: parent_a.field_w.max(parent_b.field_w),
        field_h: parent_a.field_h.max(parent_b.field_h),
        channels,
        base_rules,
        kernel_radius,
        motion_score: 0.0,
        entropy_score: 0.0,
        mass: 0.0,
        rules,
        cells: Vec::new(),
    };

    mutate_rules(&mut child, &mut rng, strength * 0.75);
    child
}

fn blend_rule(
    a: &RuleGenome,
    b: &RuleGenome,
    channels: usize,
    rng: &mut StdRng,
    strength: f32,
) -> RuleGenome {
    let mut taps = if rng.gen_bool(0.5) {
        a.taps.clone()
    } else {
        b.taps.clone()
    };

    if !a.taps.is_empty() && !b.taps.is_empty() && rng.gen_bool(0.35) {
        taps.clear();
        let max_len = a.taps.len().max(b.taps.len()).min(96);
        for i in 0..max_len {
            match (a.taps.get(i), b.taps.get(i)) {
                (Some(ta), Some(tb)) => {
                    taps.push(KernelTapGenome {
                        dx: if rng.gen_bool(0.5) { ta.dx } else { tb.dx },
                        dy: if rng.gen_bool(0.5) { ta.dy } else { tb.dy },
                        weight: blend_f32(ta.weight, tb.weight, rng.gen_range(0.35..0.65)),
                    });
                }
                (Some(ta), None) => taps.push(ta.clone()),
                (None, Some(tb)) => taps.push(tb.clone()),
                (None, None) => {}
            }
        }
    }

    for tap in &mut taps {
        if rng.gen_bool(0.20) {
            tap.weight += rng.gen_range(-strength..strength) * 0.12;
        }
    }
    normalize_taps(&mut taps);

    RuleGenome {
        from: if rng.gen_bool(0.5) { a.from } else { b.from }.min(channels - 1),
        to: if rng.gen_bool(0.5) { a.to } else { b.to }.min(channels - 1),
        mu: blend_f32(a.mu, b.mu, rng.gen_range(0.35..0.65)).clamp(0.08, 0.55),
        sigma: blend_f32(a.sigma, b.sigma, rng.gen_range(0.35..0.65)).clamp(0.012, 0.140),
        weight: blend_f32(a.weight, b.weight, rng.gen_range(0.35..0.65)).clamp(-0.85, 0.85),
        taps,
    }
}

fn clone_rule_for_channels(rule: &RuleGenome, channels: usize) -> RuleGenome {
    let mut cloned = rule.clone();
    cloned.from = cloned.from.min(channels - 1);
    cloned.to = cloned.to.min(channels - 1);
    cloned
}

fn mutate_rules(snapshot: &mut GenomeSnapshot, rng: &mut StdRng, strength: f32) {
    for rule in &mut snapshot.rules {
        rule.mu = (rule.mu + rng.gen_range(-strength..strength)).clamp(0.08, 0.55);
        rule.sigma = (rule.sigma + rng.gen_range(-strength..strength) * 0.35).clamp(0.012, 0.140);
        rule.weight = (rule.weight + rng.gen_range(-strength..strength) * 2.0).clamp(-0.85, 0.85);

        for tap in &mut rule.taps {
            if rng.gen_bool(0.18) {
                tap.weight += rng.gen_range(-strength..strength) * 0.15;
            }
        }

        normalize_taps(&mut rule.taps);
    }

    if rng.gen_bool((strength * 1.6).clamp(0.02, 0.18) as f64) && snapshot.rules.len() > 2 {
        let remove_at = rng.gen_range(0..snapshot.rules.len());
        snapshot.rules.remove(remove_at);
    }

    if rng.gen_bool((strength * 1.9).clamp(0.02, 0.22) as f64) && !snapshot.rules.is_empty() {
        let template = snapshot.rules[rng.gen_range(0..snapshot.rules.len())].clone();

        let mut new_rule = template;
        let channels = snapshot.channels.max(1);
        new_rule.from = rng.gen_range(0..channels);
        new_rule.to = rng.gen_range(0..channels);
        new_rule.mu = (new_rule.mu + rng.gen_range(-strength..strength)).clamp(0.08, 0.55);
        new_rule.sigma =
            (new_rule.sigma + rng.gen_range(-strength..strength) * 0.35).clamp(0.012, 0.140);
        new_rule.weight =
            (new_rule.weight + rng.gen_range(-strength..strength) * 2.0).clamp(-0.85, 0.85);

        snapshot.rules.push(new_rule);
    }
}

/// Normalize the signed kernel by its L1 norm, matching generated world rules.
/// Invalid coefficients become zero; a nonempty all-zero kernel gets a
/// uniform positive fallback. Accumulate in f64 to avoid f32 overflow.
pub(crate) fn normalize_taps(taps: &mut [KernelTapGenome]) {
    if taps.is_empty() {
        return;
    }
    for tap in taps.iter_mut() {
        if !tap.weight.is_finite() {
            tap.weight = 0.0;
        }
    }
    let total: f64 = taps.iter().map(|tap| f64::from(tap.weight).abs()).sum();
    if total == 0.0 {
        let uniform = 1.0 / taps.len() as f32;
        for tap in taps {
            tap.weight = uniform;
        }
        return;
    }
    for tap in taps {
        tap.weight = (f64::from(tap.weight) / total) as f32;
    }
}

/// Make an id safe to use as a file name (no path separators or `..`).
fn sanitize_id(id: &str) -> String {
    let clean: String = id
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '-'
            }
        })
        .collect();
    if clean.is_empty() {
        "genome".to_string()
    } else {
        clean
    }
}

fn score_entry(entry: &GenomeIndexEntry) -> f32 {
    let performance = entry.motion_score * 0.38 + entry.entropy_score * 0.34 + entry.mass * 0.18;
    let lineage = entry.generation as f32 * 0.003;
    let hybrid_bonus = if entry.co_parent_id.is_some() {
        0.018
    } else {
        0.0
    };
    let body_bonus = if entry.has_body_snapshot { 0.006 } else { 0.0 };
    let overuse_penalty = entry.times_loaded as f32 * 0.004 + entry.children_count as f32 * 0.002;

    performance + lineage + hybrid_bonus + body_bonus - overuse_penalty
}
fn blend_f32(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

fn branch_label(seed: u64) -> String {
    let names = [
        "Abyss", "Tide", "Bloom", "Orbium", "Manta", "Reef", "Halo", "Vesper", "Nautilus",
        "Drifter", "Pulse", "Medusa", "Prism", "Ghost", "Lantern", "Nova",
    ];

    names[(seed as usize) % names.len()].to_string()
}

fn hybrid_branch_label(a: &GenomeSnapshot, b: &GenomeSnapshot) -> String {
    let left = if a.branch_label.is_empty() {
        branch_label(a.seed)
    } else {
        a.branch_label.clone()
    };

    let right = if b.branch_label.is_empty() {
        branch_label(b.seed)
    } else {
        b.branch_label.clone()
    };

    if left == right {
        format!("{} Hybrid", left)
    } else {
        format!("{}-{} Hybrid", left, right)
    }
}

fn genome_id(seed: u64, tick: u64, count: u64, reason: &str) -> String {
    let clean_reason = reason
        .to_lowercase()
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");

    format!(
        "genome-{}-{:03}-{:x}-t{}",
        clean_reason,
        count,
        seed & 0xffff,
        tick
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chronicle::test_support::TempDir;

    fn taps(weights: &[f32]) -> Vec<KernelTapGenome> {
        weights
            .iter()
            .enumerate()
            .map(|(i, &weight)| KernelTapGenome {
                dx: i as i32 - 1,
                dy: 1 - i as i32,
                weight,
            })
            .collect()
    }

    fn sample_snapshot(seed: u64, channels: usize, motion: f32) -> GenomeSnapshot {
        let rules = (0..(channels + 6))
            .map(|i| RuleGenome {
                from: i % channels,
                to: (i * 7 + 3) % channels,
                mu: 0.12 + 0.02 * (i % 10) as f32,
                sigma: 0.02 + 0.005 * (i % 5) as f32,
                weight: if i % 2 == 0 { 0.4 } else { -0.3 },
                taps: taps(&[0.2, 0.3, 0.5]),
            })
            .collect::<Vec<_>>();
        GenomeSnapshot {
            version: 5,
            genome_id: String::new(),
            parent_id: None,
            co_parent_id: None,
            generation: 0,
            branch_label: String::new(),
            mutation_strength: 0.0,
            seed,
            saved_at_unix: 0,
            reason: "test".into(),
            tick: 42,
            field_w: 48,
            field_h: 32,
            channels,
            base_rules: 6,
            kernel_radius: 5,
            motion_score: motion,
            entropy_score: 0.3,
            mass: 0.1,
            rules,
            cells: vec![0.25; 4 * 4 * channels],
        }
    }

    fn assert_valid(g: &GenomeSnapshot) {
        assert!(g.channels >= 1);
        assert!(!g.rules.is_empty(), "genome has no rules");
        for (i, r) in g.rules.iter().enumerate() {
            assert!(
                r.from < g.channels,
                "rule {i}: from {} >= {}",
                r.from,
                g.channels
            );
            assert!(r.to < g.channels, "rule {i}: to {} >= {}", r.to, g.channels);
            assert!(
                r.mu.is_finite() && (0.08..=0.55).contains(&r.mu),
                "mu {}",
                r.mu
            );
            assert!(
                r.sigma.is_finite() && (0.012..=0.140).contains(&r.sigma),
                "sigma {}",
                r.sigma
            );
            assert!(
                r.weight.is_finite() && (-0.85..=0.85).contains(&r.weight),
                "weight {}",
                r.weight
            );
            if !r.taps.is_empty() {
                let norm: f32 = r.taps.iter().map(|t| t.weight.abs()).sum();
                assert!((norm - 1.0).abs() < 1e-4, "rule {i}: tap L1 norm {norm}");
                assert!(r.taps.iter().all(|t| t.weight.is_finite()));
            }
        }
        assert!(g
            .cells
            .iter()
            .all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
    }

    #[test]
    fn snapshot_serde_round_trip() {
        let mut snap = sample_snapshot(0xABCD, 13, 0.05);
        snap.genome_id = "genome-x".into();
        snap.parent_id = Some("p".into());
        snap.co_parent_id = Some("q".into());
        snap.generation = 7;
        let json = serde_json::to_string(&snap).unwrap();
        let back: GenomeSnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(serde_json::to_string(&back).unwrap(), json);
        assert_eq!(back.generation, 7);
        assert_eq!(back.co_parent_id.as_deref(), Some("q"));
    }

    #[test]
    fn old_snapshot_json_without_default_fields_still_loads() {
        // A v3-era snapshot: no lineage fields, no cells.
        let old = r#"{
            "version": 3, "seed": 99, "saved_at_unix": 1, "reason": "auto",
            "tick": 10, "field_w": 132, "field_h": 72, "channels": 4,
            "base_rules": 6, "kernel_radius": 5, "motion_score": 0.1,
            "entropy_score": 0.2, "mass": 0.3,
            "rules": [{"from": 0, "to": 1, "mu": 0.2, "sigma": 0.05,
                       "weight": 0.3, "taps": [{"dx": 1, "dy": 0, "weight": 1.0}]}]
        }"#;
        let snap: GenomeSnapshot = serde_json::from_str(old).unwrap();
        assert_eq!(snap.genome_id, "");
        assert_eq!(snap.parent_id, None);
        assert_eq!(snap.generation, 0);
        assert!(snap.cells.is_empty());

        let old_index = r#"{
            "version": 2, "created_at_unix": 1, "updated_at_unix": 2, "total_saved": 1,
            "entries": [{"id": "g1", "seed": 5, "saved_at_unix": 1, "reason": "auto",
                         "channels": 4, "rules": 6, "kernel_radius": 5,
                         "motion_score": 0.1, "entropy_score": 0.2, "mass": 0.3}]
        }"#;
        let tmp = TempDir::new("old-index");
        fs::create_dir_all(tmp.0.join("genomes")).unwrap();
        fs::write(tmp.0.join("genomes/index.json"), old_index).unwrap();
        let vault = GenomeVault::load_or_new_in(&tmp.0);
        assert_eq!(vault.version, 5);
        assert_eq!(vault.entries.len(), 1);
        assert_eq!(vault.entries[0].branch_label, branch_label(5));
        assert!(!vault.entries[0].has_body_snapshot);
    }

    #[test]
    fn normalize_taps_preserves_sign_and_handles_invalid_values() {
        for (input, expected) in [
            ([1.0, -3.0, 0.0], [0.25, -0.75, 0.0]),
            ([-1.0, -3.0, f32::NAN], [-0.25, -0.75, 0.0]),
            ([f32::MAX, -f32::MAX, f32::INFINITY], [0.5, -0.5, 0.0]),
            ([0.0, f32::NAN, f32::INFINITY], [1.0 / 3.0; 3]),
            ([0.0, f32::MIN_POSITIVE, 0.0], [0.0, 1.0, 0.0]),
        ] {
            let mut kernel = taps(&input);
            normalize_taps(&mut kernel);
            let weights: Vec<_> = kernel.iter().map(|tap| tap.weight).collect();
            assert_eq!(weights, expected, "{input:?}");
        }

        let mut empty = Vec::new();
        normalize_taps(&mut empty);
        assert!(empty.is_empty());
    }

    #[test]
    fn mutation_and_breeding_retain_inhibitory_taps() {
        for seed in 0..64 {
            let mut a = sample_snapshot(seed, 13, 0.1);
            let mut b = sample_snapshot(seed + 1, 13, 0.2);
            for rule in &mut a.rules {
                rule.taps = taps(&[0.25, -0.55, 0.2]);
            }
            for rule in &mut b.rules {
                rule.taps = taps(&[0.2, -0.5, 0.3]);
            }

            let child = breed_snapshots("signed-a", &a, "signed-b", &b, seed, true);
            let mut rng = StdRng::seed_from_u64(seed);
            mutate_rules(&mut a, &mut rng, 0.085);
            for descendant in [&a, &child] {
                assert_valid(descendant);
                assert!(
                    descendant.rules.iter().all(|rule| {
                        rule.taps.iter().any(|tap| tap.weight < 0.0)
                            && rule.taps.iter().any(|tap| tap.weight > 0.0)
                    }),
                    "seed {seed} lost signed kernel structure"
                );
            }
        }
    }

    #[test]
    fn mutate_rules_keeps_genome_valid() {
        for seed in 0..200u64 {
            let mut g = sample_snapshot(seed, 13, 0.0);
            let mut rng = StdRng::seed_from_u64(seed);
            for _ in 0..5 {
                mutate_rules(&mut g, &mut rng, 0.085);
            }
            assert_valid(&g);
        }
    }

    #[test]
    fn mutate_rules_survives_zero_channels() {
        let mut g = sample_snapshot(1, 3, 0.0);
        g.channels = 0;
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..50 {
            mutate_rules(&mut g, &mut rng, 0.2);
        }
    }

    #[test]
    fn mutated_current_sets_lineage() {
        let tmp = TempDir::new("mut-current");
        let mut vault = GenomeVault::load_or_new_in(&tmp.0);
        let mut parent = sample_snapshot(11, 13, 0.1);
        parent.genome_id = "genome-parent".into();
        parent.generation = 3;
        let child = vault.mutated_current_snapshot(&parent).unwrap();
        assert_eq!(child.parent_id.as_deref(), Some("genome-parent"));
        assert_eq!(child.co_parent_id, None);
        assert_eq!(child.generation, 4);
        assert_eq!(child.tick, 0);
        assert!(child.cells.is_empty());
        assert_ne!(child.genome_id, parent.genome_id);
        assert_valid(&child);
    }

    #[test]
    fn breeding_preserves_world_channel_space_and_lineage() {
        for i in 0..50u64 {
            let mut a = sample_snapshot(100 + i, 13, 0.1);
            let mut b = sample_snapshot(200 + i, 13, 0.2);
            a.generation = 2;
            b.generation = 5;
            let child = breed_snapshots("ga", &a, "gb", &b, i, i % 2 == 0);
            assert_eq!(child.parent_id.as_deref(), Some("ga"));
            assert_eq!(child.co_parent_id.as_deref(), Some("gb"));
            assert_eq!(child.generation, 6);
            assert!(child.branch_label.ends_with("Hybrid"));
            // Regression: breeding used to clamp to 3..=6 channels, collapsing
            // a 13-channel world's rules onto channels 0..=5.
            assert_eq!(child.channels, 13);
            assert!(child.rules.iter().any(|r| r.from > 5 || r.to > 5));
            assert_valid(&child);
        }
    }

    #[test]
    fn vault_save_load_best_and_breed() {
        let tmp = TempDir::new("vault");
        let mut vault = GenomeVault::load_or_new_in(&tmp.0);
        assert!(vault.load_best_snapshot().unwrap().is_none());
        assert!(vault.breed_best_two().unwrap().is_none());

        let mut ids = Vec::new();
        for (seed, motion) in [(1u64, 0.1f32), (2, 0.9), (3, 0.4)] {
            ids.push(
                vault
                    .save_snapshot(&sample_snapshot(seed, 13, motion))
                    .unwrap(),
            );
        }
        assert!(tmp.0.join("genomes/index.json").exists());
        // No temp files left behind by atomic writes.
        let leftovers = fs::read_dir(tmp.0.join("genomes"))
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".tmp")
            })
            .count();
        assert_eq!(leftovers, 0);

        let (best_id, best) = vault.load_best_snapshot().unwrap().unwrap();
        assert_eq!(best_id, ids[1]);
        assert_eq!(best.seed, 2);
        assert_eq!(best.genome_id, ids[1]);

        // Reload from disk: same entries, same order.
        let reloaded = GenomeVault::load_or_new_in(&tmp.0);
        assert_eq!(reloaded.entries.len(), 3);
        assert_eq!(reloaded.entries[0].id, ids[1]);
        assert_eq!(reloaded.root, tmp.0);

        let (a, b, child) = vault.breed_best_two().unwrap().unwrap();
        assert_ne!(a, b);
        assert_eq!(child.parent_id.as_deref(), Some(a.as_str()));
        assert_eq!(child.co_parent_id.as_deref(), Some(b.as_str()));
        assert_valid(&child);

        let (_, mutant) = vault.mutated_best_snapshot().unwrap().unwrap();
        assert!(mutant.parent_id.is_some());
        assert_valid(&mutant);

        // Saving a child bumps the parents' children_count.
        let child_id = vault.save_snapshot(&child).unwrap();
        assert!(vault.entries.iter().any(|e| e.id == child_id));
        let parent = vault.entries.iter().find(|e| e.id == a).unwrap();
        assert_eq!(parent.children_count, 1);
    }

    #[test]
    fn vault_prune_respects_max_and_deletes_files() {
        let tmp = TempDir::new("prune");
        let mut vault = GenomeVault::load_or_new_in(&tmp.0);
        let mut snap = sample_snapshot(1, 3, 0.0);
        snap.cells.clear(); // keep files tiny
        snap.rules.truncate(2);

        // Seed one real entry, then fill the vault to capacity cheaply.
        snap.seed = 0;
        snap.motion_score = 0.0;
        let first = vault.save_snapshot(&snap).unwrap();
        let template = vault.entries[0].clone();
        fs::create_dir_all(vault.dir()).unwrap();
        for i in 1..MAX_GENOMES {
            let mut e = template.clone();
            e.id = format!("genome-filler-{i}");
            e.seed = i as u64;
            e.motion_score = 0.5 + i as f32 * 0.001;
            fs::write(vault.snapshot_path(&e.id), "{}").unwrap();
            vault.entries.push(e);
        }
        assert_eq!(vault.entries.len(), MAX_GENOMES);

        // Each further save must evict exactly the lowest-scoring genome.
        for i in 0..4 {
            snap.seed = 10_000 + i;
            snap.motion_score = 0.9;
            vault.save_snapshot(&snap).unwrap();
            assert_eq!(vault.entries.len(), MAX_GENOMES);
        }
        assert!(vault.entries.iter().all(|e| e.id != first), "worst kept");
        assert!(!vault.snapshot_path(&first).exists(), "pruned file kept");
        let files = fs::read_dir(vault.dir())
            .unwrap()
            .filter(|e| e.as_ref().unwrap().file_name() != "index.json")
            .count();
        assert_eq!(files, MAX_GENOMES, "pruned genome files should be deleted");
        assert!(vault
            .entries
            .windows(2)
            .all(|w| score_entry(&w[0]) >= score_entry(&w[1])));
        assert_eq!(
            GenomeVault::load_or_new_in(&tmp.0).entries.len(),
            MAX_GENOMES
        );
    }

    #[test]
    fn corrupt_index_is_quarantined_not_lost() {
        let tmp = TempDir::new("corrupt");
        fs::create_dir_all(tmp.0.join("genomes")).unwrap();
        fs::write(tmp.0.join("genomes/index.json"), "{ not json").unwrap();
        let vault = GenomeVault::load_or_new_in(&tmp.0);
        assert!(vault.entries.is_empty());
        let quarantined = fs::read_dir(tmp.0.join("genomes")).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".corrupt-")
        });
        assert!(quarantined);
    }

    #[test]
    fn hostile_genome_id_cannot_escape_vault_dir() {
        let tmp = TempDir::new("escape");
        let mut vault = GenomeVault::load_or_new_in(&tmp.0);
        let mut snap = sample_snapshot(1, 3, 0.0);
        snap.genome_id = "../../evil".into();
        let id = vault.save_snapshot(&snap).unwrap();
        assert!(!id.contains('/') && !id.contains(".."));
        assert!(vault.dir().join(format!("{id}.json")).exists());
    }

    #[test]
    fn ids_and_labels_are_deterministic() {
        assert_eq!(
            genome_id(0x1234_5678, 9, 3, "Manual Save!"),
            "genome-manual-save-003-5678-t9"
        );
        assert_eq!(branch_label(3), "Orbium");
        assert_eq!(branch_label(3 + 16), "Orbium");
        let a = sample_snapshot(3, 3, 0.0);
        let b = sample_snapshot(4, 3, 0.0);
        assert_eq!(hybrid_branch_label(&a, &b), "Orbium-Manta Hybrid");
        assert_eq!(hybrid_branch_label(&a, &a), "Orbium Hybrid");
    }

    #[test]
    fn score_entry_rewards_performance_and_penalizes_overuse() {
        let mut e = GenomeIndexEntry {
            id: "x".into(),
            seed: 0,
            saved_at_unix: 0,
            reason: String::new(),
            channels: 13,
            rules: 4,
            kernel_radius: 5,
            motion_score: 0.5,
            entropy_score: 0.5,
            mass: 0.5,
            has_body_snapshot: false,
            parent_id: None,
            co_parent_id: None,
            generation: 0,
            branch_label: String::new(),
            mutation_strength: 0.0,
            children_count: 0,
            times_loaded: 0,
        };
        let base = score_entry(&e);
        assert!((base - 0.45).abs() < 1e-5);
        e.times_loaded = 10;
        assert!(score_entry(&e) < base);
    }
}
