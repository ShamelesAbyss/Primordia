use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::world::{MAX_CHANNELS, MAX_RADIUS, MAX_RULES, MIN_CHANNELS, MIN_RADIUS, MIN_RULES};

/// Default directory (relative to the working directory) for all persistent state.
pub const DEFAULT_SAVE_ROOT: &str = "saves";
const CHRONICLE_FILE: &str = "chronicle.json";
const MAX_RECENT: usize = 128;
const MAX_BEST: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub seed: u64,
    pub saved_at_unix: u64,
    pub reason: String,
    pub tick: u64,
    pub field_w: usize,
    pub field_h: usize,
    pub channels: usize,
    pub rules: usize,
    pub base_rules: usize,
    pub kernel_radius: i32,
    pub mass: f32,
    pub mass_variance_hint: f32,
    pub channel_masses: Vec<f32>,
    pub avg_rule_mu: f32,
    pub avg_rule_sigma: f32,
    pub avg_rule_weight: f32,
    pub positive_rules: usize,
    pub negative_rules: usize,
    pub avg_kernel_taps: f32,
    #[serde(default)]
    pub center_x: f32,
    #[serde(default)]
    pub center_y: f32,
    #[serde(default)]
    pub motion_score: f32,
    #[serde(default)]
    pub entropy_score: f32,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct ChronicleBias {
    pub target_channels: usize,
    pub target_base_rules: usize,
    pub target_radius: i32,
    pub target_mu: f32,
    pub target_sigma: f32,
    pub target_weight: f32,
    pub strength: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chronicle {
    pub version: u32,
    pub created_at_unix: u64,
    pub updated_at_unix: u64,
    pub total_runs_recorded: u64,
    pub recent: Vec<RunRecord>,
    pub best: Vec<RunRecord>,
    pub avg_channels: f32,
    pub avg_rules: f32,
    pub avg_kernel_radius: f32,
    pub avg_mass: f32,
    #[serde(default)]
    pub avg_motion_score: f32,
    #[serde(default)]
    pub avg_entropy_score: f32,
    pub best_score_seen: f32,
    pub last_seed: Option<u64>,
    /// Directory this chronicle persists into. Not serialized.
    #[serde(skip, default = "default_root")]
    pub root: PathBuf,
}

pub(crate) fn default_root() -> PathBuf {
    PathBuf::from(DEFAULT_SAVE_ROOT)
}

impl Chronicle {
    /// Load from (or create in) the default `saves/` directory.
    pub fn load_or_new() -> Self {
        Self::load_or_new_in(Path::new(DEFAULT_SAVE_ROOT))
    }

    /// Load from (or create in) an arbitrary save root.
    pub fn load_or_new_in(root: &Path) -> Self {
        let path = root.join(CHRONICLE_FILE);
        if let Some(mut memory) = read_json_or_quarantine::<Chronicle>(&path) {
            memory.version = 3;
            memory.root = root.to_path_buf();
            return memory;
        }

        let now = unix_now();
        Self {
            version: 3,
            created_at_unix: now,
            updated_at_unix: now,
            total_runs_recorded: 0,
            recent: Vec::new(),
            best: Vec::new(),
            avg_channels: 0.0,
            avg_rules: 0.0,
            avg_kernel_radius: 0.0,
            avg_mass: 0.0,
            avg_motion_score: 0.0,
            avg_entropy_score: 0.0,
            best_score_seen: 0.0,
            last_seed: None,
            root: root.to_path_buf(),
        }
    }

    pub fn path(&self) -> PathBuf {
        self.root.join(CHRONICLE_FILE)
    }

    pub fn suggest_bias(&self) -> Option<ChronicleBias> {
        if self.best.len() < 3 {
            return None;
        }

        let take = self.best.len().min(8);
        let mut score_total = 0.0;
        let mut channels = 0.0;
        let mut base_rules = 0.0;
        let mut radius = 0.0;
        let mut mu = 0.0;
        let mut sigma = 0.0;
        let mut weight = 0.0;

        for record in self.best.iter().take(take) {
            let score = record.score.max(0.05);
            score_total += score;
            channels += record.channels as f32 * score;
            base_rules += record.base_rules as f32 * score;
            radius += record.kernel_radius as f32 * score;
            mu += record.avg_rule_mu * score;
            sigma += record.avg_rule_sigma * score;
            weight += record.avg_rule_weight * score;
        }

        if score_total <= 0.0 {
            return None;
        }

        let strength = (self.total_runs_recorded as f32 / 32.0).clamp(0.08, 0.38);

        Some(ChronicleBias {
            target_channels: (channels / score_total)
                .round()
                .clamp(MIN_CHANNELS as f32, MAX_CHANNELS as f32)
                as usize,
            target_base_rules: (base_rules / score_total)
                .round()
                .clamp(MIN_RULES as f32, MAX_RULES as f32) as usize,
            target_radius: (radius / score_total)
                .round()
                .clamp(MIN_RADIUS as f32, MAX_RADIUS as f32) as i32,
            target_mu: (mu / score_total).clamp(0.12, 0.46),
            target_sigma: (sigma / score_total).clamp(0.022, 0.095),
            target_weight: (weight / score_total).clamp(-0.46, 0.60),
            strength,
        })
    }

    pub fn record(&mut self, mut record: RunRecord) {
        record.saved_at_unix = unix_now();
        self.updated_at_unix = record.saved_at_unix;
        self.total_runs_recorded += 1;
        self.last_seed = Some(record.seed);
        self.best_score_seen = self.best_score_seen.max(record.score);

        let n = self.total_runs_recorded as f32;
        self.avg_channels = rolling_avg(self.avg_channels, record.channels as f32, n);
        self.avg_rules = rolling_avg(self.avg_rules, record.rules as f32, n);
        self.avg_kernel_radius =
            rolling_avg(self.avg_kernel_radius, record.kernel_radius as f32, n);
        self.avg_mass = rolling_avg(self.avg_mass, record.mass, n);
        self.avg_motion_score = rolling_avg(self.avg_motion_score, record.motion_score, n);
        self.avg_entropy_score = rolling_avg(self.avg_entropy_score, record.entropy_score, n);

        self.recent.push(record.clone());
        if self.recent.len() > MAX_RECENT {
            self.recent.remove(0);
        }

        self.best.push(record);
        self.best.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.best.truncate(MAX_BEST);
    }

    pub fn save(&self) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        write_atomic(&self.path(), json.as_bytes())
    }

    pub fn status(&self) -> String {
        let mode = if self.suggest_bias().is_some() {
            "memory-bias active"
        } else {
            "pure-random learning"
        };

        format!(
            "chronicle runs={} best={} best={:.3} motion={:.3} entropy={:.3} {}",
            self.total_runs_recorded,
            self.best.len(),
            self.best_score_seen,
            self.avg_motion_score,
            self.avg_entropy_score,
            mode
        )
    }
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Write `bytes` to `path` atomically: write a sibling temp file, fsync it,
/// then rename it over the destination. A crash mid-write leaves either the
/// old file or the new file, never a truncated one.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    fs::create_dir_all(&parent)?;

    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "data".to_string());
    let tmp = parent.join(format!(
        ".{}.{}.{}.tmp",
        file_name,
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));

    let result = (|| -> Result<()> {
        let mut file = File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Read and parse a JSON file. Returns `None` if it is missing. If it exists
/// but cannot be parsed, it is moved aside to `<name>.corrupt-<unix>` so the
/// next save does not silently destroy the only copy of the user's history.
pub(crate) fn read_json_or_quarantine<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    let data = fs::read_to_string(path).ok()?;
    match serde_json::from_str::<T>(&data) {
        Ok(value) => Some(value),
        Err(_) => {
            let mut aside = path.as_os_str().to_owned();
            aside.push(format!(".corrupt-{}", unix_now()));
            let _ = fs::rename(path, PathBuf::from(aside));
            None
        }
    }
}

fn rolling_avg(old: f32, new: f32, n: f32) -> f32 {
    if n <= 1.0 {
        new
    } else {
        old + (new - old) / n
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Unique, self-cleaning temp directory (avoids a `tempfile` dev-dependency).
    pub(crate) struct TempDir(pub PathBuf);

    impl TempDir {
        pub fn new(tag: &str) -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "primordia-test-{}-{}-{}-{}",
                tag,
                std::process::id(),
                super::unix_now(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub(crate) fn record(seed: u64, score: f32) -> super::RunRecord {
        super::RunRecord {
            seed,
            saved_at_unix: 0,
            reason: "test".into(),
            tick: 100,
            field_w: 48,
            field_h: 32,
            channels: 13,
            rules: 20,
            base_rules: 7,
            kernel_radius: 6,
            mass: 0.1,
            mass_variance_hint: 0.0,
            channel_masses: vec![0.01; 13],
            avg_rule_mu: 0.25,
            avg_rule_sigma: 0.05,
            avg_rule_weight: 0.1,
            positive_rules: 10,
            negative_rules: 10,
            avg_kernel_taps: 30.0,
            center_x: 0.5,
            center_y: 0.5,
            motion_score: 0.0,
            entropy_score: 0.0,
            score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{record, TempDir};
    use super::*;

    #[test]
    fn rolling_avg_is_exact_mean() {
        let mut c = Chronicle::load_or_new_in(&TempDir::new("avg").0);
        let radii = [4, 8, 6, 5, 7];
        for (i, r) in radii.iter().enumerate() {
            let mut rec = record(i as u64, 0.1);
            rec.kernel_radius = *r;
            rec.mass = i as f32;
            c.record(rec);
        }
        assert_eq!(c.total_runs_recorded, 5);
        assert!((c.avg_kernel_radius - 6.0).abs() < 1e-5);
        assert!((c.avg_mass - 2.0).abs() < 1e-5);
        assert!((c.avg_channels - 13.0).abs() < 1e-5);
        assert_eq!(c.last_seed, Some(4));
        assert_eq!(rolling_avg(123.0, 7.0, 1.0), 7.0);
    }

    #[test]
    fn recent_and_best_are_bounded_and_sorted() {
        let mut c = Chronicle::load_or_new_in(&TempDir::new("bounded").0);
        for i in 0..(MAX_RECENT + 20) {
            c.record(record(i as u64, ((i * 37) % 101) as f32 / 100.0));
        }
        assert_eq!(c.recent.len(), MAX_RECENT);
        assert_eq!(c.recent.first().unwrap().seed, 20);
        assert_eq!(c.best.len(), MAX_BEST);
        assert!(c.best.windows(2).all(|w| w[0].score >= w[1].score));
        assert!((c.best_score_seen - 1.0).abs() < 1e-6);
    }

    #[test]
    fn suggest_bias_needs_three_runs_and_stays_in_world_bounds() {
        let mut c = Chronicle::load_or_new_in(&TempDir::new("bias").0);
        assert!(c.suggest_bias().is_none());
        c.record(record(1, 0.5));
        c.record(record(2, 0.5));
        assert!(c.suggest_bias().is_none());
        assert!(c.status().contains("pure-random"));

        // Extreme inputs must be clamped.
        for (i, (channels, radius, mu, sigma, weight)) in [
            (1usize, 1i32, 0.0f32, 0.0f32, -9.0f32),
            (99, 99, 9.0, 9.0, 9.0),
            (13, 6, 0.25, 0.05, 0.1),
        ]
        .into_iter()
        .enumerate()
        {
            let mut rec = record(10 + i as u64, -1.0); // negative score floors at 0.05
            rec.channels = channels;
            rec.base_rules = channels;
            rec.kernel_radius = radius;
            rec.avg_rule_mu = mu;
            rec.avg_rule_sigma = sigma;
            rec.avg_rule_weight = weight;
            c.record(rec);
        }
        let bias = c.suggest_bias().expect("bias after 3+ best runs");
        assert!((MIN_CHANNELS..=MAX_CHANNELS).contains(&bias.target_channels));
        assert!((MIN_RULES..=MAX_RULES).contains(&bias.target_base_rules));
        assert!((MIN_RADIUS..=MAX_RADIUS).contains(&bias.target_radius));
        assert!((0.12..=0.46).contains(&bias.target_mu));
        assert!((0.022..=0.095).contains(&bias.target_sigma));
        assert!((-0.46..=0.60).contains(&bias.target_weight));
        assert!((0.08..=0.38).contains(&bias.strength));
        assert!(c.status().contains("memory-bias active"));
    }

    #[test]
    fn bias_strength_grows_with_experience() {
        let mut c = Chronicle::load_or_new_in(&TempDir::new("strength").0);
        for i in 0..3 {
            c.record(record(i, 0.5));
        }
        let early = c.suggest_bias().unwrap().strength;
        for i in 3..100 {
            c.record(record(i, 0.5));
        }
        let late = c.suggest_bias().unwrap().strength;
        assert!((early - 0.09375).abs() < 1e-6);
        assert!((late - 0.38).abs() < 1e-6);
    }

    #[test]
    fn save_and_reload_round_trip() {
        let tmp = TempDir::new("chron-save");
        let mut c = Chronicle::load_or_new_in(&tmp.0);
        c.record(record(77, 0.4));
        c.save().unwrap();
        assert!(tmp.0.join("chronicle.json").exists());
        let back = Chronicle::load_or_new_in(&tmp.0);
        assert_eq!(back.total_runs_recorded, 1);
        assert_eq!(back.last_seed, Some(77));
        assert_eq!(back.root, tmp.0);
    }

    #[test]
    fn old_chronicle_json_still_loads() {
        let tmp = TempDir::new("chron-old");
        // v2 file: no motion/entropy averages, records without center/motion fields.
        let rec = serde_json::to_value(record(5, 0.3)).unwrap();
        let mut rec = rec.as_object().unwrap().clone();
        for k in ["center_x", "center_y", "motion_score", "entropy_score"] {
            rec.remove(k);
        }
        let old = serde_json::json!({
            "version": 2, "created_at_unix": 1, "updated_at_unix": 2,
            "total_runs_recorded": 1, "recent": [rec], "best": [rec],
            "avg_channels": 4.0, "avg_rules": 8.0, "avg_kernel_radius": 5.0,
            "avg_mass": 0.1, "best_score_seen": 0.3, "last_seed": 5
        });
        fs::write(tmp.0.join("chronicle.json"), old.to_string()).unwrap();
        let c = Chronicle::load_or_new_in(&tmp.0);
        assert_eq!(c.version, 3);
        assert_eq!(c.recent.len(), 1);
        assert_eq!(c.avg_motion_score, 0.0);
    }

    #[test]
    fn write_atomic_replaces_contents_and_leaves_no_temp_files() {
        let tmp = TempDir::new("atomic");
        let path = tmp.0.join("nested/dir/file.json");
        write_atomic(&path, b"first").unwrap();
        write_atomic(&path, b"second").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "second");
        let entries: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries.len(), 1, "{entries:?}");
    }
}
