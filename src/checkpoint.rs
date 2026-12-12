//! A full, versioned CPU replay checkpoint. Distinct from legacy genome
//! snapshots, which are still imported and exported exactly as before.
use crate::genome::{KernelTapGenome, RuleGenome};
use crate::world::{KernelTap, Rule, World, MAX_CHANNELS, MAX_RADIUS, MIN_RADIUS};
use anyhow::{ensure, Context, Result};
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const FORMAT: &str = "primordia-cpu-world";
const VERSION: u32 = 1;
pub const MAX_CELLS: usize = 512 * 288;
const MAX_AXIS: usize = 2048;
const MAX_RULES: usize = 72;
const MAX_TAPS: usize = 289;
const MAX_BYTES: u64 = 48 * 1024 * 1024;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayV1 {
    format: String,
    version: u32,
    seed: u64,
    tick: u64,
    width: usize,
    height: usize,
    channels: usize,
    base_rules: usize,
    radius: i32,
    rng_seed: [u8; 32],
    rng_stream: u64,
    // ChaCha 64-bit block counter × 16 words. Save as decimal text so
    // tools that cannot represent JSON integers above 2^53 do not round it.
    rng_word_pos: String,
    center: [f32; 2],
    motion: f32,
    entropy: f32,
    rules: Vec<RuleGenome>,
    cells: Vec<f32>,
}

impl ReplayV1 {
    fn capture(world: &World) -> Self {
        Self {
            format: FORMAT.to_owned(),
            version: VERSION,
            seed: world.seed,
            tick: world.tick,
            width: world.w,
            height: world.h,
            channels: world.channels,
            base_rules: world.base_rules,
            radius: world.radius,
            rng_seed: world.rng.get_seed(),
            rng_stream: world.rng.get_stream(),
            rng_word_pos: world.rng.get_word_pos().to_string(),
            center: [world.last_center_x, world.last_center_y],
            motion: world.motion_score,
            entropy: world.entropy_score,
            rules: world
                .rules
                .iter()
                .map(|rule| RuleGenome {
                    from: rule.from,
                    to: rule.to,
                    mu: rule.mu,
                    sigma: rule.sigma,
                    weight: rule.weight,
                    taps: rule
                        .taps
                        .iter()
                        .map(|tap| KernelTapGenome {
                            dx: tap.dx,
                            dy: tap.dy,
                            weight: tap.weight,
                        })
                        .collect(),
                })
                .collect(),
            cells: world.cells.clone(),
        }
    }

    fn validate(&self) -> Result<u128> {
        ensure!(self.format == FORMAT, "not a Primordia CPU checkpoint");
        ensure!(
            self.version == VERSION,
            "unsupported Primordia checkpoint version {}",
            self.version
        );
        validate_dimensions(self.width, self.height)?;
        ensure!(self.channels == MAX_CHANNELS, "unexpected channel count");
        ensure!(
            self.cells.len() == self.width * self.height * self.channels,
            "checkpoint field length is invalid"
        );
        let unit = |x: f32| (0.0..=1.0).contains(&x);
        ensure!(
            self.cells.iter().copied().all(unit),
            "checkpoint contains an invalid density"
        );
        ensure!(
            unit(self.motion) && unit(self.entropy),
            "checkpoint has invalid motion/entropy"
        );
        ensure!(
            (0.0..self.width as f32).contains(&self.center[0])
                && (0.0..self.height as f32).contains(&self.center[1]),
            "checkpoint has an invalid motion center"
        );
        ensure!(
            (MIN_RADIUS..=MAX_RADIUS).contains(&self.radius),
            "checkpoint has an invalid radius"
        );
        ensure!(
            !self.rules.is_empty() && self.rules.len() <= MAX_RULES && self.base_rules <= MAX_RULES,
            "checkpoint has an invalid rule count"
        );
        for rule in &self.rules {
            ensure!(
                rule.from < self.channels && rule.to < self.channels,
                "checkpoint has an invalid rule channel"
            );
            ensure!(
                unit(rule.mu)
                    && (0.001..=1.0).contains(&rule.sigma)
                    && (-1.0..=1.0).contains(&rule.weight),
                "checkpoint has an invalid rule parameter"
            );
            ensure!(
                rule.taps.len() <= MAX_TAPS,
                "checkpoint has too many kernel taps"
            );
            for tap in &rule.taps {
                ensure!(
                    tap.dx.unsigned_abs() <= MAX_RADIUS as u32
                        && tap.dy.unsigned_abs() <= MAX_RADIUS as u32
                        && (-1.0..=1.0).contains(&tap.weight),
                    "checkpoint contains an invalid kernel tap"
                );
            }
        }
        let word = self
            .rng_word_pos
            .parse::<u128>()
            .context("invalid RNG word position")?;
        ensure!(word < 1u128 << 68, "RNG word position is out of range");
        Ok(word)
    }

    fn restore(self) -> Result<World> {
        let word = self.validate()?;
        let mut rng = ChaCha12Rng::from_seed(self.rng_seed);
        rng.set_stream(self.rng_stream);
        rng.set_word_pos(word);
        let rules = self
            .rules
            .into_iter()
            .map(|rule| Rule {
                from: rule.from,
                to: rule.to,
                mu: rule.mu,
                sigma: rule.sigma,
                weight: rule.weight,
                taps: rule
                    .taps
                    .into_iter()
                    .map(|tap| KernelTap {
                        dx: tap.dx,
                        dy: tap.dy,
                        weight: tap.weight,
                    })
                    .collect(),
            })
            .collect();
        Ok(World {
            seed: self.seed,
            tick: self.tick,
            w: self.width,
            h: self.height,
            channels: self.channels,
            base_rules: self.base_rules,
            radius: self.radius,
            next: vec![0.0; self.cells.len()],
            cells: self.cells,
            rules,
            rng,
            last_center_x: self.center[0],
            last_center_y: self.center[1],
            motion_score: self.motion,
            entropy_score: self.entropy,
        })
    }
}

fn validate_dimensions(width: usize, height: usize) -> Result<()> {
    ensure!(
        (24..=MAX_AXIS).contains(&width)
            && (12..=MAX_AXIS).contains(&height)
            && width.saturating_mul(height) <= MAX_CELLS,
        "checkpoint dimensions exceed the supported field budget"
    );
    Ok(())
}

/// Load a checkpoint without changing, moving, or deleting the source file.
pub fn load(path: &Path) -> Result<World> {
    let stat =
        fs::metadata(path).with_context(|| format!("inspect checkpoint {}", path.display()))?;
    ensure!(stat.is_file(), "checkpoint is not a regular file");
    let file = File::open(path).with_context(|| format!("open checkpoint {}", path.display()))?;
    ensure!(
        file.metadata()?.is_file(),
        "checkpoint is not a regular file"
    );
    ensure!(
        file.metadata()?.len() <= MAX_BYTES,
        "checkpoint exceeds the read limit"
    );
    let mut data = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() as u64 <= MAX_BYTES,
        "checkpoint exceeds the read limit"
    );
    let candidate: ReplayV1 = serde_json::from_slice(&data).context("decode checkpoint JSON")?;
    candidate.restore()
}

/// Atomically expose a complete, synced checkpoint at a new path. Never
/// replace an existing path. Filesystems without hard links fail explicitly.
pub fn save_new(path: &Path, world: &World) -> Result<()> {
    ensure!(
        path.file_name().is_some(),
        "checkpoint path must name a file"
    );
    validate_dimensions(world.w, world.h)?;
    let candidate = ReplayV1::capture(world);
    candidate.validate()?;
    write_new_json(path, &candidate)
}

/// Shared no-clobber writer for bounded world and observation records.
pub(crate) fn write_new_json(path: &Path, document: &impl Serialize) -> Result<()> {
    ensure!(path.file_name().is_some(), "output path must name a file");
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (pending, mut file) = Pending::new(parent)?;
    {
        let mut buf = BufWriter::new(&mut file);
        serde_json::to_writer(&mut buf, document).context("encode Primordia JSON")?;
        buf.write_all(b"\n")?;
        buf.flush()?;
    }
    file.sync_all()?;
    ensure!(
        file.metadata()?.len() <= MAX_BYTES,
        "checkpoint exceeds the archive limit"
    );
    drop(file);
    fs::hard_link(&pending.0, path).with_context(|| {
        format!(
            "publish new file {} (existing files are never overwritten)",
            path.display()
        )
    })?;
    Ok(())
}

struct Pending(PathBuf);

impl Pending {
    fn new(parent: &Path) -> Result<(Self, File)> {
        for _ in 0..32 {
            let name = format!(
                ".primordia-{}-{}.pending",
                std::process::id(),
                TEMP_ID.fetch_add(1, Ordering::Relaxed)
            );
            let path = parent.join(name);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => return Ok((Self(path), file)),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err).context("create checkpoint beside destination"),
            }
        }
        anyhow::bail!("could not reserve a unique checkpoint staging path")
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chronicle::test_support::TempDir;
    use rand::{rngs::StdRng, RngCore};

    #[test]
    fn chosen_algorithm_matches_locked_stdrng_stream() {
        for seed in [0, 7, 0xc0ffee, u64::MAX] {
            let mut old = StdRng::seed_from_u64(seed);
            let mut stable = ChaCha12Rng::seed_from_u64(seed);
            for _ in 0..1024 {
                assert_eq!(old.next_u32(), stable.next_u32());
            }
        }
    }

    #[test]
    fn exact_cpu_continuation_crosses_reseed_boundary() {
        let tmp = TempDir::new("replay");
        let file = tmp.0.join("world.json");
        let mut uninterrupted = World::from_seed(7, 48, 32, None);
        for _ in 0..12 {
            uninterrupted.step();
        }
        uninterrupted.tick = 2399;
        uninterrupted.rng.set_stream(17);
        save_new(&file, &uninterrupted).unwrap();

        let start_words = uninterrupted.rng.get_word_pos();
        let mut resumed = load(&file).unwrap();
        assert_eq!(resumed.rng.get_word_pos(), uninterrupted.rng.get_word_pos());
        for _ in 0..8 {
            uninterrupted.step();
            resumed.step();
            assert_eq!(resumed.tick, uninterrupted.tick);
            assert!(resumed
                .cells
                .iter()
                .map(|v| v.to_bits())
                .eq(uninterrupted.cells.iter().map(|v| v.to_bits())));
            assert!(
                resumed.rng.get_word_pos() > start_words,
                "reseed must consume RNG state"
            );
            assert_eq!(resumed.rng.get_word_pos(), uninterrupted.rng.get_word_pos());
            assert_eq!(
                resumed.motion_score.to_bits(),
                uninterrupted.motion_score.to_bits()
            );
            assert_eq!(
                resumed.entropy_score.to_bits(),
                uninterrupted.entropy_score.to_bits()
            );
        }
    }

    #[test]
    fn invalid_input_and_existing_destinations_are_preserved() {
        let tmp = TempDir::new("replay-corrupt");
        let file = tmp.0.join("world.json");
        fs::write(&file, b"not JSON").unwrap();
        let world = World::from_seed(3, 24, 12, None);
        assert!(load(&file).is_err());
        assert!(save_new(&file, &world).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"not JSON");
        assert_eq!(fs::read_dir(&tmp.0).unwrap().count(), 1);
        let mut invalid = ReplayV1::capture(&world);
        invalid.width = usize::MAX;
        assert!(invalid.restore().is_err());
        let mut invalid = ReplayV1::capture(&world);
        invalid.rules[0].taps[0].dx = i32::MIN;
        assert!(invalid.restore().is_err());
        let mut invalid = ReplayV1::capture(&world);
        invalid.version = VERSION + 1;
        assert!(invalid.restore().is_err());
    }
}
