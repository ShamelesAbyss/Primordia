//! The Naturalist: a persistent Field Guide of species discovered across all
//! universes.
//!
//! Pipeline per [`FieldGuide::observe`] call:
//!
//! 1. Every organism in the [`CensusFrame`] gets a [`Track`] accumulating its
//!    behaviour (speed, turning, pulsation, fissions).
//! 2. Once a track has `min_observations` observations the organism becomes
//!    a **specimen**: its [`Fingerprint`] (morphology + behaviour + radial
//!    mass profile sampled from the field) is classified.
//! 3. **Species** are found by online *leader clustering*: the specimen joins
//!    the nearest species if its morphospace distance is within
//!    `species_threshold`, updating that species' running mean with step
//!    `1/min(n, mean_window)`; otherwise it founds a new species whose
//!    holotype is this specimen. Leader clustering is single-pass, O(S) per
//!    specimen and order-dependent but stable: a recurring morphotype always
//!    lands on the same leader.
//! 4. **Taxonomy**: new species are attached to the nearest genus whose type
//!    fingerprint is within `genus_threshold` (else a new genus), and new
//!    genera to the nearest family within `family_threshold`. Thresholds grow
//!    geometrically, giving a three-level hierarchy.
//! 5. A newly founded species yields a [`Discovery`] ("first contact") with
//!    its procedural binomial, common name, description and a portrait.
//!
//! The catalogue persists as JSON (atomic tmp + rename) and can be exported
//! to a Markdown field guide.

pub mod fingerprint;
pub mod names;
pub mod portrait;

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::census::{CensusEvent, CensusFrame};
use crate::world::World;

pub use fingerprint::{radial_profile, Fingerprint, Track, FEATURE_DIM, RADIAL_BINS};
pub use portrait::{Portrait, PortraitCell, PORTRAIT_MAX_H, PORTRAIT_MAX_W};

/// Default catalogue location.
pub const DEFAULT_PATH: &str = "saves/field_guide.json";
/// Default Markdown export location.
pub const DEFAULT_MARKDOWN_PATH: &str = "saves/FIELD_GUIDE.md";

/// Tunables for classification and persistence.
#[derive(Clone, Debug, PartialEq)]
pub struct NaturalistConfig {
    /// Observations required before an organism is classified.
    pub min_observations: u32,
    /// Organisms smaller than this (cells) are never classified: their
    /// shape and kinematics are dominated by lattice noise.
    pub min_specimen_area: usize,
    /// Max morphospace distance to join an existing species.
    pub species_threshold: f32,
    /// Max distance between type fingerprints to share a genus.
    pub genus_threshold: f32,
    /// Max distance between genus types to share a family.
    pub family_threshold: f32,
    /// Catalogue bound; the least-sighted, least-recent species are evicted.
    pub max_species: usize,
    /// Cap on `n` in the running-mean step `1/n`, so species can drift slowly.
    pub mean_window: u64,
    /// Maximum universes remembered per species.
    pub max_universes: usize,
}

impl Default for NaturalistConfig {
    fn default() -> Self {
        Self {
            min_observations: 4,
            min_specimen_area: 8,
            species_threshold: 2.0,
            genus_threshold: 4.0,
            family_threshold: 7.0,
            max_species: 500,
            mean_window: 50,
            max_universes: 16,
        }
    }
}

/// Where and when something was seen.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sighting {
    pub universe: String,
    pub tick: u64,
}

/// Rarity tier, from the species' share of all sightings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Rarity {
    /// ≥ 10 % of sightings.
    Common,
    /// ≥ 3 %.
    Uncommon,
    /// ≥ 1 %.
    Rare,
    /// < 1 % (the share uses `max(total, 20)` as denominator, so early
    /// catalogues are not flooded with legendaries).
    Legendary,
}

impl Rarity {
    pub fn from_share(sightings: u64, total: u64) -> Self {
        let share = sightings as f64 / total.max(20) as f64;
        if share >= 0.10 {
            Rarity::Common
        } else if share >= 0.03 {
            Rarity::Uncommon
        } else if share >= 0.01 {
            Rarity::Rare
        } else {
            Rarity::Legendary
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Rarity::Common => "Common",
            Rarity::Uncommon => "Uncommon",
            Rarity::Rare => "Rare",
            Rarity::Legendary => "Legendary",
        }
    }
}

/// A catalogued species.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Species {
    pub id: u64,
    pub genus_id: u64,
    /// Full binomial, e.g. "Cyclodermis fractus".
    pub name: String,
    pub epithet: String,
    pub common_name: String,
    pub description: String,
    /// Founding specimen's fingerprint (the leader).
    pub holotype: Fingerprint,
    /// Running mean over sightings.
    pub mean: Fingerprint,
    pub sightings: u64,
    pub first_seen: Sighting,
    pub last_seen: Sighting,
    pub universes: Vec<String>,
    pub portrait: Portrait,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Genus {
    pub id: u64,
    pub family_id: u64,
    pub name: String,
    pub holotype: Fingerprint,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Family {
    pub id: u64,
    pub name: String,
    pub holotype: Fingerprint,
}

/// A first-contact event, ready for the status bar.
#[derive(Clone, Debug, PartialEq)]
pub struct Discovery {
    pub species_id: u64,
    pub binomial: String,
    pub common_name: String,
    pub description: String,
    pub universe: String,
    pub tick: u64,
    /// Census id of the specimen.
    pub organism_id: u64,
    pub new_genus: bool,
    pub new_family: bool,
    /// One-line human-readable announcement.
    pub text: String,
}

/// The persistent catalogue plus transient per-organism tracking state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldGuide {
    pub version: u32,
    pub species: Vec<Species>,
    pub genera: Vec<Genus>,
    pub families: Vec<Family>,
    pub total_sightings: u64,
    next_id: u64,
    #[serde(skip)]
    pub config: NaturalistConfig,
    #[serde(skip)]
    tracks: HashMap<u64, Track>,
    #[serde(skip)]
    universe: String,
    #[serde(skip)]
    last_tick: u64,
}

impl Default for FieldGuide {
    fn default() -> Self {
        Self::new(NaturalistConfig::default())
    }
}

/// Write `bytes` to `path` atomically: write a sibling temp file, then rename.
fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir)?;
        }
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)
}

impl FieldGuide {
    pub fn new(config: NaturalistConfig) -> Self {
        Self {
            version: 1,
            species: Vec::new(),
            genera: Vec::new(),
            families: Vec::new(),
            total_sightings: 0,
            next_id: 1,
            config,
            tracks: HashMap::new(),
            universe: String::new(),
            last_tick: 0,
        }
    }

    /// Load a catalogue from JSON.
    pub fn load(path: impl AsRef<Path>, config: NaturalistConfig) -> io::Result<Self> {
        let data = fs::read_to_string(path)?;
        let mut guide: FieldGuide = serde_json::from_str(&data)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        guide.config = config;
        Ok(guide)
    }

    /// Load from `path` if it exists and parses, else start empty.
    pub fn load_or_new(path: impl AsRef<Path>, config: NaturalistConfig) -> Self {
        Self::load(path, config.clone()).unwrap_or_else(|_| Self::new(config))
    }

    /// Persist to `path` atomically.
    pub fn save_to(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        atomic_write(path.as_ref(), json.as_bytes())
    }

    /// Persist to [`DEFAULT_PATH`].
    pub fn save(&self) -> io::Result<()> {
        self.save_to(DEFAULT_PATH)
    }

    pub fn species_by_id(&self, id: u64) -> Option<&Species> {
        self.species.iter().find(|s| s.id == id)
    }

    pub fn genus(&self, id: u64) -> Option<&Genus> {
        self.genera.iter().find(|g| g.id == id)
    }

    pub fn family(&self, id: u64) -> Option<&Family> {
        self.families.iter().find(|f| f.id == id)
    }

    /// Family of a species (via its genus).
    pub fn family_of(&self, s: &Species) -> Option<&Family> {
        self.genus(s.genus_id)
            .and_then(|g| self.family(g.family_id))
    }

    pub fn rarity(&self, s: &Species) -> Rarity {
        Rarity::from_share(s.sightings, self.total_sightings)
    }

    /// Species the given live organism has been classified as, if any.
    pub fn species_of_organism(&self, organism_id: u64) -> Option<&Species> {
        self.tracks
            .get(&organism_id)
            .and_then(|t| t.species)
            .and_then(|id| self.species_by_id(id))
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Observe a census frame of `world` living in `universe_name`.
    pub fn observe(
        &mut self,
        frame: &CensusFrame,
        world: &World,
        universe_name: &str,
    ) -> Vec<Discovery> {
        self.observe_field(
            frame,
            &world.cells,
            world.w,
            world.h,
            world.channels,
            universe_name,
        )
    }

    /// Like [`observe`](Self::observe) but on a raw field.
    pub fn observe_field(
        &mut self,
        frame: &CensusFrame,
        field: &[f32],
        w: usize,
        h: usize,
        channels: usize,
        universe_name: &str,
    ) -> Vec<Discovery> {
        if universe_name != self.universe || frame.tick < self.last_tick {
            // New universe or rewound world: census ids are no longer ours.
            self.tracks.clear();
            self.universe = universe_name.to_string();
        }
        self.last_tick = frame.tick;

        for e in &frame.events {
            if let CensusEvent::Fission { parent, .. } = e {
                if let Some(t) = self.tracks.get_mut(parent) {
                    t.fissions += 1;
                }
            }
        }

        let mut discoveries = Vec::new();
        let mut alive: Vec<u64> = Vec::with_capacity(frame.organisms.len());
        for o in &frame.organisms {
            alive.push(o.id);
            let track = self
                .tracks
                .entry(o.id)
                .and_modify(|t| {
                    if t.born_tick != o.born_tick {
                        // Same id, different organism (census was reset).
                        *t = Track::new(frame.tick, o.born_tick);
                    }
                })
                .or_insert_with(|| Track::new(frame.tick, o.born_tick));
            track.record(o, frame.tick);
            if track.species.is_some()
                || track.observations < self.config.min_observations
                || o.body.area < self.config.min_specimen_area
            {
                continue;
            }
            let radial = radial_profile(
                field,
                w,
                h,
                channels,
                o.body.centroid,
                o.body.bounding_radius + 0.5,
                frame.threshold,
            );
            let fp = track.fingerprint(o, radial);
            let sighting = Sighting {
                universe: universe_name.to_string(),
                tick: frame.tick,
            };
            let (species_id, discovery) = self.classify(fp, sighting, o.id, || {
                Portrait::capture(
                    field,
                    w,
                    h,
                    channels,
                    o.body.centroid,
                    o.body.bounding_radius + 1.0,
                    frame.threshold,
                )
            });
            if let Some(t) = self.tracks.get_mut(&o.id) {
                t.species = Some(species_id);
            }
            discoveries.extend(discovery);
        }
        alive.sort_unstable();
        self.tracks.retain(|id, _| alive.binary_search(id).is_ok());
        discoveries
    }

    /// Classify one specimen; returns its species id and a discovery if a new
    /// species was founded. `portrait` is only evaluated for new species.
    pub fn classify(
        &mut self,
        fp: Fingerprint,
        sighting: Sighting,
        organism_id: u64,
        portrait: impl FnOnce() -> Portrait,
    ) -> (u64, Option<Discovery>) {
        self.total_sightings += 1;
        let nearest = self
            .species
            .iter()
            .enumerate()
            .map(|(i, s)| (fp.distance(&s.mean), i))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((d, i)) = nearest {
            if d <= self.config.species_threshold {
                let window = self.config.mean_window.max(1);
                let max_u = self.config.max_universes;
                let s = &mut self.species[i];
                s.sightings += 1;
                s.mean.blend(&fp, 1.0 / s.sightings.min(window) as f32);
                if !s.universes.contains(&sighting.universe) && s.universes.len() < max_u {
                    s.universes.push(sighting.universe.clone());
                }
                s.last_seen = sighting;
                return (s.id, None);
            }
        }
        let d = self.found_species(fp, sighting, organism_id, portrait());
        (d.species_id, Some(d))
    }

    fn found_species(
        &mut self,
        fp: Fingerprint,
        sighting: Sighting,
        organism_id: u64,
        portrait: Portrait,
    ) -> Discovery {
        // Genus.
        let genus = self
            .genera
            .iter()
            .map(|g| (fp.distance(&g.holotype), g.id))
            .filter(|&(d, _)| d <= self.config.genus_threshold)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, id)| id);
        let (mut new_genus, mut new_family) = (false, false);
        let genus_id = match genus {
            Some(id) => id,
            None => {
                new_genus = true;
                let family = self
                    .families
                    .iter()
                    .map(|f| (fp.distance(&f.holotype), f.id))
                    .filter(|&(d, _)| d <= self.config.family_threshold)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, id)| id);
                let mut name = names::genus_name(&fp);
                let mut salt = 1u64;
                while self.genera.iter().any(|g| g.name == name) {
                    let mut alt = fp.clone();
                    alt.dominant_channel = alt.dominant_channel.wrapping_add(salt as usize * 13);
                    name = names::genus_name(&alt);
                    salt += 1;
                    if salt > 64 {
                        name = format!(
                            "{}{}",
                            name,
                            names::procedural_epithet(fp.hash() ^ salt, "ina")
                        );
                        break;
                    }
                }
                let family_id = match family {
                    Some(id) => id,
                    None => {
                        new_family = true;
                        let id = self.alloc_id();
                        self.families.push(Family {
                            id,
                            name: names::family_name(&name),
                            holotype: fp.clone(),
                        });
                        id
                    }
                };
                let id = self.alloc_id();
                self.genera.push(Genus {
                    id,
                    family_id,
                    name,
                    holotype: fp.clone(),
                });
                id
            }
        };
        let genus_name = self
            .genus(genus_id)
            .map(|g| g.name.clone())
            .unwrap_or_default();
        let taken: Vec<&str> = self
            .species
            .iter()
            .filter(|s| s.genus_id == genus_id)
            .map(|s| s.epithet.as_str())
            .collect();
        let epithet = names::epithet_candidates(&fp, &genus_name)
            .into_iter()
            .find(|e| !taken.contains(&e.as_str()))
            .unwrap_or_else(|| {
                let mut seed = fp.hash();
                loop {
                    let e = names::procedural_epithet(seed, &genus_name);
                    if !taken.contains(&e.as_str()) {
                        break e;
                    }
                    seed = seed.wrapping_add(1);
                }
            });
        let name = format!("{genus_name} {epithet}");
        let common_name = names::common_name(&fp, World::channel_name(fp.dominant_channel));
        let description = names::describe(&fp);
        let id = self.alloc_id();
        self.species.push(Species {
            id,
            genus_id,
            name: name.clone(),
            epithet,
            common_name: common_name.clone(),
            description: description.clone(),
            holotype: fp.clone(),
            mean: fp,
            sightings: 1,
            first_seen: sighting.clone(),
            last_seen: sighting.clone(),
            universes: vec![sighting.universe.clone()],
            portrait,
        });
        self.enforce_bound(id);

        let mut text = format!(
            "First contact: {name} ({common_name}), {description}. [{} t{}]",
            sighting.universe, sighting.tick
        );
        if new_family {
            text.push_str(" New family!");
        } else if new_genus {
            text.push_str(" New genus!");
        }
        Discovery {
            species_id: id,
            binomial: name,
            common_name,
            description,
            universe: sighting.universe,
            tick: sighting.tick,
            organism_id,
            new_genus,
            new_family,
            text,
        }
    }

    /// Evict least-sighted / least-recent species (never `keep`) beyond the
    /// bound, then drop empty genera and families.
    fn enforce_bound(&mut self, keep: u64) {
        let max = self.config.max_species.max(1);
        while self.species.len() > max {
            let victim = self
                .species
                .iter()
                .enumerate()
                .filter(|(_, s)| s.id != keep)
                .min_by_key(|(_, s)| (s.sightings, s.last_seen.tick, std::cmp::Reverse(s.id)))
                .map(|(i, _)| i);
            match victim {
                Some(i) => {
                    let s = self.species.swap_remove(i);
                    self.total_sightings = self.total_sightings.saturating_sub(s.sightings);
                }
                None => break,
            }
        }
        let species = &self.species;
        self.genera
            .retain(|g| species.iter().any(|s| s.genus_id == g.id));
        let genera = &self.genera;
        self.families
            .retain(|f| genera.iter().any(|g| g.family_id == f.id));
    }

    /// Render the whole catalogue as Markdown.
    pub fn to_markdown(&self) -> String {
        use std::fmt::Write;
        let mut md = String::new();
        let _ = writeln!(md, "# Primordia Field Guide\n");
        let _ = writeln!(
            md,
            "{} species in {} genera and {} families, from {} catalogued sightings.\n",
            self.species.len(),
            self.genera.len(),
            self.families.len(),
            self.total_sightings
        );
        let mut families: Vec<&Family> = self.families.iter().collect();
        families.sort_by(|a, b| a.name.cmp(&b.name));
        for fam in families {
            let _ = writeln!(md, "## Family {}\n", fam.name);
            let mut genera: Vec<&Genus> = self
                .genera
                .iter()
                .filter(|g| g.family_id == fam.id)
                .collect();
            genera.sort_by(|a, b| a.name.cmp(&b.name));
            for g in genera {
                let mut sp: Vec<&Species> =
                    self.species.iter().filter(|s| s.genus_id == g.id).collect();
                sp.sort_by(|a, b| b.sightings.cmp(&a.sightings).then(a.name.cmp(&b.name)));
                for s in sp {
                    self.species_markdown(&mut md, s);
                }
            }
        }
        md
    }

    fn species_markdown(&self, md: &mut String, s: &Species) {
        use std::fmt::Write;
        let m = &s.mean;
        let _ = writeln!(md, "### {}\n", s.name);
        let _ = writeln!(
            md,
            "**{}** · {} · {}\n",
            s.common_name,
            self.rarity(s).label(),
            names::describe(m)
        );
        let _ = writeln!(md, "```");
        for line in portrait_lines(s) {
            let _ = writeln!(md, "{line}");
        }
        let _ = writeln!(md, "```\n");
        let _ = writeln!(
            md,
            "- Body: area {:.1} cells, Rg {:.1}, compactness {:.2}, eccentricity {:.2}, colour {}",
            m.area,
            m.radius_of_gyration,
            m.compactness,
            m.eccentricity,
            World::channel_name(m.dominant_channel)
        );
        let _ = writeln!(
            md,
            "- Behaviour: speed {:.3} cells/tick, turning {:.2} rad/tick, pulsation {:.2}, fission {:.2}/100 ticks",
            m.speed, m.turning, m.pulsation, m.fission_rate
        );
        let _ = writeln!(
            md,
            "- First seen: {} at tick {} · last seen: {} at tick {}",
            s.first_seen.universe, s.first_seen.tick, s.last_seen.universe, s.last_seen.tick
        );
        let _ = writeln!(
            md,
            "- Sightings: {} across {} universe(s)\n",
            s.sightings,
            s.universes.len()
        );
    }

    /// Write [`to_markdown`](Self::to_markdown) to `path` atomically.
    pub fn export_markdown(&self, path: impl AsRef<Path>) -> io::Result<()> {
        atomic_write(path.as_ref(), self.to_markdown().as_bytes())
    }
}

/// Plain-text portrait of a species' holotype using shade glyphs.
pub fn portrait_lines(species: &Species) -> Vec<String> {
    species.portrait.lines()
}

#[cfg(test)]
mod tests;
