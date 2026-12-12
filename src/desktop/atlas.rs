//! Bounded background observer for Darkfield. The worker owns only copied
//! fields and sends back sampled data; it cannot advance or edit a world.

use crate::census::{Census, CensusConfig, CensusEvent, Organism, MAX_CENSUS_CELLS, NO_LABEL};
use crate::checkpoint;
use crate::World;
use anyhow::{Context, Result};
use serde::Serialize;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::thread::{self, JoinHandle};

pub(super) const TICK_STRIDE: u64 = 12;
const MAX_AXES: usize = 2048;

pub(super) fn supported(world: &World) -> bool {
    world.w <= MAX_AXES
        && world.h <= MAX_AXES
        && world.w.saturating_mul(world.h) <= MAX_CENSUS_CELLS
}

struct Sample {
    seed: u64,
    tick: u64,
    width: usize,
    height: usize,
    channels: usize,
    density: Vec<f32>,
}

pub(super) struct Worker {
    input: Option<SyncSender<Sample>>,
    output: Receiver<Observation>,
    handle: Option<JoinHandle<()>>,
    pending: bool,
}

impl Worker {
    pub(super) fn new() -> Result<Self> {
        let (input, work) = mpsc::sync_channel::<Sample>(1);
        let (publish, output) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name("primordia-atlas".into())
            .spawn(move || {
                let mut census = Census::new(CensusConfig::default());
                let mut previous_tick = None;
                while let Ok(sample) = work.recv() {
                    let result = Observation::measure(&mut census, previous_tick, &sample);
                    previous_tick = Some(sample.tick);
                    if publish.try_send(result).is_err() {
                        break;
                    }
                }
            })
            .context("start the Atlas observer")?;
        Ok(Self {
            input: Some(input),
            output,
            handle: Some(handle),
            pending: false,
        })
    }

    pub(super) fn pending(&self) -> bool {
        self.pending
    }

    pub(super) fn submit(&mut self, world: &World) -> Result<bool> {
        if self.pending || !supported(world) {
            return Ok(false);
        }
        let Some(input) = &self.input else {
            return Ok(false);
        };
        input
            .try_send(Sample {
                seed: world.seed,
                tick: world.tick,
                width: world.w,
                height: world.h,
                channels: world.channels,
                density: world.cells.clone(),
            })
            .context("submit Atlas field")?;
        self.pending = true;
        Ok(true)
    }

    pub(super) fn poll(&mut self) -> Result<Option<Observation>> {
        match self.output.try_recv() {
            Ok(value) => {
                self.pending = false;
                Ok(Some(value))
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                self.pending = false;
                Err(anyhow::anyhow!("Atlas observer has stopped"))
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.input.take(); // close before joining, and the worker never blocks sending
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub(super) struct Observation {
    pub(super) tick: u64,
    pub(super) preferred: Option<u64>,
    pub(super) tracks: Vec<Candidate>,
    pub(super) labels: Vec<u32>,
    seed: u64,
    previous_tick: Option<u64>,
    dimensions: (usize, usize),
    threshold: f32,
    changes: [usize; 4],
}

#[derive(Serialize)]
pub(super) struct Candidate {
    pub(super) id: u64,
    pub(super) age_ticks: u64,
    pub(super) area_cells: usize,
    pub(super) speed_cells_per_tick: f32,
    pub(super) compactness: f32,
    parent: Option<u64>,
    born_tick: u64,
    total_mass: f32,
    centroid: (f32, f32),
    velocity: (f32, f32),
    eccentricity: f32,
    orientation_radians: f32,
    dominant_channel: usize,
    composition: Vec<f32>,
}

impl From<&Organism> for Candidate {
    fn from(o: &Organism) -> Self {
        Self {
            id: o.id,
            age_ticks: o.age,
            area_cells: o.body.area,
            speed_cells_per_tick: o.speed,
            compactness: o.body.compactness,
            parent: o.parent,
            born_tick: o.born_tick,
            total_mass: o.body.mass,
            centroid: o.body.centroid,
            velocity: o.velocity,
            eccentricity: o.body.eccentricity,
            orientation_radians: o.body.orientation,
            dominant_channel: o.body.dominant_channel,
            composition: o.body.composition.clone(),
        }
    }
}

#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    method: &'static str,
    seed: u64,
    width: usize,
    height: usize,
    sampled_tick: u64,
    previous_tick: Option<u64>,
    measured_threshold: f32,
    selected_id: Option<u64>,
    candidate_count: usize,
    births: usize,
    deaths: usize,
    fissions: usize,
    fusions: usize,
    candidates: &'a [Candidate],
}

impl Observation {
    fn measure(census: &mut Census, previous_tick: Option<u64>, sample: &Sample) -> Self {
        let frame = census.observe_field(
            &sample.density,
            sample.width,
            sample.height,
            sample.channels,
            sample.tick,
        );
        let mut changes = [0; 4];
        if previous_tick.is_some() {
            for event in &frame.events {
                changes[match event {
                    CensusEvent::Birth { .. } => 0,
                    CensusEvent::Death { .. } => 1,
                    CensusEvent::Fission { .. } => 2,
                    CensusEvent::Fusion { .. } => 3,
                }] += 1;
            }
        }
        Self {
            seed: sample.seed,
            tick: frame.tick,
            previous_tick,
            dimensions: (sample.width, sample.height),
            threshold: frame.threshold,
            preferred: frame.metrics.most_interesting,
            tracks: frame.organisms.iter().map(Into::into).collect(),
            labels: census.labels().to_vec(),
            changes,
        }
    }

    pub(super) fn candidate(&self, id: u64) -> Option<&Candidate> {
        self.tracks.iter().find(|row| row.id == id)
    }

    pub(super) fn at(&self, (x, y): (usize, usize)) -> Option<u64> {
        if x >= self.dimensions.0 || y >= self.dimensions.1 {
            return None;
        }
        let label = self.labels[y * self.dimensions.0 + x];
        if label == NO_LABEL {
            return None;
        }
        self.tracks.get(label as usize).map(|row| row.id)
    }

    pub(super) fn contour(&self, id: u64, dimensions: (usize, usize)) -> Option<Contour<'_>> {
        if dimensions != self.dimensions {
            return None;
        }
        let label = self.tracks.iter().position(|r| r.id == id)? as u32;
        Some(Contour {
            labels: &self.labels,
            dimensions,
            label,
        })
    }

    pub(super) fn export(&self, path: &Path, selected_id: Option<u64>) -> Result<()> {
        let [births, deaths, fissions, fusions] = self.changes;
        checkpoint::write_new_json(
            path,
            &Report {
                schema: "primordia-specimen-atlas-v1",
                method: "max-channel Otsu, periodic 8-neighbor candidates, heuristic tracking",
                seed: self.seed,
                width: self.dimensions.0,
                height: self.dimensions.1,
                sampled_tick: self.tick,
                previous_tick: self.previous_tick,
                measured_threshold: self.threshold,
                selected_id: selected_id.filter(|&id| self.candidate(id).is_some()),
                candidate_count: self.tracks.len(),
                births,
                deaths,
                fissions,
                fusions,
                candidates: &self.tracks,
            },
        )
    }
}

pub(super) struct Contour<'a> {
    labels: &'a [u32],
    dimensions: (usize, usize),
    label: u32,
}

impl Contour<'_> {
    pub(super) fn border(&self, index: usize) -> bool {
        if self.labels[index] != self.label {
            return false;
        }
        let (w, h) = self.dimensions;
        let (x, y) = (index % w, index / w);
        [
            (x, (y + h - 1) % h),
            ((x + 1) % w, y),
            (x, (y + 1) % h),
            ((x + w - 1) % w, y),
        ]
        .into_iter()
        .any(|(x, y)| self.labels[y * w + x] != self.label)
    }
}

pub(super) struct Atlas {
    enabled: bool,
    worker: Option<Worker>,
    last: Option<Observation>,
    selected: Option<u64>,
    destination: Option<std::path::PathBuf>,
    notice: Option<String>,
}

impl Atlas {
    pub(super) fn new(destination: Option<std::path::PathBuf>) -> Self {
        Self {
            enabled: false,
            worker: None,
            last: None,
            selected: None,
            destination,
            notice: None,
        }
    }

    pub(super) fn toggle(&mut self, world: &World) {
        if self.enabled {
            self.enabled = false;
            self.notice = None;
        } else if let Err(error) = self.enable(world) {
            self.notice = Some(error.to_string());
        }
    }

    pub(super) fn enable(&mut self, world: &World) -> Result<()> {
        anyhow::ensure!(
            supported(world),
            "Atlas is limited to {MAX_CENSUS_CELLS} cells"
        );
        if self.worker.is_none() {
            self.worker = Some(Worker::new()?);
        }
        self.enabled = true;
        self.notice = None;
        Ok(())
    }

    pub(super) fn pending(&self) -> bool {
        self.worker.as_ref().is_some_and(Worker::pending)
    }

    pub(super) fn update(&mut self, world: &World, paused: bool) -> bool {
        match self.try_update(world, paused) {
            Ok(dirty) => dirty,
            Err(error) => {
                self.enabled = false;
                self.worker = None;
                self.notice = Some(error.to_string());
                true
            }
        }
    }

    fn try_update(&mut self, world: &World, paused: bool) -> Result<bool> {
        let Some(worker) = &mut self.worker else {
            return Ok(false);
        };
        let mut changed = false;
        if let Some(frame) = worker.poll()? {
            if self
                .selected
                .is_some_and(|id| frame.candidate(id).is_none())
            {
                self.selected = None;
            }
            self.last = Some(frame);
            changed = self.enabled;
        }
        if self.enabled
            && self.last.as_ref().is_none_or(|last| {
                world.tick.saturating_sub(last.tick) >= TICK_STRIDE
                    || (paused && world.tick != last.tick)
            })
        {
            worker.submit(world)?;
        }
        Ok(changed)
    }

    pub(super) fn choose(&mut self, site: Option<(usize, usize)>) {
        if self.enabled {
            self.selected = site.and_then(|xy| self.last.as_ref()?.at(xy));
            self.notice = None;
        }
    }

    pub(super) fn follow(&mut self) {
        if self.enabled {
            self.selected = self.last.as_ref().and_then(|sample| sample.preferred);
            self.notice = None;
        }
    }

    pub(super) fn contour(&self, dimensions: (usize, usize)) -> Option<Contour<'_>> {
        if !self.enabled {
            return None;
        }
        self.last.as_ref()?.contour(self.selected?, dimensions)
    }

    pub(super) fn export(&mut self) {
        let result = (|| {
            anyhow::ensure!(self.enabled, "Enable Atlas before exporting");
            let destination = self
                .destination
                .as_ref()
                .context("Set --atlas-out PATH to export")?;
            self.last
                .as_ref()
                .context("No Atlas sample ready")?
                .export(destination, self.selected)?;
            Ok::<_, anyhow::Error>(())
        })();
        self.notice = Some(match result {
            Ok(()) => "Atlas report saved".to_owned(),
            Err(error) => format!("Atlas export: {error}"),
        });
    }

    pub(super) fn title(&self) -> String {
        let mut text = String::new();
        if self.enabled {
            if let Some(sample) = &self.last {
                let entries = sample.tracks.len();
                text = format!(" · Atlas@{}: {} candidates", sample.tick, entries);
                if let Some(track) = self.selected.and_then(|id| sample.candidate(id)) {
                    use std::fmt::Write as _;
                    let _ = write!(
                        text,
                        " · candidate #{} · {} cells · age {}t · speed {:.3} · compactness {:.2}",
                        track.id,
                        track.area_cells,
                        track.age_ticks,
                        track.speed_cells_per_tick,
                        track.compactness
                    );
                }
            } else {
                text = " · Atlas sampling".to_owned();
            }
        }
        if let Some(note) = &self.notice {
            text.push_str(" · ");
            text.push_str(note);
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chronicle::test_support::TempDir;
    use std::time::{Duration, Instant};

    #[test]
    fn worker_copies_one_frame_and_exports_without_overwrite() {
        let mut world = World::from_seed(7, 48, 32, None);
        world.tick = 6;
        let before = world.cells.clone();
        let mut worker = Worker::new().unwrap();
        assert!(worker.submit(&world).unwrap());
        assert!(!worker.submit(&world).unwrap());
        let stop = Instant::now() + Duration::from_secs(3);
        let observed = loop {
            if let Some(result) = worker.poll().unwrap() {
                break result;
            }
            assert!(Instant::now() < stop, "Atlas worker did not finish");
            thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(world.cells, before);
        assert_eq!(observed.tick, 6);
        assert_eq!(observed.labels.len(), 48 * 32);
        let id = observed.preferred.unwrap();
        let contour = observed.contour(id, (48, 32)).unwrap();
        let cell = (0..observed.labels.len())
            .find(|&i| contour.border(i))
            .unwrap();
        assert_eq!(observed.at((cell % 48, cell / 48)), Some(id));
        let tmp = TempDir::new("atlas-report");
        let path = tmp.0.join("specimens.json");
        observed.export(&path, Some(id)).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let report: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(report["sampled_tick"], 6);
        assert_eq!(report["selected_id"], id);
        assert_eq!(report["births"], 0);
        assert!(observed.export(&path, Some(id)).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }
}
