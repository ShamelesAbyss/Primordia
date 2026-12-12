//! Manyfold: bounded, reproducible batches of independent paired worlds.

use crate::tidal::{self, Field, Observation, Transport};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde::Serialize;

pub const MAX_PAIRS: usize = 24;
pub const MAX_WORKERS: usize = 4;
pub const MAX_TOTAL_CELL_STEPS: u64 = 200_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Plan {
    pub first_seed: u64,
    pub pairs: usize,
    pub width: usize,
    pub height: usize,
    pub ticks: u64,
    pub workers: usize,
}

#[derive(Debug, Serialize)]
pub struct Pair {
    pub seed: u64,
    pub tidal: Observation,
    pub control: Observation,
    /// Final Tidal variance divided by control variance, if denominator > 0.
    pub variance_ratio: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub schema: &'static str,
    pub plan: Plan,
    pub total_cell_steps: u64,
    pub effective_workers: usize,
    pub pairs_with_higher_tidal_variance: usize,
    pub pairs_with_zero_control_variance: usize,
    pub median_variance_ratio: Option<f64>,
    pub worst_final_mass_residual: f64,
    pub results: Vec<Pair>,
}

impl Plan {
    pub fn validate(self) -> Result<u64> {
        let size = tidal::validate_grid(self.width, self.height)? as u64;
        ensure!(
            (1..=MAX_PAIRS).contains(&self.pairs),
            "Manyfold runs 1..={MAX_PAIRS} pairs"
        );
        ensure!(
            (1..=MAX_WORKERS).contains(&self.workers),
            "Manyfold uses 1..={MAX_WORKERS} workers"
        );
        ensure!(
            (1..=tidal::MAX_HEADLESS_TICKS).contains(&self.ticks),
            "Manyfold needs 1..={} steps per world",
            tidal::MAX_HEADLESS_TICKS
        );
        ensure!(
            self.first_seed.checked_add(self.pairs as u64 - 1).is_some(),
            "Manyfold seed range overflows u64"
        );
        let work = size * self.ticks * self.pairs as u64 * 2;
        ensure!(
            work <= MAX_TOTAL_CELL_STEPS,
            "Manyfold requires {work} cell-steps; the batch limit is {MAX_TOTAL_CELL_STEPS}"
        );
        Ok(work)
    }

    pub fn run(self) -> Result<Summary> {
        let total_cell_steps = self.validate()?;
        let effective_workers = self.workers.min(self.pairs);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(effective_workers)
            .thread_name(|id| format!("manyfold-{id}"))
            .build()
            .context("create bounded experiment workers")?;
        let results: Vec<_> = pool
            .install(|| {
                (0..self.pairs)
                    .into_par_iter()
                    .map(|i| self.compare(self.first_seed + i as u64))
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .collect::<Result<_>>()?;
        let pairs_with_higher_tidal_variance = results
            .iter()
            .filter(|r| r.tidal.density_variance > r.control.density_variance)
            .count();
        let mut ratios: Vec<_> = results.iter().filter_map(|r| r.variance_ratio).collect();
        ratios.sort_by(f64::total_cmp);
        let median_variance_ratio = (!ratios.is_empty()).then(|| {
            let middle = ratios.len() / 2;
            if ratios.len().is_multiple_of(2) {
                0.5 * ratios[middle - 1] + 0.5 * ratios[middle]
            } else {
                ratios[middle]
            }
        });
        let worst_final_mass_residual = results.iter().fold(0.0_f64, |max, r| {
            max.max(r.tidal.mass_residual.abs())
                .max(r.control.mass_residual.abs())
        });
        Ok(Summary {
            schema: "primordia-manyfold-v1",
            plan: self,
            total_cell_steps,
            effective_workers,
            pairs_with_higher_tidal_variance,
            pairs_with_zero_control_variance: results
                .iter()
                .filter(|r| r.control.density_variance == 0.0)
                .count(),
            median_variance_ratio,
            worst_final_mass_residual,
            results,
        })
    }

    fn compare(self, seed: u64) -> Result<Pair> {
        let run = |model| {
            // The first world's allocation is dropped before starting the
            // second, so live full fields never exceed the worker budget.
            let mut field = Field::seeded(seed, self.width, self.height, model)?;
            let mut moved = 0.0;
            for _ in 0..self.ticks {
                moved = field.step();
            }
            Ok::<_, anyhow::Error>(field.observe(moved))
        };
        let tidal = run(Transport::Tidal)?;
        let control = run(Transport::Diffusion)?;
        ensure!(
            tidal.mass_initial.to_bits() == control.mass_initial.to_bits(),
            "paired initial mass differs for seed {seed}"
        );
        let variance_ratio = (control.density_variance > 0.0)
            .then(|| tidal.density_variance / control.density_variance)
            .filter(|value| value.is_finite());
        Ok(Pair {
            seed,
            tidal,
            control,
            variance_ratio,
        })
    }
}

impl Summary {
    pub fn human(&self) -> String {
        let ratio = self
            .median_variance_ratio
            .map_or_else(|| "not defined".to_string(), |v| format!("{v:.2}×"));
        format!(
            "Manyfold: {} paired worlds, {}×{}, {} ticks each, {} cell-steps.              Higher final Tidal contrast: {}/{}. Median variance ratio: {}.              Maximum final mass residual: {:.3e}.",
             self.plan.pairs, self.plan.width, self.plan.height, self.plan.ticks,
             self.total_cell_steps, self.pairs_with_higher_tidal_variance,
             self.plan.pairs, ratio, self.worst_final_mass_residual
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan() -> Plan {
        Plan {
            first_seed: 7,
            pairs: 6,
            width: 24,
            height: 12,
            ticks: 35,
            workers: 1,
        }
    }

    #[test]
    fn worker_count_does_not_change_any_pair() {
        let serial = plan().run().unwrap();
        let parallel = Plan {
            workers: 4,
            ..plan()
        }
        .run()
        .unwrap();
        assert_eq!(
            serde_json::to_value(serial.results).unwrap(),
            serde_json::to_value(parallel.results).unwrap()
        );
        assert_eq!(serial.median_variance_ratio, parallel.median_variance_ratio);
        assert_eq!(serial.total_cell_steps, 6 * 24 * 12 * 35 * 2);
        assert!(serial.worst_final_mass_residual < 1e-10);
    }

    #[test]
    fn unsafe_batch_parameters_fail_before_allocation() {
        for invalid in [
            Plan { pairs: 0, ..plan() },
            Plan {
                first_seed: u64::MAX,
                ..plan()
            },
            Plan {
                workers: 5,
                ..plan()
            },
            Plan {
                width: 512,
                height: 288,
                ticks: 50_000,
                pairs: 24,
                ..plan()
            },
        ] {
            assert!(invalid.validate().is_err());
        }
    }
}
