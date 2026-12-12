//! Independent soft budgets for simulation and presentation. Observations are
//! UI-thread service time, not GPU timestamps or energy measurements.
use crate::cli::DesktopPace;
use std::time::Duration;

const WINDOW: usize = 128;
const MAX_INTERVAL_US: u64 = 250_000;

#[derive(Clone, Copy)]
pub(super) enum Work {
    Tick,
    Draw,
}

struct Lane {
    cap: u64,
    share_percent: u64,
    estimate: Option<u64>,
    samples: [u64; WINDOW],
    cursor: usize,
    len: usize,
}

impl Lane {
    fn new(rate: u64, share_percent: u64) -> Self {
        Self {
            cap: 1_000_000_u64.div_ceil(rate),
            share_percent,
            estimate: None,
            samples: [0; WINDOW],
            cursor: 0,
            len: 0,
        }
    }

    fn observe(&mut self, elapsed: Duration) {
        let micros = elapsed.as_micros().min(u128::from(MAX_INTERVAL_US)) as u64;
        self.samples[self.cursor] = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
        self.cursor = (self.cursor + 1) % WINDOW;
        self.len = (self.len + 1).min(WINDOW);
        self.estimate = Some(match self.estimate {
            None => micros,
            // Back off rapidly on sustained pressure and recover gradually.
            Some(prev) if micros > prev => (prev + micros).div_ceil(2),
            Some(prev) => (prev * 7 + micros) / 8,
        });
    }

    fn interval(&self) -> Duration {
        let us = match self.estimate {
            None => self.cap,
            Some(estimate) => (estimate * 100)
                .div_ceil(self.share_percent)
                .clamp(self.cap, MAX_INTERVAL_US),
        };
        Duration::from_micros(us)
    }

    fn percentiles(&self) -> (u64, u64) {
        if self.len == 0 {
            return (0, 0);
        }
        let mut ordered = self.samples;
        let sorted = &mut ordered[..self.len];
        sorted.sort_unstable();
        (
            sorted[(self.len - 1) / 2],
            sorted[(self.len * 95).div_ceil(100) - 1],
        )
    }
}

pub(super) struct Cadence {
    tick: Lane,
    draw: Lane,
    pace: DesktopPace,
}

impl Cadence {
    pub(super) fn new(pace: DesktopPace) -> Self {
        let (ticks, frames, share) = match pace {
            DesktopPace::Quiet => (15, 30, 25),
            DesktopPace::Balanced => (30, 60, 38),
            DesktopPace::Rapid => (60, 120, 45),
        };
        Self {
            pace,
            tick: Lane::new(ticks, share),
            draw: Lane::new(frames, share),
        }
    }

    pub(super) fn observe(&mut self, work: Work, elapsed: Duration) {
        match work {
            Work::Tick => self.tick.observe(elapsed),
            Work::Draw => self.draw.observe(elapsed),
        }
    }

    pub(super) fn interval(&self, work: Work) -> Duration {
        match work {
            Work::Tick => self.tick.interval(),
            Work::Draw => self.draw.interval(),
        }
    }

    pub(super) fn reset_estimates(&mut self) {
        self.tick.estimate = None;
        self.draw.estimate = None;
    }

    pub(super) fn label(&self) -> &'static str {
        self.pace.label()
    }

    pub(super) fn report(&self, elapsed: Duration) -> String {
        let (p50_tick, p95_tick) = self.tick.percentiles();
        let (p50_draw, p95_draw) = self.draw.percentiles();
        format!(
            "Starlung UI timing: pace={} elapsed_ms={} tick_samples={} tick_p50_us={} tick_p95_us={} present_samples={} present_p50_us={} present_p95_us={}",
            self.label(), elapsed.as_millis(), self.tick.len, p50_tick, p95_tick,
            self.draw.len, p50_draw, p95_draw
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_is_bounded_independent_and_reversible() {
        let mut cadence = Cadence::new(DesktopPace::Balanced);
        let draw = cadence.interval(Work::Draw);
        assert_eq!(cadence.interval(Work::Tick), Duration::from_micros(33334));
        cadence.observe(Work::Tick, Duration::from_secs(5));
        assert_eq!(cadence.interval(Work::Tick), Duration::from_millis(250));
        assert_eq!(cadence.interval(Work::Draw), draw);
        for _ in 0..80 {
            cadence.observe(Work::Tick, Duration::from_micros(250));
        }
        assert_eq!(cadence.interval(Work::Tick), Duration::from_micros(33334));
        assert_eq!(cadence.tick.percentiles(), (250, 250));
    }

    #[test]
    fn percentiles_use_a_fixed_sliding_window_and_keep_real_stalls() {
        let mut cadence = Cadence::new(DesktopPace::Quiet);
        for _ in 0..WINDOW + 20 {
            cadence.observe(Work::Draw, Duration::from_micros(150));
        }
        for _ in 0..7 {
            cadence.observe(Work::Draw, Duration::from_millis(500));
        }
        assert_eq!(cadence.draw.len, WINDOW);
        assert_eq!(cadence.draw.percentiles(), (150, 500_000));
        cadence.reset_estimates();
        assert_eq!(cadence.interval(Work::Draw), Duration::from_micros(33334));
        assert_eq!(cadence.draw.len, WINDOW);
    }
}
