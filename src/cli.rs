//! Minimal, dependency-free command line parsing for Primordia.

use std::{fmt, path::PathBuf};

use crate::census::MAX_CENSUS_CELLS;
use crate::survey;
use crate::tidal::{self, Transport};

/// What the binary should do after parsing arguments.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Launch the interactive terminal UI.
    Interactive(Options),
    /// Run without a terminal UI and print a report.
    Headless(Options),
    /// Launch the optional native WGPU observatory.
    Desktop(Options),
    /// Probe the GPU, run a CPU-vs-GPU correctness and speed check, exit.
    GpuDiagnose(Options),
    Help,
    Version,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DesktopPace {
    Quiet,
    #[default]
    Balanced,
    Rapid,
}

impl DesktopPace {
    pub fn label(self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Balanced => "balanced",
            Self::Rapid => "rapid",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Fixed universe seed. `None` means a fresh seed from the clock.
    pub seed: Option<u64>,
    /// Ticks to simulate in headless mode.
    pub ticks: u64,
    pub width: usize,
    pub height: usize,
    /// Emit machine-readable JSON in headless mode.
    pub json: bool,
    /// Print a report every N ticks in headless mode (0 = only at the end).
    pub report_every: u64,
    /// Sample the population when emitting headless reports.
    pub census: bool,
    /// Desktop: exit after presenting the indicated number of frames.
    pub desktop_frames: Option<u64>,
    pub resident: bool,
    pub pace: Option<DesktopPace>,
    pub checkpoint_in: Option<PathBuf>,
    pub checkpoint_out: Option<PathBuf>,
    pub tidal: Option<Transport>,
    pub atlas_out: Option<PathBuf>,
    pub survey_pairs: Option<usize>,
    pub survey_workers: Option<usize>,
    /// Headless: simulate on the GPU backend (`--features gpu` builds).
    pub gpu: bool,
    /// GPU detail factor (1 = same grid as the CPU, 2-3 = finer grid).
    pub detail: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: None,
            ticks: 600,
            width: 132,
            height: 72,
            json: false,
            report_every: 0,
            census: false,
            desktop_frames: None,
            resident: false,
            pace: None,
            checkpoint_in: None,
            checkpoint_out: None,
            tidal: None,
            atlas_out: None,
            survey_pairs: None,
            survey_workers: None,
            gpu: false,
            detail: 1,
        }
    }
}

impl Options {
    pub fn survey_plan(&self) -> Option<survey::Plan> {
        Some(survey::Plan {
            first_seed: self.seed.unwrap_or(1),
            pairs: self.survey_pairs?,
            width: self.width,
            height: self.height,
            ticks: self.ticks,
            workers: self.survey_workers.unwrap_or(2),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CliError(pub String);

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for CliError {}

pub const USAGE: &str = "\
primordia - infinite artificial life in your terminal

USAGE:
    primordia [OPTIONS]

OPTIONS:
    -s, --seed <SEED>      Universe seed (decimal or 0x-prefixed hex). Same seed, same universe.
        --headless         Simulate without the terminal UI and print a report
        --desktop          Open the native Darkfield observatory (desktop build)
        --resident         Darkfield: opt in to direct GPU simulation and projection
        --pace <MODE>      Darkfield: quiet, balanced (default), or rapid
        --frames <N>       Desktop smoke test: exit after N presented frames
        --tidal            Experimental closed conservative transport (headless or desktop)
        --tidal-control    Matched diffusion-only control (same initial field)
        --survey <N>      Headless Manyfold matched transport survey of N consecutive seeds
        --workers <N>     Manyfold worker count, 1-4 [default: 2]
        --atlas-out <PATH> Darkfield: enable Specimen Atlas and export a new report with E
    -t, --ticks <N>        Ticks to simulate in headless mode [default: 600]
        --size <WxH>       Field size for headless mode [default: 132x72]
        --json             Headless report as JSON
        --every <N>        Headless: print a report every N ticks
        --census           Headless: attach a tracked census to each report
        --checkpoint-in <PATH>   Open a CPU world (headless advances --ticks additional ticks)
        --checkpoint-out <PATH>  Save the CPU world on clean exit; never overwrite
        --gpu              Headless: run on the GPU backend (falls back to CPU)
        --detail <K>       Headless/diagnose GPU detail factor 1-3 [default: 1]
        --gpu-diagnose     Probe the GPU, verify GPU == CPU, benchmark both, exit
    -h, --help             Print this help
    -V, --version          Print version
";

fn parse_u64(flag: &str, value: Option<String>) -> Result<u64, CliError> {
    let raw = value.ok_or_else(|| CliError(format!("{flag} needs a value")))?;
    let parsed = if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        raw.parse::<u64>()
    };
    parsed.map_err(|_| CliError(format!("{flag}: '{raw}' is not a valid number")))
}

fn parse_size(value: Option<String>) -> Result<(usize, usize), CliError> {
    let raw = value.ok_or_else(|| CliError("--size needs a value like 132x72".into()))?;
    let (w, h) = raw
        .split_once(['x', 'X'])
        .ok_or_else(|| CliError(format!("--size: '{raw}' should look like 132x72")))?;
    let w: usize = w
        .parse()
        .map_err(|_| CliError(format!("--size: bad width '{w}'")))?;
    let h: usize = h
        .parse()
        .map_err(|_| CliError(format!("--size: bad height '{h}'")))?;
    if w < 24 || h < 12 {
        return Err(CliError("--size: minimum field is 24x12".into()));
    }
    Ok((w, h))
}

/// Parse arguments (without the program name).
pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Command, CliError> {
    let mut opts = Options::default();
    let mut headless = false;
    let mut desktop = false;
    let mut size_set = false;
    let mut diagnose = false;
    let mut args = args.into_iter();

    while let Some(arg) = args.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (arg.clone(), None),
        };
        let mut value = || inline.clone().or_else(|| args.next());

        match flag.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--headless" => headless = true,
            "--desktop" => desktop = true,
            "--resident" => opts.resident = true,
            "--pace" => {
                opts.pace = Some(match value().as_deref() {
                    Some("quiet") => DesktopPace::Quiet,
                    Some("balanced") => DesktopPace::Balanced,
                    Some("rapid") => DesktopPace::Rapid,
                    _ => return Err(CliError("--pace requires quiet, balanced, or rapid".into())),
                });
            }
            "--tidal" | "--tidal-control" => {
                if opts.tidal.is_some() {
                    return Err(CliError("choose either --tidal or --tidal-control".into()));
                }
                opts.tidal = Some(if flag == "--tidal" {
                    Transport::Tidal
                } else {
                    Transport::Diffusion
                });
            }
            "--survey" | "--workers" => {
                let count = usize::try_from(parse_u64(&flag, value())?)
                    .map_err(|_| CliError(format!("{flag} value is too large")))?;
                if flag == "--survey" {
                    opts.survey_pairs = Some(count);
                } else {
                    opts.survey_workers = Some(count);
                }
            }
            "--frames" => {
                let frames = parse_u64(&flag, value())?;
                if !(1..=600).contains(&frames) {
                    return Err(CliError("--frames must be between 1 and 600".into()));
                }
                opts.desktop_frames = Some(frames);
            }
            "--json" => opts.json = true,
            "--census" => opts.census = true,
            "--checkpoint-in" | "--checkpoint-out" | "--atlas-out" => {
                let path = value()
                    .filter(|v| !v.is_empty())
                    .ok_or_else(|| CliError(format!("{flag} requires a path")))?;
                if flag == "--checkpoint-in" {
                    opts.checkpoint_in = Some(path.into());
                } else if flag == "--checkpoint-out" {
                    opts.checkpoint_out = Some(path.into());
                } else {
                    opts.atlas_out = Some(path.into());
                }
            }
            "--gpu" => opts.gpu = true,
            "--detail" => {
                let k = parse_u64(&flag, value())?;
                if !(1..=3).contains(&k) {
                    return Err(CliError("--detail must be 1, 2 or 3".into()));
                }
                opts.detail = k as usize;
            }
            "--gpu-diagnose" => diagnose = true,
            "-s" | "--seed" => opts.seed = Some(parse_u64(&flag, value())?),
            "-t" | "--ticks" => opts.ticks = parse_u64(&flag, value())?,
            "--every" => opts.report_every = parse_u64(&flag, value())?,
            "--size" => {
                let (w, h) = parse_size(value())?;
                opts.width = w;
                opts.height = h;
                size_set = true;
            }
            other => return Err(CliError(format!("unknown argument '{other}'\n\n{USAGE}"))),
        }
    }
    if let Some(plan) = opts.survey_plan() {
        if !headless
            || desktop
            || diagnose
            || opts.gpu
            || opts.detail != 1
            || opts.tidal.is_some()
            || opts.census
            || opts.checkpoint_in.is_some()
            || opts.checkpoint_out.is_some()
            || opts.report_every != 0
        {
            return Err(CliError("--survey requires --headless and runs both models itself; it does not mix with GPU, checkpoints, Census or --every".into()));
        }
        plan.validate()
            .map_err(|error| CliError(error.to_string()))?;
    } else if opts.survey_workers.is_some() {
        return Err(CliError("--workers requires --survey".into()));
    }

    if opts.resident
        && (!desktop
            || headless
            || diagnose
            || opts.gpu
            || opts.tidal.is_some()
            || opts.census
            || opts.checkpoint_in.is_some()
            || opts.checkpoint_out.is_some()
            || opts.atlas_out.is_some())
    {
        return Err(CliError("--resident requires --desktop with a fresh Lenia world; Atlas and CPU checkpoints are not available in this mode".into()));
    }

    if opts.atlas_out.is_some() && (!desktop || diagnose || opts.tidal.is_some()) {
        return Err(CliError(
            "--atlas-out requires the default Lenia model in --desktop".into(),
        ));
    }

    if opts.tidal.is_some() {
        if (!headless && !desktop)
            || diagnose
            || opts.gpu
            || opts.detail != 1
            || opts.census
            || opts.checkpoint_in.is_some()
            || opts.checkpoint_out.is_some()
        {
            return Err(CliError("Tidal modes require --headless or --desktop and do not use legacy GPU/detail, Census or checkpoints".into()));
        }
        let count = tidal::validate_grid(opts.width, opts.height)
            .map_err(|error| CliError(error.to_string()))?;
        if headless
            && (opts.ticks > tidal::MAX_HEADLESS_TICKS
                || opts.ticks.saturating_mul(count as u64) > tidal::MAX_CELL_STEPS)
        {
            return Err(CliError(
                "Tidal headless work is limited to 50000 ticks and 200 million cell-steps".into(),
            ));
        }
    }

    if opts.checkpoint_in.is_some() || opts.checkpoint_out.is_some() {
        if (!headless && !desktop) || diagnose || opts.gpu || opts.detail != 1 {
            return Err(CliError(
                "world checkpoints require CPU --headless or --desktop mode".into(),
            ));
        }
        if opts.checkpoint_in.is_some() && (opts.seed.is_some() || size_set) {
            return Err(CliError(
                "--checkpoint-in already defines the seed and field size".into(),
            ));
        }
        if opts.checkpoint_in.is_none()
            && opts.width.saturating_mul(opts.height) > crate::checkpoint::MAX_CELLS
        {
            return Err(CliError(
                "--checkpoint-out requested for a field above the archive budget".into(),
            ));
        }
    }
    if desktop {
        if headless || diagnose || opts.gpu || opts.detail != 1 {
            return Err(CliError(
                "--desktop is separate from headless GPU diagnostics and detail modes".into(),
            ));
        }
        if opts.width.saturating_mul(opts.height) > 512 * 288
            || opts.width > 2048
            || opts.height > 2048
        {
            return Err(CliError(
                "--desktop supports up to 147456 cells and 2048 cells per axis".into(),
            ));
        }
    } else if opts.desktop_frames.is_some() || opts.pace.is_some() {
        return Err(CliError("--frames and --pace require --desktop".into()));
    }

    if opts.census {
        if !headless || diagnose {
            return Err(CliError(
                "--census requires --headless and cannot be used with --gpu-diagnose".into(),
            ));
        }
        if opts.width.saturating_mul(opts.height) > MAX_CENSUS_CELLS {
            return Err(CliError(format!(
                "--census supports up to {MAX_CENSUS_CELLS} reported cells"
            )));
        }
    }

    Ok(if diagnose {
        Command::GpuDiagnose(opts)
    } else if desktop {
        Command::Desktop(opts)
    } else if headless {
        Command::Headless(opts)
    } else {
        Command::Interactive(opts)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(args: &[&str]) -> Result<Command, CliError> {
        parse(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn no_args_is_interactive_with_defaults() {
        assert_eq!(p(&[]).unwrap(), Command::Interactive(Options::default()));
    }

    #[test]
    fn parses_headless_run() {
        let cmd = p(&[
            "--headless",
            "--seed",
            "0xff",
            "-t",
            "50",
            "--size=64x32",
            "--json",
        ])
        .unwrap();
        match cmd {
            Command::Headless(o) => {
                assert_eq!(o.seed, Some(255));
                assert_eq!(o.ticks, 50);
                assert_eq!((o.width, o.height), (64, 32));
                assert!(o.json);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn rejects_garbage() {
        assert!(p(&["--seed", "banana"]).is_err());
        assert!(p(&["--size", "10x10"]).is_err());
        assert!(p(&["--wat"]).is_err());
        assert!(p(&["--ticks"]).is_err());
    }

    #[test]
    fn help_and_version() {
        assert_eq!(p(&["-h"]).unwrap(), Command::Help);
        assert_eq!(p(&["--version"]).unwrap(), Command::Version);
    }

    #[test]
    fn desktop_mode_checks_frame_and_field_limits() {
        assert!(matches!(
            p(&["--desktop", "--seed", "7", "--frames", "8"]).unwrap(),
            Command::Desktop(Options {
                seed: Some(7),
                desktop_frames: Some(8),
                ..
            })
        ));
        assert!(p(&["--frames", "8"]).is_err());
        assert!(p(&["--desktop", "--frames", "0"]).is_err());
        assert!(p(&["--desktop", "--headless"]).is_err());
        assert!(p(&["--desktop", "--size", "512x289"]).is_err());
    }
    #[test]
    fn adaptive_pace_has_explicit_bounded_presets() {
        assert!(matches!(
            p(&["--desktop", "--pace", "quiet"]).unwrap(),
            Command::Desktop(Options {
                pace: Some(DesktopPace::Quiet),
                ..
            })
        ));
        assert!(p(&["--desktop", "--pace", "unlimited"]).is_err());
        assert!(p(&["--headless", "--pace", "rapid"]).is_err());
    }

    #[test]
    fn gpu_resident_mode_cannot_publish_stale_cpu_inspection() {
        assert!(matches!(
            p(&["--desktop", "--resident", "--seed", "17"]).unwrap(),
            Command::Desktop(Options { resident: true, .. })
        ));
        assert!(p(&["--resident"]).is_err());
        for flags in [
            &["--headless"][..],
            &["--tidal"],
            &["--atlas-out", "atlas.json"],
            &["--checkpoint-in", "world.json"],
            &["--checkpoint-out", "world.json"],
        ] {
            let mut args = vec!["--desktop", "--resident"];
            args.extend_from_slice(flags);
            assert!(
                p(&args).is_err(),
                "unexpected resident compatibility: {flags:?}"
            );
        }
    }

    #[test]
    fn atlas_export_is_explicit_and_lenia_only() {
        assert!(matches!(
            p(&["--desktop", "--atlas-out", "a.json"]).unwrap(),
            Command::Desktop(Options {
                atlas_out: Some(_),
                ..
            })
        ));
        for args in [
            &["--headless", "--atlas-out", "a.json"][..],
            &["--desktop", "--atlas-out", "a.json", "--tidal"],
            &["--desktop", "--tidal", "--atlas-out", "a.json"],
        ] {
            assert!(p(args).is_err(), "{args:?}");
        }
    }
}
