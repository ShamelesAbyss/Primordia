use anyhow::Result;
use crossterm::{
    cursor,
    event::{
        self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
        MouseButton, MouseEvent, MouseEventKind,
    },
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use primordia::bestiary::Bestiary;
use primordia::chronicle::Chronicle;
use primordia::cli::{self, Command, Options};
use primordia::genome::GenomeVault;
use primordia::gpu;
use primordia::headless;
use primordia::ui::{
    brush::{self, Brush},
    color::{ColorDepth, Rgb},
    export,
    field::{self, Effects, FrameWidget, RenderInput, RenderMode, Renderer, Tint},
    help,
    palette::{Palette, PaletteChoice},
    ring::{sparkline_bars, Ring},
};
use primordia::World;
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph, Sparkline},
    Frame, Terminal,
};
use std::{
    io,
    path::Path,
    time::{Duration, Instant},
};

/// Base simulation rate at 1.0x speed.
const BASE_TICKS_PER_SEC: f64 = 30.0;
/// Target time between rendered frames.
const RENDER_STEP: Duration = Duration::from_millis(33);
/// Wall-clock budget for simulation work per loop iteration, so input and
/// rendering stay responsive even when a single step is slow.
const SIM_BUDGET: Duration = Duration::from_millis(22);
const SPEEDS: [f64; 6] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
const HISTORY: usize = 200;

fn main() -> Result<()> {
    let command = match cli::parse(std::env::args().skip(1)) {
        Ok(command) => command,
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(2);
        }
    };

    let opts = match command {
        Command::Help => {
            print!("{}", cli::USAGE);
            return Ok(());
        }
        Command::Version => {
            println!("primordia {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Command::Headless(opts) => {
            if let Some(plan) = opts.survey_plan() {
                let summary = plan.run()?;
                if opts.json {
                    println!("{}", serde_json::to_string(&summary)?);
                } else {
                    println!("{}", summary.human());
                }
                return Ok(());
            }
            if let Some(transport) = opts.tidal {
                let seed = opts.seed.unwrap_or_else(primordia::tidal::seed_from_clock);
                let mut field =
                    primordia::tidal::Field::seeded(seed, opts.width, opts.height, transport)?;
                let emit = |r: primordia::tidal::Observation| -> Result<()> {
                    if opts.json {
                        println!("{}", serde_json::to_string(&r)?);
                    } else {
                        println!("{}", r.human());
                    }
                    Ok(())
                };
                let mut moved = 0.0;
                while field.tick() < opts.ticks {
                    moved = field.step();
                    if opts.report_every > 0
                        && field.tick().is_multiple_of(opts.report_every)
                        && field.tick() < opts.ticks
                    {
                        emit(field.observe(moved))?;
                    }
                }
                emit(field.observe(moved))?;
                return Ok(());
            }
            let emit = |report: &headless::Report| {
                if opts.json {
                    println!("{}", serde_json::to_string(report).unwrap_or_default());
                } else {
                    println!("{}", report.human());
                }
            };
            let world = if let Some(path) = &opts.checkpoint_in {
                headless::resume(primordia::checkpoint::load(path)?, &opts, emit)?
            } else {
                headless::run(&opts, emit)
            };
            if let Some(path) = &opts.checkpoint_out {
                primordia::checkpoint::save_new(path, &world)?;
            }
            return Ok(());
        }
        Command::Desktop(opts) => {
            #[cfg(feature = "desktop")]
            return primordia::desktop::run(&opts);
            #[cfg(not(feature = "desktop"))]
            {
                let _ = opts;
                anyhow::bail!("Darkfield needs a build with --features desktop");
            }
        }
        Command::GpuDiagnose(opts) => {
            let ok = primordia::diagnose::run(&opts);
            std::process::exit(if ok { 0 } else { 1 });
        }
        Command::Interactive(opts) => opts,
    };

    // Restore the terminal before the panic message is printed, otherwise it
    // is swallowed by the alternate screen and the shell is left in raw mode.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal();
        default_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let result = run(&mut terminal, &opts);

    restore_terminal();
    terminal.show_cursor()?;

    result
}

fn restore_terminal() {
    let _ = disable_raw_mode();
    let _ = execute!(
        io::stdout(),
        DisableMouseCapture,
        LeaveAlternateScreen,
        cursor::Show
    );
}

struct App {
    world: World,
    cpu_scratch: primordia::world::CpuScratch,
    chronicle: Chronicle,
    bestiary: Bestiary,
    genome_vault: GenomeVault,
    status_note: String,
    gpu_live_enabled: bool,
    #[cfg(feature = "gpu")]
    gpu: Option<gpu::GpuSim>,
    /// Adaptive number of ticks per GPU submission.
    gpu_batch: u32,
    /// Smoothed wall time of the last GPU batch, ms.
    gpu_ms: f64,
    /// GPU detail factor currently simulated (1 = same grid as CPU).
    gpu_detail: usize,
    /// Let the app pick the detail factor from measured GPU headroom.
    gpu_detail_auto: bool,
    detail_field: Option<primordia::detail::DetailField>,
    /// (window start, ticks simulated, GPU seconds spent) for auto quality.
    detail_window: (Instant, u64, f64),
    /// Smoothed CPU cost per tick, ms (for the GPU-worth-it check).
    cpu_tick_ms: f64,
    /// User re-enabled the GPU after an automatic CPU fallback.
    gpu_forced: bool,
    extinction_ticks: u64,
    extinction_threshold: u64,
    extinction_rebirths: u64,

    // UI state
    mode: RenderMode,
    renderer: Renderer,
    palette_choice: PaletteChoice,
    palette: Palette,
    depth: ColorDepth,
    paused: bool,
    speed_idx: usize,
    step_debt: f64,
    brush: Brush,
    show_help: bool,
    show_telemetry: bool,
    mass_hist: Ring<f32>,
    entropy_hist: Ring<f32>,
    motion_hist: Ring<f32>,
    canvas: Rect,
    started: Instant,
    tps: f64,
    tps_window: (Instant, u64),
    /// Hook: optional universe name/status line (multiverse module).
    universe_line: Option<String>,
    /// Hook: optional backdrop tint field, `world.w * world.h` values 0..1.
    tint: Option<(Vec<f32>, Rgb)>,
}

fn run(terminal: &mut Terminal<CrosstermBackend<io::Stdout>>, opts: &Options) -> Result<()> {
    let chronicle = Chronicle::load_or_new();
    let bestiary = Bestiary::load_or_new();
    let genome_vault = GenomeVault::load_or_new();
    let world = match opts.seed {
        Some(seed) => World::from_seed(seed, 132, 72, chronicle.suggest_bias()),
        None => World::new(132, 72, chronicle.suggest_bias()),
    };
    let status_note = format!(
        "{}  {}  {}",
        chronicle.status(),
        bestiary.status(),
        genome_vault.status(),
    );
    let palette_choice = PaletteChoice::Auto;
    let palette = Palette::build(
        palette_choice.resolve(world.seed),
        world.seed,
        world.channels,
    );

    let mut app = App {
        cpu_scratch: primordia::world::CpuScratch::default(),
        world,
        chronicle,
        bestiary,
        genome_vault,
        status_note,
        gpu_live_enabled: false,
        #[cfg(feature = "gpu")]
        gpu: None,
        gpu_batch: 4,
        gpu_ms: 0.0,
        gpu_detail: 1,
        gpu_detail_auto: true,
        detail_field: None,
        detail_window: (Instant::now(), 0, 0.0),
        cpu_tick_ms: 0.0,
        gpu_forced: false,
        extinction_ticks: 0,
        extinction_threshold: 1000,
        extinction_rebirths: 0,
        mode: RenderMode::HiRes,
        renderer: Renderer::new(Effects::default()),
        palette_choice,
        palette,
        depth: ColorDepth::detect(),
        paused: false,
        speed_idx: 2,
        step_debt: 0.0,
        brush: Brush::default(),
        show_help: false,
        show_telemetry: true,
        mass_hist: Ring::new(HISTORY),
        entropy_hist: Ring::new(HISTORY),
        motion_hist: Ring::new(HISTORY),
        canvas: Rect::default(),
        started: Instant::now(),
        tps: 0.0,
        tps_window: (Instant::now(), 0),
        universe_line: None,
        tint: None,
    };

    let mut last_loop = Instant::now();
    let mut next_render = Instant::now();

    loop {
        // Input: drain everything that is pending without blocking.
        while event::poll(Duration::ZERO)? {
            match event::read()? {
                Event::Key(key) if key.kind == KeyEventKind::Press => {
                    if app.handle_key(key)? {
                        return Ok(());
                    }
                }
                Event::Mouse(mouse) => app.handle_mouse(mouse),
                _ => {}
            }
        }

        // Simulation: accumulate fractional steps at the chosen speed and
        // spend at most SIM_BUDGET of wall time on them per iteration.
        let now = Instant::now();
        let dt = now.duration_since(last_loop).as_secs_f64();
        last_loop = now;
        if !app.paused {
            let rate = BASE_TICKS_PER_SEC * SPEEDS[app.speed_idx];
            app.step_debt = (app.step_debt + dt * rate).min(rate * 0.25 + 1.0);
            let sim_start = Instant::now();
            if app.gpu_live_enabled {
                // GPU: one batched submission (one readback) per iteration.
                let n = (app.step_debt.floor() as u32).min(app.gpu_batch);
                if n > 0 {
                    let done = app.advance(n)?;
                    app.step_debt -= done as f64;
                    let took = sim_start.elapsed();
                    app.tune_gpu_batch(took);
                    app.tune_gpu_detail(done, took, rate);
                }
            } else {
                let mut steps = 0u32;
                while app.step_debt >= 1.0 && sim_start.elapsed() < SIM_BUDGET {
                    app.step_once()?;
                    app.step_debt -= 1.0;
                    steps += 1;
                }
                if steps > 0 {
                    let ms = sim_start.elapsed().as_secs_f64() * 1000.0 / steps as f64;
                    app.cpu_tick_ms = if app.cpu_tick_ms == 0.0 {
                        ms
                    } else {
                        app.cpu_tick_ms * 0.9 + ms * 0.1
                    };
                }
            }
        }
        app.update_tps();

        if Instant::now() >= next_render {
            terminal.draw(|frame| app.draw(frame))?;
            next_render = Instant::now() + RENDER_STEP;
        }

        // Idle until the next frame or input, whichever comes first.
        if app.paused || app.step_debt < 1.0 {
            let wait = next_render
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(10));
            event::poll(wait)?;
        }
    }
}

impl App {
    fn update_tps(&mut self) {
        let (start, tick0) = self.tps_window;
        let elapsed = start.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            self.tps = self.world.tick.saturating_sub(tick0) as f64 / elapsed;
            self.tps_window = (Instant::now(), self.world.tick);
        }
    }

    fn save_all(&mut self) -> Result<()> {
        self.chronicle.save()?;
        self.bestiary.save()?;
        self.genome_vault.save()?;
        Ok(())
    }

    fn reseed_new_world(&mut self) {
        for _ in 0..5 {
            self.world.seed_life();
        }
        self.world.refresh_motion_baseline();
    }

    fn vault_line(&self) -> String {
        format!(
            "{}  {}  {}",
            self.chronicle.status(),
            self.bestiary.status(),
            self.genome_vault.status()
        )
    }

    /// Returns `Ok(true)` when the app should quit.
    fn handle_key(&mut self, key: KeyEvent) -> Result<bool> {
        if self.show_help {
            match key.code {
                KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('h') => {
                    self.show_help = false;
                    return Ok(false);
                }
                KeyCode::Char('q') => {}
                _ => {
                    self.show_help = false;
                    return Ok(false);
                }
            }
        }

        let (w, h) = (self.world.w, self.world.h);
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => {
                let record = self.world.chronicle_record("quit_autosave");
                self.chronicle.record(record.clone());

                if self.bestiary.consider(&record)?.is_some() {
                    let _ = self
                        .genome_vault
                        .save_snapshot(&self.world.genome_snapshot("bestiary_quit_autosave"))?;
                }

                self.save_all()?;
                return Ok(true);
            }
            KeyCode::Char('s') => {
                let record = self.world.chronicle_record("manual_save");
                self.chronicle.record(record.clone());

                let discovery = self.bestiary.consider(&record)?;
                let genome_id = self
                    .genome_vault
                    .save_snapshot(&self.world.genome_snapshot("manual_save"))?;

                self.save_all()?;

                self.status_note = if let Some(note) = discovery {
                    format!("{} genome={}", note, genome_id)
                } else {
                    format!("saved genome={}  {}", genome_id, self.vault_line())
                };
            }
            KeyCode::Char('r') => {
                let record = self.world.chronicle_record("rebirth");
                self.chronicle.record(record.clone());

                let discovery = self.bestiary.consider(&record)?;
                if discovery.is_some() {
                    let _ = self
                        .genome_vault
                        .save_snapshot(&self.world.genome_snapshot("bestiary_rebirth"))?;
                }

                self.save_all()?;

                self.world = World::new(w, h, self.chronicle.suggest_bias());

                self.status_note = if let Some(note) = discovery {
                    format!("{}  {}", note, self.genome_vault.status())
                } else {
                    format!("reborn {}", self.vault_line())
                };
            }
            KeyCode::Char('l') => match self.genome_vault.load_random_snapshot()? {
                Some((genome_id, snapshot)) => {
                    self.world = World::from_genome_snapshot(snapshot, w, h);
                    self.status_note =
                        format!("loaded genome={}  {}", genome_id, self.vault_line());
                }
                None => {
                    self.status_note = "no saved genomes yet, press s to save one first".into();
                }
            },
            KeyCode::Char('L') => match self.genome_vault.load_best_snapshot()? {
                Some((genome_id, snapshot)) => {
                    self.world = World::from_genome_snapshot(snapshot, w, h);
                    self.status_note =
                        format!("loaded best genome={}  {}", genome_id, self.vault_line());
                }
                None => {
                    self.status_note = "no saved genomes yet, press s to save one first".into();
                }
            },
            KeyCode::Char('m') => {
                let current = self.world.genome_snapshot("mutated_current_source");
                let child_snapshot = self.genome_vault.mutated_current_snapshot(&current)?;
                let child_id = self.genome_vault.save_snapshot(&child_snapshot)?;

                self.world = World::from_genome_snapshot(child_snapshot, w, h);
                self.reseed_new_world();
                self.save_all()?;

                self.status_note = format!("mutated current={}  {}", child_id, self.vault_line());
            }
            KeyCode::Char('n') => match self.genome_vault.mutated_best_snapshot()? {
                Some((parent_id, child_snapshot)) => {
                    let child_id = self.genome_vault.save_snapshot(&child_snapshot)?;
                    self.world = World::from_genome_snapshot(child_snapshot, w, h);
                    self.reseed_new_world();
                    self.save_all()?;

                    self.status_note = format!(
                        "spawned mutation={} parent={} {}",
                        child_id,
                        parent_id,
                        self.genome_vault.status(),
                    );
                }
                None => {
                    self.status_note = "no genome available to mutate yet, press s first".into();
                }
            },
            KeyCode::Char('b') => match self.genome_vault.breed_best_two()? {
                Some((parent_a, parent_b, child_snapshot)) => {
                    let child_id = self.genome_vault.save_snapshot(&child_snapshot)?;
                    self.world = World::from_genome_snapshot(child_snapshot, w, h);
                    self.reseed_new_world();
                    self.save_all()?;

                    self.status_note = format!(
                        "bred elite hybrid={} parents={} + {} {}",
                        child_id,
                        parent_a,
                        parent_b,
                        self.genome_vault.status(),
                    );
                }
                None => {
                    self.status_note = "need at least two saved genomes before breeding".into();
                }
            },
            KeyCode::Char('B') => match self.genome_vault.breed_random_two()? {
                Some((parent_a, parent_b, child_snapshot)) => {
                    let child_id = self.genome_vault.save_snapshot(&child_snapshot)?;
                    self.world = World::from_genome_snapshot(child_snapshot, w, h);
                    self.reseed_new_world();
                    self.save_all()?;

                    self.status_note = format!(
                        "bred random hybrid={} parents={} + {} {}",
                        child_id,
                        parent_a,
                        parent_b,
                        self.genome_vault.status(),
                    );
                }
                None => {
                    self.status_note = "need at least two saved genomes before breeding".into();
                }
            },
            KeyCode::Char('g') => self.toggle_gpu(),
            KeyCode::Char('G') => self.cycle_gpu_detail(),

            // --- time ---
            KeyCode::Char(' ') => {
                self.paused = !self.paused;
                self.step_debt = 0.0;
                self.status_note = if self.paused {
                    "paused  (. to single-step, space to resume)".into()
                } else {
                    "resumed".into()
                };
            }
            KeyCode::Char('.') => {
                if self.paused {
                    self.step_once()?;
                    self.status_note = format!("stepped to tick {}", self.world.tick);
                } else {
                    self.status_note = "single-step works while paused (space)".into();
                }
            }
            KeyCode::Char('+') | KeyCode::Char('=') => {
                self.speed_idx = (self.speed_idx + 1).min(SPEEDS.len() - 1);
                self.status_note = format!("sim speed {}x", fmt_speed(SPEEDS[self.speed_idx]));
            }
            KeyCode::Char('-') | KeyCode::Char('_') => {
                self.speed_idx = self.speed_idx.saturating_sub(1);
                self.status_note = format!("sim speed {}x", fmt_speed(SPEEDS[self.speed_idx]));
            }

            // --- vision ---
            KeyCode::Char('v') => {
                self.mode = self.mode.next();
                self.status_note = format!("view: {}", self.mode.name());
            }
            KeyCode::Char('P') => {
                self.palette_choice = self.palette_choice.next();
                let label = match self.palette_choice {
                    PaletteChoice::Auto => format!(
                        "auto ({})",
                        self.palette_choice.resolve(self.world.seed).name()
                    ),
                    PaletteChoice::Fixed(s) => s.name().to_string(),
                };
                self.status_note = format!("palette: {label}");
            }
            KeyCode::Char('T') => {
                self.renderer.fx.trails = !self.renderer.fx.trails;
                self.status_note = format!("motion trails {}", on_off(self.renderer.fx.trails));
            }
            KeyCode::Char('x') => {
                let on = !(self.renderer.fx.relief && self.renderer.fx.bloom);
                self.renderer.fx.relief = on;
                self.renderer.fx.bloom = on;
                self.renderer.shed = 0;
                self.status_note = format!("relief + bloom {}", on_off(on));
            }
            KeyCode::Char('D') => {
                self.renderer.fx.backdrop = !self.renderer.fx.backdrop;
                self.status_note =
                    format!("deep-sea backdrop {}", on_off(self.renderer.fx.backdrop));
            }
            KeyCode::Char('C') => {
                self.depth = self.depth.toggle();
                self.status_note = format!("color depth {}", self.depth.name());
            }
            KeyCode::Char('t') => self.show_telemetry = !self.show_telemetry,
            KeyCode::Char('p') => self.export_snapshot(),
            KeyCode::Char('?') | KeyCode::Char('h') => self.show_help = true,

            // --- brush ---
            KeyCode::Char('c') => {
                self.brush.cycle(self.world.channels);
                self.status_note = format!("brush {}", self.brush_label());
            }
            KeyCode::Char('[') => self.brush.shrink(),
            KeyCode::Char(']') => self.brush.grow(),
            KeyCode::Char(d) if d.is_ascii_digit() => {
                self.status_note = if self.brush.select_digit(d, self.world.channels) {
                    format!("brush {}", self.brush_label())
                } else {
                    format!("no channel {d} in this universe")
                };
            }
            _ => {}
        }
        Ok(false)
    }

    fn handle_mouse(&mut self, m: MouseEvent) {
        if self.show_help {
            return;
        }
        match m.kind {
            MouseEventKind::ScrollUp => self.brush.grow(),
            MouseEventKind::ScrollDown => self.brush.shrink(),
            MouseEventKind::Down(button) | MouseEventKind::Drag(button) => {
                let Some((fx, fy)) = field::screen_to_field(
                    m.column,
                    m.row,
                    self.canvas,
                    self.mode,
                    self.world.w,
                    self.world.h,
                ) else {
                    return;
                };
                let aspect = self.mode.pixel_aspect();
                match button {
                    MouseButton::Left => {
                        let brush = self.brush;
                        let mut rng = rand::thread_rng();
                        brush::paint(&mut self.world, fx, fy, &brush, aspect, || {
                            rand::Rng::gen::<f32>(&mut rng)
                        });
                    }
                    MouseButton::Right => {
                        brush::erase(&mut self.world, fx, fy, self.brush.radius, aspect);
                    }
                    MouseButton::Middle => {}
                }
            }
            _ => {}
        }
    }

    fn engine_label(&self) -> String {
        if self.gpu_live_enabled {
            format!(
                "GPU {}x{} b{} {:.1}ms",
                self.gpu_detail,
                if self.gpu_detail_auto { "a" } else { "" },
                self.gpu_batch,
                self.gpu_ms
            )
        } else {
            "CPU".to_string()
        }
    }

    fn brush_label(&self) -> String {
        format!(
            "{} r={}",
            self.world.channel_display_name(self.brush.channel),
            self.brush.radius as u32
        )
    }

    fn export_snapshot(&mut self) {
        match export::write_snapshot(
            Path::new(export::SNAPSHOT_DIR),
            &self.world,
            &self.palette,
            &self.renderer.frame,
        ) {
            Ok((ans, ppm)) => {
                self.status_note = format!("snapshot {} + {}", ans.display(), ppm.display());
            }
            Err(err) => self.status_note = format!("snapshot failed: {err}"),
        }
    }

    /// Advance the simulation by one tick (CPU or GPU), including extinction
    /// recovery and telemetry sampling.
    fn step_once(&mut self) -> Result<()> {
        self.advance(1).map(|_| ())
    }

    /// Advance by up to `n` ticks. The GPU runs them as one batch; the CPU
    /// runs exactly one tick per call. Returns ticks performed.
    fn advance(&mut self, n: u32) -> Result<u32> {
        let done = if self.gpu_live_enabled {
            self.gpu_advance(n.max(1))
        } else {
            self.world.step_with_scratch(&mut self.cpu_scratch);
            1
        };

        self.mass_hist.push(self.world.mass());
        self.entropy_hist.push(self.world.entropy_score);
        self.motion_hist.push(self.world.motion_score);

        if self.world.is_extinct() {
            self.extinction_ticks = self.extinction_ticks.saturating_add(done as u64);
        } else {
            self.extinction_ticks = 0;
        }

        if self.extinction_ticks >= self.extinction_threshold {
            self.recover_from_extinction()?;
        }
        Ok(done)
    }

    /// Grow or shrink the GPU batch so one submission stays inside the
    /// simulation budget (keeps input responsive, avoids driver timeouts).
    fn tune_gpu_batch(&mut self, took: Duration) {
        let ms = took.as_secs_f64() * 1000.0;
        self.gpu_ms = if self.gpu_ms == 0.0 {
            ms
        } else {
            self.gpu_ms * 0.8 + ms * 0.2
        };
        let budget = SIM_BUDGET.as_secs_f64() * 1000.0;
        // A single tick this slow risks driver watchdog resets; step down.
        if self.gpu_batch == 1 && ms > 500.0 && self.gpu_detail > 1 {
            let k = self.gpu_detail - 1;
            self.set_gpu_detail(k, "tick too heavy for this GPU");
            return;
        }
        if ms > budget {
            // Shrink in proportion so one slow batch is never repeated.
            let scaled = (self.gpu_batch as f64 * budget / ms).floor() as u32;
            self.gpu_batch = scaled.clamp(1, (self.gpu_batch * 3 / 4).max(1));
        } else if ms < budget * 0.5 {
            self.gpu_batch = (self.gpu_batch + self.gpu_batch / 4 + 1).min(gpu::MAX_BATCH);
        }
    }

    /// Auto quality: raise detail while the GPU has headroom at the current
    /// speed, drop it as soon as the simulation falls behind.
    fn tune_gpu_detail(&mut self, done: u32, took: Duration, rate: f64) {
        let (start, ticks, secs) = self.detail_window;
        self.detail_window = (start, ticks + done as u64, secs + took.as_secs_f64());
        if start.elapsed() < Duration::from_secs(2) {
            return;
        }
        let (_, ticks, secs) = self.detail_window;
        self.detail_window = (Instant::now(), 0, 0.0);
        if !self.gpu_detail_auto || ticks == 0 {
            return;
        }
        let gpu_tick_ms = secs * 1000.0 / ticks as f64;
        // A GPU that is slower than this machine's CPU (software rasterizer,
        // weak iGPU, power-saving state) is not worth using at 1x.
        if self.gpu_detail == 1
            && !self.gpu_forced
            && self.cpu_tick_ms > 0.0
            && gpu_tick_ms > self.cpu_tick_ms * 1.25
        {
            self.gpu_live_enabled = false;
            self.detail_field = None;
            self.gpu_forced = true;
            self.status_note = format!(
                "GPU slower than CPU here ({gpu_tick_ms:.1} vs {:.1} ms/tick): back on CPU. g forces GPU",
                self.cpu_tick_ms
            );
            return;
        }
        // Fraction of wall time the GPU path would need at the target rate.
        let load = secs / ticks as f64 * rate;
        let max_k = self.max_gpu_detail();
        let k = self.gpu_detail;
        let next_cost = (((k + 1) * (k + 1) * (k + 1) * (k + 1)) as f64) / ((k * k * k * k) as f64);
        if load > 0.75 && k > 1 {
            self.set_gpu_detail(k - 1, "auto: GPU saturated");
        } else if k < max_k && load * next_cost < 0.45 {
            self.set_gpu_detail(k + 1, "auto: GPU headroom");
        }
    }

    #[cfg(feature = "gpu")]
    fn max_gpu_detail(&self) -> usize {
        self.gpu
            .as_ref()
            .map_or(1, |g| g.max_detail_for(&self.world))
    }

    #[cfg(not(feature = "gpu"))]
    fn max_gpu_detail(&self) -> usize {
        1
    }

    fn set_gpu_detail(&mut self, k: usize, why: &str) {
        let k = k.clamp(1, self.max_gpu_detail());
        if k != self.gpu_detail {
            self.gpu_detail = k;
            self.detail_field = None;
            // Probe the new cost with single ticks before batching up.
            self.gpu_batch = 1;
        }
        let mode = if self.gpu_detail_auto {
            "auto"
        } else {
            "fixed"
        };
        self.status_note = format!(
            "GPU detail {k}x ({mode}): {}x{} sim grid  {why}",
            self.world.w * k,
            self.world.h * k
        );
    }

    /// `G`: auto -> 1x -> 2x -> 3x -> auto.
    fn cycle_gpu_detail(&mut self) {
        if !self.gpu_live_enabled {
            self.status_note = "GPU detail needs GPU mode (press g first)".into();
            return;
        }
        let max_k = self.max_gpu_detail();
        if self.gpu_detail_auto {
            self.gpu_detail_auto = false;
            self.set_gpu_detail(1, "");
        } else if self.gpu_detail < max_k {
            let k = self.gpu_detail + 1;
            self.set_gpu_detail(k, "");
        } else {
            self.gpu_detail_auto = true;
            let k = self.gpu_detail;
            self.set_gpu_detail(k, "adapts to headroom");
        }
    }

    #[cfg(not(feature = "gpu"))]
    fn toggle_gpu(&mut self) {
        self.gpu_live_enabled = false;
        self.status_note =
            "GPU unavailable: this build has no GPU support (cargo build --release --features gpu)"
                .to_string();
    }

    #[cfg(feature = "gpu")]
    fn toggle_gpu(&mut self) {
        if self.gpu_live_enabled {
            self.gpu_live_enabled = false;
            self.detail_field = None;
            self.gpu_detail = 1;
            self.status_note = "CPU RAYON MODE: GPU engine parked (state kept in sync)".into();
            return;
        }
        if self.gpu.is_none() {
            match gpu::GpuSim::new() {
                Ok(sim) => self.gpu = Some(sim),
                Err(err) => {
                    self.status_note = format!("GPU unavailable: {err}; staying on CPU");
                    return;
                }
            }
        }
        self.gpu_live_enabled = true;
        self.gpu_batch = 4;
        self.gpu_detail = 1;
        self.detail_window = (Instant::now(), 0, 0.0);
        let label = self
            .gpu
            .as_ref()
            .map(|g| g.adapter_label())
            .unwrap_or_default();
        self.status_note = format!("GPU MODE: {label}, resident state, batched ticks");
    }

    #[cfg(not(feature = "gpu"))]
    fn gpu_advance(&mut self, _n: u32) -> u32 {
        self.gpu_live_enabled = false;
        self.world.step_with_scratch(&mut self.cpu_scratch);
        1
    }

    #[cfg(feature = "gpu")]
    fn gpu_advance(&mut self, n: u32) -> u32 {
        let Some(sim) = self.gpu.as_mut() else {
            self.gpu_live_enabled = false;
            self.world.step_with_scratch(&mut self.cpu_scratch);
            return 1;
        };
        // Work on a copy-free basis: on failure the CPU state is still the
        // last good readback, so falling back never corrupts the field.
        match sim.advance_detailed(&mut self.world, &mut self.detail_field, self.gpu_detail, n) {
            Ok(done) => done,
            Err(err) => {
                self.gpu_live_enabled = false;
                // Drop the device entirely; a fresh one is created on next g.
                self.gpu = None;
                self.detail_field = None;
                self.gpu_detail = 1;
                self.status_note = format!("GPU fault: {err}; switched to CPU");
                self.world.step_with_scratch(&mut self.cpu_scratch);
                1
            }
        }
    }

    fn recover_from_extinction(&mut self) -> Result<()> {
        let record = self.world.chronicle_record("extinction_resuscitation");
        self.chronicle.record(record.clone());

        let discovery = self.bestiary.consider(&record)?;
        if discovery.is_some() {
            let _ = self.genome_vault.save_snapshot(
                &self
                    .world
                    .genome_snapshot("bestiary_extinction_resuscitation"),
            )?;
        }

        self.extinction_rebirths = self.extinction_rebirths.saturating_add(1);

        let recovery_cause;

        if let Some((parent_id, child_snapshot)) = self.genome_vault.mutated_best_snapshot()? {
            let child_id = self.genome_vault.save_snapshot(&child_snapshot)?;
            self.world.inject_genome_snapshot(child_snapshot);

            recovery_cause = format!(
                "memory mutation injection child={} parent={}",
                child_id, parent_id
            );
        } else if let Some((parent_a, parent_b, child_snapshot)) =
            self.genome_vault.breed_best_two()?
        {
            let child_id = self.genome_vault.save_snapshot(&child_snapshot)?;
            self.world.inject_genome_snapshot(child_snapshot);

            recovery_cause = format!(
                "hybrid memory injection child={} parents={}+{}",
                child_id, parent_a, parent_b
            );
        } else if let Some((genome_id, snapshot)) = self.genome_vault.load_best_snapshot()? {
            self.world.inject_genome_snapshot(snapshot);

            recovery_cause = format!("best genome injection genome={}", genome_id);
        } else {
            self.world = World::new(self.world.w, self.world.h, self.chronicle.suggest_bias());
            for _ in 0..8 {
                self.world.seed_life();
            }
            self.world.refresh_motion_baseline();

            recovery_cause = "fresh memory-biased rebirth".to_string();
        }

        self.extinction_ticks = 0;

        self.save_all()?;

        self.status_note = if let Some(note) = discovery {
            format!(
                "CAUSE=EXTINCTION RECOVERY #{}  {}  {}  {}",
                self.extinction_rebirths,
                recovery_cause,
                note,
                self.genome_vault.status(),
            )
        } else {
            format!(
                "CAUSE=EXTINCTION RECOVERY #{}  {}  runs={}  {}",
                self.extinction_rebirths,
                recovery_cause,
                self.chronicle.total_runs_recorded,
                self.vault_line(),
            )
        };
        Ok(())
    }

    fn ensure_palette(&mut self) {
        let scheme = self.palette_choice.resolve(self.world.seed);
        if !self
            .palette
            .matches(scheme, self.world.seed, self.world.channels)
        {
            self.palette = Palette::build(scheme, self.world.seed, self.world.channels);
        }
    }

    fn draw(&mut self, frame: &mut Frame) {
        let area = frame.size();
        let compact = area.height < 30 || area.width < 90;
        let header_lines = if compact { 3 } else { 5 } + self.universe_line.is_some() as u16;
        let telemetry_h = if self.show_telemetry && area.height >= 20 {
            4
        } else {
            0
        };

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(header_lines + 2),
                Constraint::Length(telemetry_h),
                Constraint::Min(4),
                Constraint::Length(1),
            ])
            .split(area);

        let field_block = Block::default()
            .borders(Borders::ALL)
            .title(Span::styled(
                format!(
                    " Living Field · {} · {} ",
                    self.mode.name(),
                    self.palette.scheme.name()
                ),
                Style::default().fg(Color::Gray),
            ))
            .border_style(Style::default().fg(Color::DarkGray));
        let canvas = field_block.inner(chunks[2]);
        self.canvas = canvas;

        // Grow the field to cover the canvas at the mode's resolution.
        let (fw, fh) = self
            .mode
            .field_size(canvas.width as usize, canvas.height as usize);
        self.world.resize(fw, fh);
        self.ensure_palette();

        // Render the field first so the header can report its cost.
        let tint = self.tint.as_ref().and_then(|(field, color)| {
            (field.len() == self.world.w * self.world.h).then_some(Tint {
                field,
                color: *color,
            })
        });
        let input = RenderInput {
            world: &self.world,
            mode: self.mode,
            palette: &self.palette,
            tint,
            time: self.started.elapsed().as_secs_f32(),
        };
        self.renderer
            .render(&input, canvas.width as usize, canvas.height as usize);

        frame.render_widget(self.header(compact, chunks[0].width), chunks[0]);
        if telemetry_h > 0 {
            self.draw_telemetry(frame, chunks[1]);
        }
        frame.render_widget(field_block, chunks[2]);
        frame.render_widget(
            FrameWidget {
                frame: &self.renderer.frame,
                depth: self.depth,
            },
            canvas,
        );
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                help::HINT,
                Style::default().fg(Color::DarkGray),
            ))),
            chunks[3],
        );

        if self.show_help {
            self.draw_help(frame, area);
        }
    }

    fn header(&self, compact: bool, width: u16) -> Paragraph<'static> {
        let world = &self.world;
        let state = if self.paused {
            Span::styled(
                "PAUSED",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled("LIVE", Style::default().fg(Color::Green))
        };
        let brush_color = self.palette.label_color(self.brush.channel);
        let mut title = vec![
            Span::styled(
                "PRIMORDIA",
                Style::default()
                    .fg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            state,
            Span::raw(format!(
                "  {}x  {:.1}t/s  ",
                fmt_speed(SPEEDS[self.speed_idx]),
                self.tps
            )),
            Span::styled(
                self.engine_label(),
                Style::default().fg(if self.gpu_live_enabled {
                    Color::LightGreen
                } else {
                    Color::Gray
                }),
            ),
            Span::raw("  "),
            Span::styled("●", Style::default().fg(brush_color)),
            Span::raw(format!(" {}", self.brush_label())),
        ];
        if width >= 70 {
            title.push(Span::styled(
                format!("  {}/{}", self.mode.name(), self.palette.scheme.name()),
                Style::default().fg(Color::Gray),
            ));
        }

        let mut lines = vec![Line::from(title)];
        if let Some(u) = &self.universe_line {
            lines.push(Line::from(Span::styled(
                u.clone(),
                Style::default().fg(Color::LightCyan),
            )));
        }

        if compact {
            lines.push(Line::from(format!(
                "seed={} tick={} mass={:.4} mot={:.3} ent={:.3} {}x{}",
                world.seed,
                world.tick,
                world.mass(),
                world.motion_score,
                world.entropy_score,
                world.w,
                world.h
            )));
        } else {
            lines.push(Line::from(format!(
                "seed={}  tick={}  visible={}/{}  mass={:.4}  motion={:.3}  entropy={:.3}  field={}x{}",
                world.seed,
                world.tick,
                world.visible_cells(),
                world.w * world.h,
                world.mass(),
                world.motion_score,
                world.entropy_score,
                world.w,
                world.h
            )));
            lines.push(Line::from(vec![
                Span::raw(format!(
                    "channels={}  rules={}  base_rules={}  kernel_radius={}  ",
                    world.channels,
                    world.rules.len(),
                    world.base_rules,
                    world.radius
                )),
                Span::styled(
                    format!(
                        "fx={}  {}  {:.1}ms",
                        self.renderer.fx_label(),
                        self.depth.name(),
                        self.renderer.frame_ms
                    ),
                    Style::default().fg(Color::DarkGray),
                ),
            ]));
            let mut mass_spans = Vec::new();
            for c in 0..world.channels {
                let mass = world.channel_mass(c);
                if mass > 0.0001 {
                    mass_spans.push(Span::styled(
                        format!("{}={:.3}  ", world.channel_display_name(c), mass),
                        Style::default().fg(self.palette.label_color(c)),
                    ));
                }
            }
            if mass_spans.is_empty() {
                mass_spans.push(Span::styled(
                    "channels dormant",
                    Style::default().fg(Color::DarkGray),
                ));
            }
            lines.push(Line::from(mass_spans));
        }
        lines.push(Line::from(Span::styled(
            self.status_note.clone(),
            Style::default().fg(Color::Gray),
        )));

        Paragraph::new(lines).block(
            Block::default()
                .borders(Borders::ALL)
                .title("Genesis Core")
                .border_style(Style::default().fg(Color::DarkGray)),
        )
    }

    fn draw_telemetry(&self, frame: &mut Frame, area: Rect) {
        let wide = area.width >= 120;
        let constraints: Vec<Constraint> = if wide {
            vec![Constraint::Ratio(1, 3); 3]
        } else {
            vec![Constraint::Ratio(1, 2); 2]
        };
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints(constraints)
            .split(area);

        let series: [(&str, &Ring<f32>, Color); 3] = [
            ("mass", &self.mass_hist, Color::Rgb(120, 220, 255)),
            ("entropy", &self.entropy_hist, Color::Rgb(255, 170, 90)),
            ("motion", &self.motion_hist, Color::Rgb(170, 255, 140)),
        ];
        for (i, (name, ring, color)) in series.iter().enumerate().take(cols.len()) {
            let inner_w = cols[i].width.saturating_sub(2) as usize;
            let samples = ring.tail(inner_w);
            let bars = sparkline_bars(&samples, 100);
            let last = ring.last().unwrap_or(0.0);
            let spark = Sparkline::default()
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::DarkGray))
                        .title(Span::styled(
                            format!(" {name} {last:.4} "),
                            Style::default().fg(*color),
                        )),
                )
                .data(&bars)
                .max(101)
                .style(Style::default().fg(*color));
            frame.render_widget(spark, cols[i]);
        }
    }

    fn draw_help(&self, frame: &mut Frame, area: Rect) {
        let mut lines = Vec::new();
        for (si, (section, binds)) in help::BINDINGS.iter().enumerate() {
            if si > 0 {
                lines.push(Line::raw(""));
            }
            lines.push(Line::from(Span::styled(
                *section,
                Style::default()
                    .fg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            )));
            for (k, d) in binds.iter() {
                lines.push(Line::from(vec![
                    Span::styled(format!("  {k:<13}"), Style::default().fg(Color::Cyan)),
                    Span::raw(*d),
                ]));
            }
        }
        let rect = help::centered_rect(56, help::line_count() as u16 + 2, area);
        frame.render_widget(Clear, rect);
        frame.render_widget(
            Paragraph::new(lines).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Primordia · keys (any key closes) ")
                    .border_style(Style::default().fg(Color::Magenta)),
            ),
            rect,
        );
    }
}

fn fmt_speed(s: f64) -> String {
    if s < 1.0 {
        format!("{s:.2}")
    } else {
        format!("{s:.0}")
    }
}

fn on_off(b: bool) -> &'static str {
    if b {
        "on"
    } else {
        "off"
    }
}
