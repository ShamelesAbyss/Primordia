use anyhow::Result;
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use primordia::bestiary::Bestiary;
use primordia::chronicle::Chronicle;
use primordia::cli::{self, Command, Options};
use primordia::genome::GenomeVault;
use primordia::gpu::{self, GpuStatus};
use primordia::headless;
use primordia::World;
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Terminal,
};
use std::{
    io,
    time::{Duration, Instant},
};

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
            headless::run(&opts, |report| {
                if opts.json {
                    println!("{}", serde_json::to_string(report).unwrap_or_default());
                } else {
                    println!("{}", report.human());
                }
            });
            return Ok(());
        }
        Command::Interactive(opts) => opts,
    };

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let result = run(&mut terminal, &opts);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    result
}

fn run(terminal: &mut Terminal<CrosstermBackend<io::Stdout>>, opts: &Options) -> Result<()> {
    let mut chronicle = Chronicle::load_or_new();
    let mut bestiary = Bestiary::load_or_new();
    let mut genome_vault = GenomeVault::load_or_new();
    let _gpu_status: GpuStatus = gpu::probe_gpu();
    let mut world = match opts.seed {
        Some(seed) => World::from_seed(seed, 132, 72, chronicle.suggest_bias()),
        None => World::new(132, 72, chronicle.suggest_bias()),
    };

    let sim_step = Duration::from_millis(33);
    let render_step = Duration::from_millis(33);

    let mut last_sim_tick = Instant::now();
    let mut last_render = Instant::now();
    let mut status_note = format!(
        "{}  {}  {}",
        chronicle.status(),
        bestiary.status(),
        genome_vault.status(),
    );
    let mut gpu_live_enabled = false;
    #[cfg(feature = "gpu")]
    let mut real_lenia_gpu: Option<gpu::RealLeniaGpuEngine> = None;
    let mut extinction_ticks: u64 = 0;
    let extinction_threshold: u64 = 1000;
    let mut extinction_rebirths: u64 = 0;

    loop {
        while event::poll(Duration::from_millis(1))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }

                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => {
                        let record = world.chronicle_record("quit_autosave");
                        chronicle.record(record.clone());

                        if bestiary.consider(&record)?.is_some() {
                            let _ = genome_vault
                                .save_snapshot(&world.genome_snapshot("bestiary_quit_autosave"))?;
                        }

                        chronicle.save()?;
                        bestiary.save()?;
                        genome_vault.save()?;
                        return Ok(());
                    }
                    KeyCode::Char('s') => {
                        let record = world.chronicle_record("manual_save");
                        chronicle.record(record.clone());

                        let discovery = bestiary.consider(&record)?;
                        let genome_id =
                            genome_vault.save_snapshot(&world.genome_snapshot("manual_save"))?;

                        chronicle.save()?;
                        bestiary.save()?;
                        genome_vault.save()?;

                        status_note = if let Some(note) = discovery {
                            format!("{} genome={}", note, genome_id)
                        } else {
                            format!(
                                "saved genome={}  {}  {}  {}",
                                genome_id,
                                chronicle.status(),
                                bestiary.status(),
                                genome_vault.status(),
                            )
                        };
                    }
                    KeyCode::Char('r') => {
                        let record = world.chronicle_record("rebirth");
                        chronicle.record(record.clone());

                        let discovery = bestiary.consider(&record)?;
                        if discovery.is_some() {
                            let _ = genome_vault
                                .save_snapshot(&world.genome_snapshot("bestiary_rebirth"))?;
                        }

                        chronicle.save()?;
                        bestiary.save()?;
                        genome_vault.save()?;

                        world = World::new(world.w, world.h, chronicle.suggest_bias());

                        status_note = if let Some(note) = discovery {
                            format!("{}  {}", note, genome_vault.status())
                        } else {
                            format!(
                                "reborn {}  {}  {}",
                                chronicle.status(),
                                bestiary.status(),
                                genome_vault.status(),
                            )
                        };
                    }
                    KeyCode::Char('l') => match genome_vault.load_random_snapshot()? {
                        Some((genome_id, snapshot)) => {
                            world = World::from_genome_snapshot(snapshot, world.w, world.h);
                            status_note = format!(
                                "loaded genome={}  {}  {}  {}",
                                genome_id,
                                chronicle.status(),
                                bestiary.status(),
                                genome_vault.status(),
                            );
                        }
                        None => {
                            status_note =
                                "no saved genomes yet, press s to save one first".to_string();
                        }
                    },
                    KeyCode::Char('L') => match genome_vault.load_best_snapshot()? {
                        Some((genome_id, snapshot)) => {
                            world = World::from_genome_snapshot(snapshot, world.w, world.h);
                            status_note = format!(
                                "loaded best genome={}  {}  {}  {}",
                                genome_id,
                                chronicle.status(),
                                bestiary.status(),
                                genome_vault.status(),
                            );
                        }
                        None => {
                            status_note =
                                "no saved genomes yet, press s to save one first".to_string();
                        }
                    },
                    KeyCode::Char('m') => {
                        let current = world.genome_snapshot("mutated_current_source");
                        let child_snapshot = genome_vault.mutated_current_snapshot(&current)?;
                        let child_id = genome_vault.save_snapshot(&child_snapshot)?;

                        world = World::from_genome_snapshot(child_snapshot, world.w, world.h);
                        for _ in 0..5 {
                            world.seed_life();
                        }
                        world.refresh_motion_baseline();

                        chronicle.save()?;
                        bestiary.save()?;
                        genome_vault.save()?;

                        status_note = format!(
                            "mutated current={}  {}  {}  {}",
                            child_id,
                            chronicle.status(),
                            bestiary.status(),
                            genome_vault.status()
                        );
                    }
                    KeyCode::Char('n') => match genome_vault.mutated_best_snapshot()? {
                        Some((parent_id, child_snapshot)) => {
                            let child_id = genome_vault.save_snapshot(&child_snapshot)?;
                            world = World::from_genome_snapshot(child_snapshot, world.w, world.h);
                            for _ in 0..5 {
                                world.seed_life();
                            }
                            world.refresh_motion_baseline();

                            chronicle.save()?;
                            bestiary.save()?;
                            genome_vault.save()?;

                            status_note = format!(
                                "spawned mutation={} parent={} {}",
                                child_id,
                                parent_id,
                                genome_vault.status(),
                            );
                        }
                        None => {
                            status_note =
                                "no genome available to mutate yet, press s first".to_string();
                        }
                    },
                    KeyCode::Char('b') => match genome_vault.breed_best_two()? {
                        Some((parent_a, parent_b, child_snapshot)) => {
                            let child_id = genome_vault.save_snapshot(&child_snapshot)?;
                            world = World::from_genome_snapshot(child_snapshot, world.w, world.h);
                            for _ in 0..5 {
                                world.seed_life();
                            }
                            world.refresh_motion_baseline();

                            chronicle.save()?;
                            bestiary.save()?;
                            genome_vault.save()?;

                            status_note = format!(
                                "bred elite hybrid={} parents={} + {} {}",
                                child_id,
                                parent_a,
                                parent_b,
                                genome_vault.status(),
                            );
                        }
                        None => {
                            status_note =
                                "need at least two saved genomes before breeding".to_string();
                        }
                    },
                    KeyCode::Char('B') => match genome_vault.breed_random_two()? {
                        Some((parent_a, parent_b, child_snapshot)) => {
                            let child_id = genome_vault.save_snapshot(&child_snapshot)?;
                            world = World::from_genome_snapshot(child_snapshot, world.w, world.h);
                            for _ in 0..5 {
                                world.seed_life();
                            }
                            world.refresh_motion_baseline();

                            chronicle.save()?;
                            bestiary.save()?;
                            genome_vault.save()?;

                            status_note = format!(
                                "bred random hybrid={} parents={} + {} {}",
                                child_id,
                                parent_a,
                                parent_b,
                                genome_vault.status(),
                            );
                        }
                        None => {
                            status_note =
                                "need at least two saved genomes before breeding".to_string();
                        }
                    },
                    KeyCode::Char('g') => {
                        gpu_live_enabled = !gpu_live_enabled;
                        status_note = if gpu_live_enabled {
                            "GPU LIVE MODE ENABLED: prototype shader backend active".to_string()
                        } else {
                            "CPU RAYON MODE ENABLED: full Primordia engine active".to_string()
                        };
                    }
                    _ => {}
                }
            }
        }

        let mut catchup = 0;
        while last_sim_tick.elapsed() >= sim_step && catchup < 2 {
            if gpu_live_enabled {
                #[cfg(feature = "gpu")]
                {
                    let mut gpu_rules = Vec::with_capacity(world.rules.len());
                    let mut gpu_taps = Vec::new();

                    for rule in &world.rules {
                        let tap_start = gpu_taps.len() as u32;

                        for tap in &rule.taps {
                            gpu_taps.push(gpu::GpuTapData {
                                dx: tap.dx,
                                dy: tap.dy,
                                weight: tap.weight,
                                _pad: 0.0,
                            });
                        }

                        gpu_rules.push(gpu::GpuRuleData {
                            src_ch: rule.from as u32,
                            to: rule.to as u32,
                            tap_start,
                            tap_count: rule.taps.len() as u32,
                            mu: rule.mu,
                            sigma: rule.sigma,
                            weight: rule.weight,
                            _pad: 0.0,
                        });
                    }

                    let needs_engine = real_lenia_gpu
                        .as_ref()
                        .map(|engine| {
                            !engine.matches(
                                world.w as u32,
                                world.h as u32,
                                world.channels as u32,
                                world.cells.len(),
                                gpu_rules.len(),
                                gpu_taps.len(),
                            )
                        })
                        .unwrap_or(true);

                    if needs_engine {
                        match gpu::RealLeniaGpuEngine::new(
                            world.w as u32,
                            world.h as u32,
                            world.channels as u32,
                            world.cells.len(),
                            gpu_rules.len(),
                            gpu_taps.len(),
                        ) {
                            Ok(engine) => {
                                real_lenia_gpu = Some(engine);
                            }
                            Err(err) => {
                                gpu_live_enabled = false;
                                real_lenia_gpu = None;
                                status_note = format!("GPU init failed: {}, returned to CPU", err);
                                world.step();
                                last_sim_tick += sim_step;
                                catchup += 1;
                                continue;
                            }
                        }
                    }

                    let result = real_lenia_gpu
                        .as_mut()
                        .expect("GPU engine should exist after initialization")
                        .step(&world.cells, &gpu_rules, &gpu_taps);

                    match result {
                        Ok(next_cells) if next_cells.len() == world.cells.len() => {
                            world.cells = next_cells;
                            world.tick = world.tick.saturating_add(1);
                            world.update_motion_memory();
                        }
                        Ok(_) => {
                            gpu_live_enabled = false;
                            real_lenia_gpu = None;
                            status_note =
                                "GPU live disabled: readback size mismatch, returned to CPU"
                                    .to_string();
                            world.step();
                        }
                        Err(err) => {
                            gpu_live_enabled = false;
                            real_lenia_gpu = None;
                            status_note = format!("GPU live disabled: {}, returned to CPU", err);
                            world.step();
                        }
                    }
                }

                #[cfg(not(feature = "gpu"))]
                {
                    gpu_live_enabled = false;
                    status_note = "GPU live unavailable in CPU build, returned to CPU".to_string();
                    world.step();
                }
            } else {
                world.step();
            }
            if world.is_extinct() {
                extinction_ticks = extinction_ticks.saturating_add(1);
            } else {
                extinction_ticks = 0;
            }

            if extinction_ticks >= extinction_threshold {
                let record = world.chronicle_record("extinction_resuscitation");
                chronicle.record(record.clone());

                let discovery = bestiary.consider(&record)?;
                if discovery.is_some() {
                    let _ = genome_vault.save_snapshot(
                        &world.genome_snapshot("bestiary_extinction_resuscitation"),
                    )?;
                }

                extinction_rebirths = extinction_rebirths.saturating_add(1);

                let recovery_cause;

                if let Some((parent_id, child_snapshot)) = genome_vault.mutated_best_snapshot()? {
                    let child_id = genome_vault.save_snapshot(&child_snapshot)?;
                    world.inject_genome_snapshot(child_snapshot);

                    recovery_cause = format!(
                        "memory mutation injection child={} parent={}",
                        child_id, parent_id
                    );
                } else if let Some((parent_a, parent_b, child_snapshot)) =
                    genome_vault.breed_best_two()?
                {
                    let child_id = genome_vault.save_snapshot(&child_snapshot)?;
                    world.inject_genome_snapshot(child_snapshot);

                    recovery_cause = format!(
                        "hybrid memory injection child={} parents={}+{}",
                        child_id, parent_a, parent_b
                    );
                } else if let Some((genome_id, snapshot)) = genome_vault.load_best_snapshot()? {
                    world.inject_genome_snapshot(snapshot);

                    recovery_cause = format!("best genome injection genome={}", genome_id);
                } else {
                    world = World::new(world.w, world.h, chronicle.suggest_bias());
                    for _ in 0..8 {
                        world.seed_life();
                    }
                    world.refresh_motion_baseline();

                    recovery_cause = "fresh memory-biased rebirth".to_string();
                }

                extinction_ticks = 0;

                chronicle.save()?;
                bestiary.save()?;
                genome_vault.save()?;

                status_note = if let Some(note) = discovery {
                    format!(
                        "CAUSE=EXTINCTION RECOVERY #{}  {}  {}  {}",
                        extinction_rebirths,
                        recovery_cause,
                        note,
                        genome_vault.status(),
                    )
                } else {
                    format!(
                        "CAUSE=EXTINCTION RECOVERY #{}  {}  runs={}  {}  {}  {}",
                        extinction_rebirths,
                        recovery_cause,
                        chronicle.total_runs_recorded,
                        chronicle.status(),
                        bestiary.status(),
                        genome_vault.status(),
                    )
                };
            }

            last_sim_tick += sim_step;
            catchup += 1;
        }
        if last_render.elapsed() < render_step {
            continue;
        }
        last_render = Instant::now();

        terminal.draw(|frame| {
            let area = frame.size();
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(8),
                    Constraint::Min(10),
                    Constraint::Length(5),
                ])
                .split(area);

            let canvas_w = chunks[1].width.saturating_sub(2) as usize;
            let canvas_h = chunks[1].height.saturating_sub(2) as usize;
            world.resize(canvas_w, canvas_h);

            let mut mass_spans = Vec::new();
            for c in 0..world.channels {
                let mass = world.channel_mass(c);

                if mass > 0.0001 {
                    mass_spans.push(Span::styled(
                        format!("{}={:.3}  ", world.channel_display_name(c), mass),
                        Style::default().fg(world.channel_display_color(c)),
                    ));
                }
            }

            if mass_spans.is_empty() {
                mass_spans.push(Span::styled(
                    "channels dormant",
                    Style::default().fg(Color::DarkGray),
                ));
            }

            let header = Paragraph::new(vec![
                Line::from(vec![
                    Span::styled("PRIMORDIA", Style::default().fg(Color::Magenta)),
                    Span::raw("  |  randomized multi-channel Lenia genome"),
                ]),
                Line::from(format!(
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
                )),
                Line::from(format!(
                    "channels={}  rules={}  base_rules={}  kernel_radius={}",
                    world.channels,
                    world.rules.len(),
                    world.base_rules,
                    world.radius
                )),
                Line::from(mass_spans),
                Line::from(status_note.clone()),
            ])
            .block(Block::default().borders(Borders::ALL).title("Genesis Core"));
            frame.render_widget(header, chunks[0]);

            let mut lines = Vec::with_capacity(world.h);
            for y in 0..world.h {
                let mut spans = Vec::with_capacity(world.w);
                for x in 0..world.w {
                    let (glyph, color) = world.cell_visual(x, y);
                    spans.push(Span::styled(glyph, Style::default().fg(color)));
                }
                lines.push(Line::from(spans));
            }

            let canvas = Paragraph::new(lines)
                .block(Block::default().borders(Borders::ALL).title("Living Field"));
            frame.render_widget(canvas, chunks[1]);

            let footer = Paragraph::new(vec![
                Line::from(vec![
                    Span::styled("q", Style::default().fg(Color::Red)),
                    Span::raw(" quit  "),
                    Span::styled("s", Style::default().fg(Color::Green)),
                    Span::raw(" save  "),
                    Span::styled("r", Style::default().fg(Color::Yellow)),
                    Span::raw(" rebirth  "),
                    Span::styled("g", Style::default().fg(Color::Cyan)),
                    Span::raw(" cpu/gpu"),
                ]),
                Line::from(vec![
                    Span::styled("l", Style::default().fg(Color::LightBlue)),
                    Span::raw(" load random  "),
                    Span::styled("L", Style::default().fg(Color::LightBlue)),
                    Span::raw(" load best  "),
                    Span::styled("m", Style::default().fg(Color::Magenta)),
                    Span::raw(" mutate current  "),
                    Span::styled("n", Style::default().fg(Color::Magenta)),
                    Span::raw(" mutate best"),
                ]),
                Line::from(vec![
                    Span::styled("b", Style::default().fg(Color::LightGreen)),
                    Span::raw(" breed best two  "),
                    Span::styled("B", Style::default().fg(Color::LightGreen)),
                    Span::raw(" breed random two"),
                ]),
            ])
            .block(Block::default().borders(Borders::ALL).title("Controls"));
            frame.render_widget(footer, chunks[2]);
        })?;
    }
}
