//! Darkfield: a native WGPU presentation of the same CPU simulation as headless.
//! The field texture has one texel per simulated cell. Interpolation and shading
//! change presentation only; this frontend does not change the simulation laws.

mod atlas;
mod display;

use crate::cli::Options;
use crate::tidal;
use crate::ui::palette::{Palette, PaletteChoice};
use crate::World;
use anyhow::{anyhow, bail, Context, Result};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

const TICK_INTERVAL: Duration = Duration::from_millis(33);
const DRAW_INTERVAL: Duration = Duration::from_millis(16);
const SMOKE_DEADLINE: Duration = Duration::from_secs(30);

pub fn run(opts: &Options) -> Result<()> {
    if opts.width < 24
        || opts.height < 12
        || opts.width.saturating_mul(opts.height) > 512 * 288
        || opts.width > 2048
        || opts.height > 2048
    {
        bail!("Darkfield grid exceeds safe desktop dimensions");
    }
    let scene = if let Some(transport) = opts.tidal {
        Scene::Tidal(Box::new(tidal::Field::seeded(
            opts.seed.unwrap_or_else(tidal::seed_from_clock),
            opts.width,
            opts.height,
            transport,
        )?))
    } else {
        let world = if let Some(path) = &opts.checkpoint_in {
            crate::checkpoint::load(path)?
        } else {
            match opts.seed {
                Some(seed) => World::from_seed(seed, opts.width, opts.height, None),
                None => World::new(opts.width, opts.height, None),
            }
        };
        Scene::Lenia(Box::new(world))
    };
    let event_loop = EventLoop::new().context("create desktop event loop")?;
    let mut app = Observatory::new(scene, opts.desktop_frames, opts.atlas_out.clone());
    if opts.atlas_out.is_some() {
        if let Scene::Lenia(world) = &app.scene {
            app.atlas.enable(world)?;
        }
    }
    event_loop.run_app(&mut app).context("native event loop")?;
    if let Some(error) = app.failure.take() {
        return Err(error);
    }
    if let Some(wanted) = app.frame_limit {
        if app.presented != wanted {
            bail!("Darkfield closed before presenting all {wanted} requested frames");
        }
        let (w, h) = app.scene.dimensions();
        println!(
            "Darkfield verified presentation: frames={} ticks={} seed={:#x} field={}x{} model={}",
            app.presented,
            app.scene.tick(),
            app.scene.seed(),
            w,
            h,
            app.scene.model()
        );
    }
    if let Some(path) = &opts.checkpoint_out {
        match &app.scene {
            Scene::Lenia(world) => crate::checkpoint::save_new(path, world)?,
            Scene::Tidal(_) => bail!("Tidal fields do not use legacy world checkpoints"),
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct Camera {
    center: [f32; 2],
    zoom: f32,
    smooth: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            zoom: 1.0,
            smooth: true,
        }
    }
}

impl Camera {
    fn coverage(&self, window: PhysicalSize<u32>, field: (usize, usize)) -> [f32; 2] {
        let screen_aspect = window.width.max(1) as f32 / window.height.max(1) as f32;
        let field_aspect = field.0 as f32 / field.1 as f32;
        let size = field_aspect / screen_aspect;
        [size.min(1.0) * self.zoom, size.recip().min(1.0) * self.zoom]
    }

    fn zoom_by(&mut self, factor: f32) {
        self.zoom = (self.zoom * factor).clamp(1.0, 32.0);
    }

    fn pan(&mut self, x: f32, y: f32) {
        self.center[0] = (self.center[0] + x / self.zoom).clamp(0.0, 1.0);
        self.center[1] = (self.center[1] + y / self.zoom).clamp(0.0, 1.0);
    }

    fn at(
        &self,
        cursor: PhysicalPosition<f64>,
        window: PhysicalSize<u32>,
        field: (usize, usize),
    ) -> Option<(usize, usize)> {
        let coverage = self.coverage(window, field);
        let u = (cursor.x as f32 / window.width.max(1) as f32 - 0.5) / coverage[0] + self.center[0];
        let v =
            (cursor.y as f32 / window.height.max(1) as f32 - 0.5) / coverage[1] + self.center[1];
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return None;
        }
        Some(((u * field.0 as f32) as usize, (v * field.1 as f32) as usize))
    }
}

enum Scene {
    Lenia(Box<World>),
    Tidal(Box<tidal::Field>),
}

impl Scene {
    fn dimensions(&self) -> (usize, usize) {
        match self {
            Self::Lenia(world) => (world.w, world.h),
            Self::Tidal(field) => field.dimensions(),
        }
    }

    fn seed(&self) -> u64 {
        match self {
            Self::Lenia(world) => world.seed,
            Self::Tidal(field) => field.seed(),
        }
    }

    fn tick(&self) -> u64 {
        match self {
            Self::Lenia(world) => world.tick,
            Self::Tidal(field) => field.tick(),
        }
    }

    fn model(&self) -> &'static str {
        match self {
            Self::Lenia(_) => "primordia-lenia",
            Self::Tidal(field) => field.transport().label(),
        }
    }

    fn channels(&self) -> usize {
        match self {
            Self::Lenia(world) => world.channels,
            Self::Tidal(_) => 1,
        }
    }

    fn step(&mut self, scratch: &mut crate::world::CpuScratch) {
        match self {
            Self::Lenia(world) => world.step_with_scratch(scratch),
            Self::Tidal(field) => {
                field.step();
            }
        }
    }

    fn inspect(&self, (x, y): (usize, usize)) -> String {
        match self {
            Self::Lenia(world) => {
                let i = (y * world.w + x) * world.channels;
                let (channel, value) = world.cells[i..i + world.channels]
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or((0, 0.0));
                format!(" · cell {x},{y} · channel {channel}: {value:.3}")
            }
            Self::Tidal(field) => {
                let i = y * field.dimensions().0 + x;
                format!(" · cell {x},{y} · density {:.4}", field.density()[i])
            }
        }
    }

    fn note(&self) -> String {
        match self {
            Self::Lenia(_) => String::new(),
            Self::Tidal(field) => format!(
                " · {} · mass {:.5}",
                field.transport().label(),
                field.mass()
            ),
        }
    }
}

struct Observatory {
    scene: Scene,
    cpu_scratch: crate::world::CpuScratch,
    atlas: atlas::Atlas,
    window: Option<Arc<Window>>,
    display: Option<display::Display>,
    palette_choice: PaletteChoice,
    palette: Palette,
    camera: Camera,
    paused: bool,
    needs_upload: bool,
    dirty: bool,
    cursor: PhysicalPosition<f64>,
    specimen: Option<(usize, usize)>,
    next_tick: Instant,
    next_draw: Instant,
    next_title: Instant,
    smoke_deadline: Instant,
    frame_limit: Option<u64>,
    presented: u64,
    failure: Option<anyhow::Error>,
}

impl Observatory {
    fn new(scene: Scene, frame_limit: Option<u64>, atlas_out: Option<PathBuf>) -> Self {
        let now = Instant::now();
        let palette_choice = PaletteChoice::Auto;
        let palette = Palette::build(
            palette_choice.resolve(scene.seed()),
            scene.seed(),
            scene.channels(),
        );
        Self {
            scene,
            cpu_scratch: crate::world::CpuScratch::default(),
            atlas: atlas::Atlas::new(atlas_out),
            window: None,
            display: None,
            palette_choice,
            palette,
            camera: Camera::default(),
            paused: false,
            needs_upload: true,
            dirty: true,
            cursor: PhysicalPosition::new(-1.0, -1.0),
            specimen: None,
            next_tick: now,
            next_draw: now,
            next_title: now,
            smoke_deadline: now + SMOKE_DEADLINE,
            frame_limit,
            presented: 0,
            failure: None,
        }
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: anyhow::Error) {
        self.failure = Some(error);
        event_loop.exit();
    }

    fn step(&mut self) {
        self.scene.step(&mut self.cpu_scratch);
        self.needs_upload = true;
        self.dirty = true;
    }

    fn title(&self) -> String {
        let view = if self.camera.smooth {
            "smooth"
        } else {
            "cells"
        };
        let mode = if self.paused { "PAUSED" } else { "live" };
        let inspected = self
            .specimen
            .map(|site| self.scene.inspect(site))
            .unwrap_or_default();
        let model_note = self.scene.note();
        let atlas_note = self.atlas.title();
        let atlas_controls = if matches!(&self.scene, Scene::Lenia(_)) {
            " · C Atlas · F select · E export"
        } else {
            ""
        };
        format!(
            "Primordia | Darkfield · {mode} · {:#x} / tick {} · {:.1}× {view} · {}{inspected}{model_note}{atlas_note} | Space pause · N step · P palette · L cells{atlas_controls}",
            self.scene.seed(), self.scene.tick(), self.camera.zoom, self.palette.scheme.name()
        )
    }

    fn key(&mut self, event_loop: &ActiveEventLoop, key: &Key) {
        match key.as_ref() {
            Key::Named(NamedKey::Escape) => event_loop.exit(),
            Key::Named(NamedKey::Space) => {
                self.paused = !self.paused;
                self.next_tick = Instant::now() + TICK_INTERVAL;
            }
            Key::Named(NamedKey::ArrowLeft) => self.camera.pan(-0.10, 0.0),
            Key::Named(NamedKey::ArrowRight) => self.camera.pan(0.10, 0.0),
            Key::Named(NamedKey::ArrowUp) => self.camera.pan(0.0, -0.10),
            Key::Named(NamedKey::ArrowDown) => self.camera.pan(0.0, 0.10),
            Key::Character("n" | "N") => {
                self.paused = true;
                self.step();
            }
            Key::Character("p" | "P") => {
                self.palette_choice = self.palette_choice.next();
                self.palette = Palette::build(
                    self.palette_choice.resolve(self.scene.seed()),
                    self.scene.seed(),
                    self.scene.channels(),
                );
                self.needs_upload = true;
            }
            Key::Character("c" | "C") => {
                if let Scene::Lenia(world) = &self.scene {
                    self.atlas.toggle(world);
                }
                self.needs_upload = true;
            }
            Key::Character("f" | "F") => {
                self.atlas.follow();
                self.needs_upload = true;
            }
            Key::Character("e" | "E") => self.atlas.export(),
            Key::Character("l" | "L") => self.camera.smooth = !self.camera.smooth,
            Key::Character("0") => self.camera = Camera::default(),
            Key::Character("+" | "=") => self.camera.zoom_by(1.2),
            Key::Character("-") => self.camera.zoom_by(1.2f32.recip()),
            _ => return,
        }
        self.dirty = true;
        self.next_title = Instant::now();
    }

    fn draw(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let Some(window) = &self.window else {
            return Ok(());
        };
        let Some(renderer) = &mut self.display else {
            return Ok(());
        };
        if self.needs_upload {
            match &self.scene {
                Scene::Lenia(world) => renderer.upload(
                    world,
                    &self.palette,
                    self.specimen,
                    self.atlas.contour(self.scene.dimensions()),
                ),
                Scene::Tidal(field) => renderer.upload_tidal(field, &self.palette, self.specimen),
            }
            self.needs_upload = false;
        }
        let visible = renderer.draw(window, &self.camera)?;
        if visible {
            self.presented += 1;
            self.dirty = false;
        }
        if Instant::now() >= self.next_title {
            window.set_title(&self.title());
            self.next_title = Instant::now() + Duration::from_millis(250);
        }
        if self.frame_limit == Some(self.presented) {
            event_loop.exit();
        }
        Ok(())
    }
}

impl ApplicationHandler for Observatory {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(self.title())
            .with_inner_size(LogicalSize::new(1040, 680))
            .with_min_inner_size(LogicalSize::new(320, 240));
        let result = event_loop
            .create_window(attrs)
            .map(Arc::new)
            .map_err(anyhow::Error::from)
            .and_then(|window| {
                let (w, h) = self.scene.dimensions();
                let display = display::Display::new(window.clone(), w, h)?;
                Ok((window, display))
            });
        match result {
            Ok((window, display)) => {
                self.window = Some(window);
                self.display = Some(display);
                self.needs_upload = true;
                self.dirty = true;
                self.next_tick = Instant::now();
            }
            Err(error) => self.fail(event_loop, error.context("start Darkfield")),
        }
    }

    fn suspended(&mut self, _: &ActiveEventLoop) {
        self.display = None;
        self.window = None;
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if self.window.as_ref().is_none_or(|window| window.id() != id) {
            return;
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(display) = &mut self.display {
                    display.resize(size);
                }
                self.dirty = true;
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                self.key(event_loop, &event.logical_key);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = position;
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state: ElementState::Pressed,
                ..
            } => {
                if let Some(window) = self.window.as_ref() {
                    self.specimen =
                        self.camera
                            .at(self.cursor, window.inner_size(), self.scene.dimensions());
                    self.atlas.choose(self.specimen);
                    self.needs_upload = true;
                    self.dirty = true;
                    self.next_title = Instant::now();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let clicks = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 64.0,
                };
                self.camera.zoom_by(1.18f32.powf(clicks.clamp(-5.0, 5.0)));
                self.dirty = true;
                self.next_title = Instant::now();
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.draw(event_loop) {
                    self.fail(event_loop, error);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        if self.frame_limit.is_some() && now >= self.smoke_deadline {
            self.fail(
                event_loop,
                anyhow!("no complete native presentation before deadline"),
            );
            return;
        }
        if self.window.is_none() {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        if !self.paused && now >= self.next_tick {
            self.step();
            // Drop scheduling debt instead of running unbounded catch-up on the UI thread.
            self.next_tick = Instant::now() + TICK_INTERVAL;
        }
        if let Scene::Lenia(world) = &self.scene {
            if self.atlas.update(world, self.paused) {
                self.needs_upload = true;
                self.dirty = true;
                self.next_title = now;
            }
        }
        let waiting_to_draw = self.dirty || self.frame_limit.is_some();
        if waiting_to_draw && now >= self.next_draw {
            if let Some(window) = &self.window {
                window.request_redraw();
            }
            self.next_draw = now + DRAW_INTERVAL;
        }
        let deadline = match (self.paused, waiting_to_draw) {
            (false, true) => Some(self.next_tick.min(self.next_draw)),
            (false, false) => Some(self.next_tick),
            (true, true) => Some(self.next_draw),
            (true, false) => None,
        };
        let deadline = if self.atlas.pending() {
            let check = now + Duration::from_millis(25);
            Some(deadline.map_or(check, |other| other.min(check)))
        } else {
            deadline
        };
        event_loop.set_control_flow(deadline.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_preserves_aspect_and_rejects_letterbox_coordinates() {
        let camera = Camera::default();
        let window = PhysicalSize::new(1000, 1000);
        assert_eq!(camera.coverage(window, (200, 100)), [1.0, 0.5]);
        assert_eq!(
            camera.at(PhysicalPosition::new(500.0, 500.0), window, (200, 100)),
            Some((100, 50))
        );
        assert_eq!(
            camera.at(PhysicalPosition::new(500.0, 200.0), window, (200, 100)),
            None
        );
    }

    #[test]
    fn camera_bounds_zoom_and_pan() {
        let mut camera = Camera::default();
        camera.zoom_by(100.0);
        assert_eq!(camera.zoom, 32.0);
        camera.pan(-40.0, 40.0);
        assert_eq!(camera.center, [0.0, 1.0]);
        camera.zoom_by(0.001);
        assert_eq!(camera.zoom, 1.0);
    }
}
