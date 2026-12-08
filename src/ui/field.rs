//! Render core: turns a [`World`] into a grid of terminal cells.
//!
//! [`Renderer::render`] is a pure-ish function of `(&World, mode, palette,
//! effects state)` producing a [`FrameBuf`] of `(char, fg, bg)` cells; the
//! only state it carries between frames is scratch memory and the decaying
//! afterimage buffer used for motion trails. The same buffer feeds the
//! ratatui widget and the ANSI snapshot exporter.

use super::color::{decode, encode, heat, tonemap, ColorDepth, Contribution, Rgb, MIX_FLOOR};
use super::palette::{Palette, Scheme};
use crate::World;
use ratatui::{buffer::Buffer, layout::Rect, style::Color, widgets::Widget};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderMode {
    /// Original one-glyph-per-cell symbolic view.
    Glyph,
    /// Half-block truecolor: two field rows per terminal row.
    HiRes,
    /// Braille 2x4 sub-cell dots: contour/structure detail.
    Braille,
    /// Total-mass heat map (half-block).
    Heat,
}

impl RenderMode {
    pub fn next(self) -> Self {
        match self {
            RenderMode::Glyph => RenderMode::HiRes,
            RenderMode::HiRes => RenderMode::Braille,
            RenderMode::Braille => RenderMode::Heat,
            RenderMode::Heat => RenderMode::Glyph,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            RenderMode::Glyph => "glyph",
            RenderMode::HiRes => "hi-res",
            RenderMode::Braille => "braille",
            RenderMode::Heat => "heat",
        }
    }

    /// World pixels per terminal cell along (x, y).
    pub fn scale(self) -> (usize, usize) {
        match self {
            RenderMode::Glyph => (1, 1),
            _ => (1, 2),
        }
    }

    /// Field size required to fill a canvas of `cols x rows` cells.
    pub fn field_size(self, cols: usize, rows: usize) -> (usize, usize) {
        let (sx, sy) = self.scale();
        (cols * sx, rows * sy)
    }

    /// Vertical stretch of one field pixel relative to its width on screen
    /// (terminal cells are ~2:1), used to keep brushes round.
    pub fn pixel_aspect(self) -> f32 {
        let (_, sy) = self.scale();
        2.0 / sy as f32
    }
}

/// Map a terminal cell (col,row) inside `canvas` to a field pixel.
pub fn screen_to_field(
    col: u16,
    row: u16,
    canvas: Rect,
    mode: RenderMode,
    world_w: usize,
    world_h: usize,
) -> Option<(usize, usize)> {
    if col < canvas.x
        || row < canvas.y
        || col >= canvas.x + canvas.width
        || row >= canvas.y + canvas.height
    {
        return None;
    }
    let (sx, sy) = mode.scale();
    let fx = (col - canvas.x) as usize * sx;
    let fy = (row - canvas.y) as usize * sy + (sy - 1) / 2;
    (fx < world_w && fy < world_h).then_some((fx, fy))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    pub ch: char,
    pub fg: Color,
    pub bg: Color,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            ch: ' ',
            fg: Color::Reset,
            bg: Color::Reset,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct FrameBuf {
    pub cols: usize,
    pub rows: usize,
    pub cells: Vec<Cell>,
}

impl FrameBuf {
    pub fn reset(&mut self, cols: usize, rows: usize) {
        self.cols = cols;
        self.rows = rows;
        self.cells.clear();
        self.cells.resize(cols * rows, Cell::default());
    }

    pub fn get(&self, x: usize, y: usize) -> Cell {
        self.cells[y * self.cols + x]
    }
}

/// Optional extra scalar field (e.g. nutrients) tinting the backdrop.
/// `field` is laid out like the world grid: `y * world.w + x`, values 0..1.
#[derive(Debug, Clone, Copy)]
pub struct Tint<'a> {
    pub field: &'a [f32],
    pub color: Rgb,
}

pub struct RenderInput<'a> {
    pub world: &'a World,
    pub mode: RenderMode,
    pub palette: &'a Palette,
    pub tint: Option<Tint<'a>>,
    /// Seconds since start; drives the orbiting light and caustics.
    pub time: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Effects {
    pub relief: bool,
    pub bloom: bool,
    pub trails: bool,
    pub backdrop: bool,
}

impl Default for Effects {
    fn default() -> Self {
        Self {
            relief: true,
            bloom: true,
            trails: false,
            backdrop: true,
        }
    }
}

/// Frame-time budget for the adaptive governor.
pub const FRAME_BUDGET_MS: f32 = 8.0;

const BRAILLE_BITS: [[u32; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];
const BAYER_2X4: [[u8; 2]; 4] = [[0, 4], [6, 2], [1, 5], [7, 3]];

#[derive(Default)]
pub struct Renderer {
    pub fx: Effects,
    /// 0 = full quality, 1 = bloom shed, 2 = bloom + relief shed.
    pub shed: u8,
    pub frame_ms: f32,
    pub frame: FrameBuf,
    slow: u32,
    fast: u32,
    pw: usize,
    ph: usize,
    color: Vec<[f32; 3]>,
    height: Vec<f32>,
    tmp: Vec<[f32; 3]>,
    trail: Vec<[f32; 3]>,
    trail_mode: Option<RenderMode>,
    row_bg: Vec<[f32; 3]>,
    row_phase: Vec<f32>,
    shade: Vec<f32>,
    means: Vec<f32>,
    exposure: (f32, f32),
    time: f32,
}

impl Renderer {
    pub fn new(fx: Effects) -> Self {
        Self {
            fx,
            ..Default::default()
        }
    }

    pub fn relief_on(&self) -> bool {
        self.fx.relief && self.shed < 2
    }

    pub fn bloom_on(&self) -> bool {
        self.fx.bloom && self.shed < 1
    }

    /// Short description of active effects for the header.
    pub fn fx_label(&self) -> String {
        let mut s = String::new();
        for (on, tag) in [
            (self.relief_on(), "relief"),
            (self.bloom_on(), "bloom"),
            (self.fx.trails, "trails"),
            (self.fx.backdrop, "deep"),
        ] {
            if on {
                if !s.is_empty() {
                    s.push('+');
                }
                s.push_str(tag);
            }
        }
        if s.is_empty() {
            s.push_str("flat");
        }
        if self.shed > 0 {
            s.push_str(" (auto-lite)");
        }
        s
    }

    /// Render the visible `cols x rows` window of the field and time it.
    pub fn render(&mut self, input: &RenderInput, cols: usize, rows: usize) -> &FrameBuf {
        let start = Instant::now();
        self.render_untimed(input, cols, rows);
        self.govern(start.elapsed().as_secs_f32() * 1000.0);
        &self.frame
    }

    /// Adaptive quality: shed bloom, then relief, when frames run over
    /// budget; restore them after a sustained fast streak.
    pub fn govern(&mut self, ms: f32) {
        self.frame_ms = if self.frame_ms == 0.0 {
            ms
        } else {
            self.frame_ms * 0.85 + ms * 0.15
        };
        if self.frame_ms > FRAME_BUDGET_MS {
            self.slow += 1;
            self.fast = 0;
        } else if self.frame_ms < FRAME_BUDGET_MS * 0.35 {
            self.fast += 1;
            self.slow = 0;
        } else {
            self.slow = 0;
            self.fast = 0;
        }
        if self.slow >= 8 && self.shed < 2 {
            self.shed += 1;
            self.slow = 0;
        }
        if self.fast >= 150 && self.shed > 0 {
            self.shed -= 1;
            self.fast = 0;
        }
    }

    pub fn render_untimed(&mut self, input: &RenderInput, cols: usize, rows: usize) {
        self.frame.reset(cols, rows);
        if cols == 0 || rows == 0 {
            return;
        }
        let (pw, ph) = input.mode.field_size(cols, rows);
        self.time = input.time;
        self.prepare_backdrop(ph);
        if input.mode == RenderMode::Glyph {
            self.trail.clear();
            self.trail_mode = None;
            self.compose_glyph(input, cols, rows);
            return;
        }
        self.pw = pw;
        self.ph = ph;
        self.pixel_stage(input);
        if self.relief_on() {
            self.relief(input.time);
        }
        if self.bloom_on() {
            self.bloom();
        }
        if self.fx.trails {
            self.trails(input.mode);
        } else {
            self.trail.clear();
            self.trail_mode = None;
        }
        match input.mode {
            RenderMode::Braille => self.compose_braille(input, cols, rows),
            _ => self.compose_halfblock(input, cols, rows),
        }
    }

    fn prepare_backdrop(&mut self, ph: usize) {
        self.row_bg.clear();
        self.row_phase.clear();
        if !self.fx.backdrop {
            return;
        }
        let top = decode(Rgb(5, 9, 22));
        let bot = decode(Rgb(2, 20, 34));
        let n = ph.max(2) - 1;
        for y in 0..ph.max(1) {
            let t = y as f32 / n as f32;
            self.row_bg.push([
                top[0] + (bot[0] - top[0]) * t,
                top[1] + (bot[1] - top[1]) * t,
                top[2] + (bot[2] - top[2]) * t,
            ]);
        }
        let t = self.time;
        for y in 0..ph.max(1) {
            self.row_phase
                .push(t * 0.5 + (y as f32 * 0.11 - t * 0.3).sin() * 2.2);
        }
    }

    /// Backdrop light (linear) at a field pixel: deep-sea gradient, drifting
    /// caustics and the optional tint field.
    #[inline]
    fn backdrop(&self, input: &RenderInput, x: usize, y: usize) -> [f32; 3] {
        let mut c = [0.0f32; 3];
        if self.fx.backdrop {
            let yi = y.min(self.row_bg.len() - 1);
            c = self.row_bg[yi];
            let w = (x as f32 * 0.17 + self.row_phase[yi]).sin();
            let caustic = (0.5 + 0.5 * w).powi(6) * 0.0035;
            c[1] += caustic * 0.8;
            c[2] += caustic;
        }
        if let Some(tint) = input.tint {
            let world = input.world;
            if x < world.w && y < world.h {
                if let Some(v) = tint.field.get(y * world.w + x) {
                    let v = v.clamp(0.0, 1.0) * 0.3;
                    let tc = decode(tint.color);
                    c[0] += tc[0] * v;
                    c[1] += tc[1] * v;
                    c[2] += tc[2] * v;
                }
            }
        }
        c
    }

    /// Per-channel mean (x0.85) over the visible window, strided by 2.
    fn compute_means(&mut self, world: &World, vw: usize, vh: usize) {
        let ch = world.channels;
        self.means.clear();
        self.means.resize(ch, 0.0);
        let mut samples = 0usize;
        for y in (0..vh).step_by(2) {
            for x in (0..vw).step_by(2) {
                let base = (y * world.w + x) * ch;
                if let Some(vals) = world.cells.get(base..base + ch) {
                    for (m, v) in self.means.iter_mut().zip(vals) {
                        *m += v;
                    }
                    samples += 1;
                }
            }
        }
        let k = 0.85 / samples.max(1) as f32;
        for m in self.means.iter_mut() {
            *m *= k;
        }
    }

    fn pixel_stage(&mut self, input: &RenderInput) {
        let (pw, ph) = (self.pw, self.ph);
        let n = pw * ph;
        self.color.clear();
        self.color.resize(n, [0.0; 3]);
        self.height.clear();
        self.height.resize(n, 0.0);
        self.shade.clear();
        self.shade.resize(n, 1.0);
        let world = input.world;
        let ch = world.channels;
        let contrib = &input.palette.contributions;
        let heat_mode = input.mode == RenderMode::Heat;

        // Pass 0: subtract each channel's diffuse "sea" level before mixing
        // so local structure and the locally dominant chemistry stand out.
        let (vw, vh) = (pw.min(world.w), ph.min(world.h));
        self.compute_means(world, vw, vh);

        // Pass 1: raw additive light, emissive energy and absorption.
        let mut max_e = 0.0f32;
        let mut local = [0.0f32; 32];
        for y in 0..vh {
            for x in 0..vw {
                let base = (y * world.w + x) * ch;
                let Some(vals) = world.cells.get(base..base + ch) else {
                    continue;
                };
                let i = y * pw + x;
                let (acc, energy, absorb) = if ch <= local.len() {
                    for c in 0..ch {
                        local[c] = (vals[c] - self.means[c]).max(0.0);
                    }
                    mix_parts(&local[..ch], contrib)
                } else {
                    mix_parts(vals, contrib)
                };
                let e = if heat_mode { energy + absorb } else { energy };
                self.color[i] = acc;
                self.height[i] = e;
                self.shade[i] = (1.0 - absorb * 0.75).clamp(0.15, 1.0);
                max_e = max_e.max(e);
            }
        }

        // Auto-exposure: black point at a low percentile (cancels diffuse
        // haze), white point near the top; smoothed across frames.
        let (black, white) = exposure_levels(&self.height, max_e);
        if self.exposure == (0.0, 0.0) {
            self.exposure = (black, white);
        } else {
            let k = 0.12;
            self.exposure.0 += (black - self.exposure.0) * k;
            self.exposure.1 += (white - self.exposure.1) * k;
        }
        let (black, white) = self.exposure;
        let span = (white - black).max(0.05);

        // Pass 2: hue from the weighted channel mix, intensity from the
        // normalized energy.
        for i in 0..n {
            let e = self.height[i];
            let norm = ((e - black) / span).max(0.0);
            let intensity = tonemap(norm * norm.sqrt(), 2.0);
            self.height[i] = intensity;
            if intensity < 0.004 {
                self.color[i] = [0.0; 3];
                continue;
            }
            self.color[i] = if heat_mode {
                decode(heat(intensity))
            } else {
                let c = vivid_hue(self.color[i], e);
                let s = intensity * self.shade[i];
                [c[0] * s, c[1] * s, c[2] * s]
            };
        }
    }

    /// Height-map relief: finite-difference normals lit by a light that
    /// slowly orbits the field, plus a soft specular highlight.
    fn relief(&mut self, time: f32) {
        let (pw, ph) = (self.pw, self.ph);
        if pw < 3 || ph < 3 {
            return;
        }
        let a = time * 0.25;
        let l = normalize([a.cos() * 0.7, a.sin() * 0.7, 0.6]);
        let hv = normalize([l[0], l[1], l[2] + 1.0]);
        let strength = 3.2;
        for y in 0..ph {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(ph - 1);
            for x in 0..pw {
                let i = y * pw + x;
                let h = self.height[i];
                if h <= 0.0 {
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(pw - 1);
                let dx = self.height[y * pw + xm] - self.height[y * pw + xp];
                let dy = self.height[ym * pw + x] - self.height[yp * pw + x];
                let n = normalize([dx * strength, dy * strength, 1.0]);
                let diff = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
                let shade = (0.35 + 0.65 * diff / l[2]).clamp(0.0, 1.7);
                let spec_dot = (n[0] * hv[0] + n[1] * hv[1] + n[2] * hv[2]).max(0.0);
                let spec = spec_dot.powi(32) * 0.22 * h;
                let c = &mut self.color[i];
                c[0] = c[0] * shade + spec;
                c[1] = c[1] * shade + spec;
                c[2] = c[2] * shade + spec;
            }
        }
    }

    /// Cheap separable 3x3 box blur of the light buffer, added back as glow.
    fn bloom(&mut self) {
        let (pw, ph) = (self.pw, self.ph);
        if pw == 0 || ph == 0 {
            return;
        }
        self.tmp.clear();
        self.tmp.resize(pw * ph, [0.0; 3]);
        for y in 0..ph {
            let row = y * pw;
            for x in 0..pw {
                let a = self.color[row + x.saturating_sub(1)];
                let b = self.color[row + x];
                let c = self.color[row + (x + 1).min(pw - 1)];
                self.tmp[row + x] = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
            }
        }
        let k = 0.55 / 9.0;
        for y in 0..ph {
            let ym = y.saturating_sub(1) * pw;
            let yp = (y + 1).min(ph - 1) * pw;
            let row = y * pw;
            for x in 0..pw {
                let a = self.tmp[ym + x];
                let b = self.tmp[row + x];
                let c = self.tmp[yp + x];
                let o = &mut self.color[row + x];
                o[0] += (a[0] + b[0] + c[0]) * k;
                o[1] += (a[1] + b[1] + c[1]) * k;
                o[2] += (a[2] + b[2] + c[2]) * k;
            }
        }
    }

    /// Afterimage: a decaying max-buffer so movers leave cool fading wakes.
    fn trails(&mut self, mode: RenderMode) {
        let n = self.pw * self.ph;
        if self.trail.len() != n || self.trail_mode != Some(mode) {
            self.trail.clear();
            self.trail.resize(n, [0.0; 3]);
            self.trail_mode = Some(mode);
        }
        const DECAY: f32 = 0.92;
        const WAKE: [f32; 3] = [0.55, 0.75, 1.0];
        for (t, c) in self.trail.iter_mut().zip(self.color.iter_mut()) {
            for k in 0..3 {
                t[k] = (t[k] * DECAY).max(c[k]);
                c[k] = c[k].max(t[k] * WAKE[k]);
            }
        }
    }

    /// Final light for a pixel (effects + backdrop), or `None` for empty
    /// space with no backdrop (terminal default background).
    #[inline]
    fn final_px(&self, input: &RenderInput, x: usize, y: usize) -> Option<Rgb> {
        let c = self.color[y * self.pw + x];
        let bg = self.backdrop(input, x, y);
        let lin = [c[0] + bg[0], c[1] + bg[1], c[2] + bg[2]];
        let out = encode(lin);
        if !self.fx.backdrop && input.tint.is_none() && out.is_dark() {
            None
        } else {
            Some(out)
        }
    }

    /// Final per-pixel image of the last half-block/braille/heat render
    /// (`pw x ph` sRGB, empty space black). Empty for glyph mode.
    pub fn pixel_image(&self, input: &RenderInput) -> (usize, usize, Vec<Rgb>) {
        if input.mode == RenderMode::Glyph || self.color.len() != self.pw * self.ph {
            return (0, 0, Vec::new());
        }
        let mut out = Vec::with_capacity(self.pw * self.ph);
        for y in 0..self.ph {
            for x in 0..self.pw {
                out.push(self.final_px(input, x, y).unwrap_or(Rgb::BLACK));
            }
        }
        (self.pw, self.ph, out)
    }

    fn compose_halfblock(&mut self, input: &RenderInput, cols: usize, rows: usize) {
        for cy in 0..rows {
            for cx in 0..cols {
                let top = self.final_px(input, cx, cy * 2);
                let bot = self.final_px(input, cx, cy * 2 + 1);
                self.frame.cells[cy * cols + cx] = half_block(top, bot);
            }
        }
    }

    fn sample_height(&self, fx: f32, fy: f32) -> f32 {
        let (pw, ph) = (self.pw, self.ph);
        let fx = fx.clamp(0.0, (pw - 1) as f32);
        let fy = fy.clamp(0.0, (ph - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(pw - 1);
        let y1 = (y0 + 1).min(ph - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let h = |x: usize, y: usize| self.height[y * pw + x];
        let top = h(x0, y0) + (h(x1, y0) - h(x0, y0)) * tx;
        let bot = h(x0, y1) + (h(x1, y1) - h(x0, y1)) * tx;
        top + (bot - top) * ty
    }

    fn compose_braille(&mut self, input: &RenderInput, cols: usize, rows: usize) {
        for cy in 0..rows {
            for cx in 0..cols {
                let mut bits = 0u32;
                for (j, row_bits) in BRAILLE_BITS.iter().enumerate() {
                    for (i, bit) in row_bits.iter().enumerate() {
                        // Char covers 1x2 field pixels; dots sit at sub-pixel
                        // centres and read the bilinearly interpolated height.
                        let fx = cx as f32 + (i as f32 + 0.5) / 2.0 - 0.5;
                        let fy = cy as f32 * 2.0 + (j as f32 + 0.5) / 2.0 - 0.5;
                        let thr = 0.05 + (BAYER_2X4[j][i] as f32 + 0.5) / 8.0 * 0.5;
                        if self.sample_height(fx, fy) > thr {
                            bits |= bit;
                        }
                    }
                }
                let (y0, y1) = (cy * 2, cy * 2 + 1);
                let a = self.color[y0 * self.pw + cx];
                let b = self.color[y1 * self.pw + cx];
                let avg = [
                    (a[0] + b[0]) * 0.5,
                    (a[1] + b[1]) * 0.5,
                    (a[2] + b[2]) * 0.5,
                ];
                let ba = self.backdrop(input, cx, y0);
                let bb = self.backdrop(input, cx, y1);
                let bgl = [
                    (ba[0] + bb[0]) * 0.5 + avg[0] * 0.12,
                    (ba[1] + bb[1]) * 0.5 + avg[1] * 0.12,
                    (ba[2] + bb[2]) * 0.5 + avg[2] * 0.12,
                ];
                let bg_rgb = encode(bgl);
                let bg = if !self.fx.backdrop && input.tint.is_none() && bg_rgb.is_dark() {
                    Color::Reset
                } else {
                    bg_rgb.to_color()
                };
                let cell = if bits == 0 {
                    Cell {
                        ch: ' ',
                        fg: Color::Reset,
                        bg,
                    }
                } else {
                    let boost = 1.7;
                    let fg = encode([
                        avg[0] * boost + bgl[0],
                        avg[1] * boost + bgl[1],
                        avg[2] * boost + bgl[2],
                    ]);
                    Cell {
                        ch: char::from_u32(0x2800 + bits).unwrap_or(' '),
                        fg: fg.to_color(),
                        bg,
                    }
                };
                self.frame.cells[cy * cols + cx] = cell;
            }
        }
    }

    fn compose_glyph(&mut self, input: &RenderInput, cols: usize, rows: usize) {
        let world = input.world;
        let classic = input.palette.scheme == Scheme::Classic;
        let ch_count = world.channels;
        if !classic {
            self.compute_means(world, cols.min(world.w), rows.min(world.h));
        }
        for y in 0..rows {
            for x in 0..cols {
                let bg = if self.fx.backdrop || input.tint.is_some() {
                    let b = self.backdrop(input, x, y);
                    encode(b).to_color()
                } else {
                    Color::Reset
                };
                let mut cell = Cell {
                    ch: ' ',
                    fg: Color::Reset,
                    bg,
                };
                if x < world.w && y < world.h {
                    let (glyph, color) = world.cell_visual(x, y);
                    cell.ch = glyph.chars().next().unwrap_or(' ');
                    cell.fg = if classic {
                        color
                    } else {
                        // Palette color of the locally dominant channel
                        // (relative to its sea level), brightness by excess.
                        let base = (y * world.w + x) * ch_count;
                        let vals = &world.cells[base..base + ch_count];
                        let mut best = 0usize;
                        let mut dev = f32::MIN;
                        for (c, v) in vals.iter().enumerate() {
                            let d = v - self.means[c];
                            if d > dev {
                                dev = d;
                                best = c;
                            }
                        }
                        match input.palette.colors.get(best).copied().flatten() {
                            Some(rgb) => {
                                let k = 0.35 + 0.65 * tonemap(dev.max(0.0), 8.0);
                                let l = decode(rgb);
                                encode([l[0] * k, l[1] * k, l[2] * k]).to_color()
                            }
                            None => Color::DarkGray,
                        }
                    };
                }
                self.frame.cells[y * cols + x] = cell;
            }
        }
    }
}

/// Raw additive mix: (linear light sum, emissive energy, absorbed energy).
#[inline]
pub fn mix_parts(values: &[f32], palette: &[Contribution]) -> ([f32; 3], f32, f32) {
    let mut acc = [0.0f32; 3];
    let mut absorb = 0.0f32;
    let mut energy = 0.0f32;
    for (v, p) in values.iter().zip(palette) {
        let v = v.clamp(0.0, 1.0);
        match p {
            Contribution::Light(rgb) => {
                acc[0] += rgb[0] * v;
                acc[1] += rgb[1] * v;
                acc[2] += rgb[2] * v;
                energy += v;
            }
            Contribution::Absorb => absorb += v,
        }
    }
    (acc, energy, absorb)
}

/// Weighted-average hue of a mix, normalized so its brightest component is
/// 1 and pushed away from gray so dense multi-channel blends stay vivid.
#[inline]
pub fn vivid_hue(acc: [f32; 3], energy: f32) -> [f32; 3] {
    if energy <= 0.0 {
        return [0.0; 3];
    }
    let m = acc[0].max(acc[1]).max(acc[2]);
    if m <= 0.0 {
        return [0.0; 3];
    }
    let c = [acc[0] / m, acc[1] / m, acc[2] / m];
    let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let sat = 1.45;
    [
        (l + (c[0] - l) * sat).clamp(0.0, 1.0),
        (l + (c[1] - l) * sat).clamp(0.0, 1.0),
        (l + (c[2] - l) * sat).clamp(0.0, 1.0),
    ]
}

/// (black, white) energy levels: ~60th and ~99.5th percentiles of `e`
/// computed with a 128-bin histogram over `0..=max_e`.
pub fn exposure_levels(e: &[f32], max_e: f32) -> (f32, f32) {
    if e.is_empty() || max_e <= MIX_FLOOR {
        return (0.0, 1.0);
    }
    const BINS: usize = 128;
    let mut hist = [0u32; BINS];
    let scale = (BINS - 1) as f32 / max_e;
    for &v in e {
        hist[((v.max(0.0) * scale) as usize).min(BINS - 1)] += 1;
    }
    let pick = |q: f32| {
        let target = (e.len() as f32 * q) as u32;
        let mut acc = 0u32;
        for (i, h) in hist.iter().enumerate() {
            acc += h;
            if acc > target {
                return (i as f32 + 0.5) / scale;
            }
        }
        max_e
    };
    let black = pick(0.60);
    let white = pick(0.995).max(black + 0.08);
    (black, white)
}

/// Compose two vertically stacked pixels into one half-block cell.
pub fn half_block(top: Option<Rgb>, bot: Option<Rgb>) -> Cell {
    match (top, bot) {
        (None, None) => Cell::default(),
        (Some(t), None) => Cell {
            ch: '▀',
            fg: t.to_color(),
            bg: Color::Reset,
        },
        (None, Some(b)) => Cell {
            ch: '▄',
            fg: b.to_color(),
            bg: Color::Reset,
        },
        (Some(t), Some(b)) if t == b => Cell {
            ch: ' ',
            fg: Color::Reset,
            bg: t.to_color(),
        },
        (Some(t), Some(b)) => Cell {
            ch: '▀',
            fg: t.to_color(),
            bg: b.to_color(),
        },
    }
}

#[inline]
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Ratatui widget blitting a [`FrameBuf`] with color-depth adaptation.
pub struct FrameWidget<'a> {
    pub frame: &'a FrameBuf,
    pub depth: ColorDepth,
}

impl Widget for FrameWidget<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let rows = self.frame.rows.min(area.height as usize);
        let cols = self.frame.cols.min(area.width as usize);
        for y in 0..rows {
            for x in 0..cols {
                let c = self.frame.get(x, y);
                let cell = buf.get_mut(area.x + x as u16, area.y + y as u16);
                cell.set_char(c.ch);
                cell.set_fg(self.depth.adapt(c.fg));
                cell.set_bg(self.depth.adapt(c.bg));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_with_blob() -> World {
        let mut w = World::from_seed(7, 40, 24, None);
        for v in w.cells.iter_mut() {
            *v = 0.0;
        }
        let ch = w.channels;
        for y in 8..14 {
            for x in 10..20 {
                w.cells[(y * w.w + x) * ch] = 0.8;
            }
        }
        w
    }

    #[test]
    fn mode_cycle_and_scale() {
        let mut m = RenderMode::Glyph;
        for _ in 0..4 {
            m = m.next();
        }
        assert_eq!(m, RenderMode::Glyph);
        assert_eq!(RenderMode::Glyph.field_size(10, 5), (10, 5));
        assert_eq!(RenderMode::HiRes.field_size(10, 5), (10, 10));
        assert_eq!(RenderMode::Braille.field_size(10, 5), (10, 10));
        assert!((RenderMode::Glyph.pixel_aspect() - 2.0).abs() < 1e-6);
        assert!((RenderMode::HiRes.pixel_aspect() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn coordinate_mapping() {
        let canvas = Rect::new(1, 5, 20, 10);
        let g = RenderMode::Glyph;
        let h = RenderMode::HiRes;
        assert_eq!(screen_to_field(0, 5, canvas, g, 100, 100), None);
        assert_eq!(screen_to_field(1, 5, canvas, g, 100, 100), Some((0, 0)));
        assert_eq!(screen_to_field(4, 8, canvas, g, 100, 100), Some((3, 3)));
        assert_eq!(screen_to_field(4, 8, canvas, h, 100, 100), Some((3, 6)));
        assert_eq!(screen_to_field(21, 8, canvas, h, 100, 100), None);
        assert_eq!(screen_to_field(20, 14, canvas, h, 100, 100), Some((19, 18)));
        // Clipped by a small world.
        assert_eq!(screen_to_field(20, 14, canvas, h, 10, 10), None);
    }

    #[test]
    fn half_block_cases() {
        let a = Rgb(10, 20, 30);
        let b = Rgb(200, 0, 0);
        assert_eq!(half_block(None, None), Cell::default());
        assert_eq!(half_block(Some(a), None).ch, '▀');
        assert_eq!(half_block(None, Some(b)).ch, '▄');
        assert_eq!(half_block(None, Some(b)).fg, b.to_color());
        let both = half_block(Some(a), Some(b));
        assert_eq!(
            (both.ch, both.fg, both.bg),
            ('▀', a.to_color(), b.to_color())
        );
        assert_eq!(half_block(Some(a), Some(a)).bg, a.to_color());
    }

    #[test]
    fn render_all_modes_produce_full_frames() {
        let world = world_with_blob();
        let palette = Palette::build(Scheme::Abyss, world.seed, world.channels);
        let tint_field = vec![0.5; world.w * world.h];
        for mode in [
            RenderMode::Glyph,
            RenderMode::HiRes,
            RenderMode::Braille,
            RenderMode::Heat,
        ] {
            for fx in [
                Effects::default(),
                Effects {
                    relief: false,
                    bloom: false,
                    trails: true,
                    backdrop: false,
                },
            ] {
                let mut r = Renderer::new(fx);
                let input = RenderInput {
                    world: &world,
                    mode,
                    palette: &palette,
                    tint: Some(Tint {
                        field: &tint_field,
                        color: Rgb(40, 200, 60),
                    }),
                    time: 1.5,
                };
                // Wider than the world on purpose: must not panic.
                let f = r.render(&input, 50, 12);
                assert_eq!(f.cells.len(), 50 * 12);
                let bright = |c: Color| super::super::color::color_to_rgb(c).luma() > 60;
                let lit = f
                    .cells
                    .iter()
                    .filter(|c| (c.ch != ' ' && bright(c.fg)) || bright(c.bg))
                    .count();
                assert!(lit > 0, "{mode:?} rendered nothing");
            }
        }
    }

    #[test]
    fn hires_blob_is_lit_and_empty_space_default_without_backdrop() {
        let world = world_with_blob();
        let palette = Palette::build(Scheme::Classic, world.seed, world.channels);
        let mut r = Renderer::new(Effects {
            relief: false,
            bloom: false,
            trails: false,
            backdrop: false,
        });
        let input = RenderInput {
            world: &world,
            mode: RenderMode::HiRes,
            palette: &palette,
            tint: None,
            time: 0.0,
        };
        let f = r.render(&input, 30, 10).clone();
        // Row 5 covers field rows 10/11, inside the blob at x=15.
        let c = f.get(15, 5);
        assert_ne!(c.bg, Color::Reset);
        assert_eq!(f.get(0, 0), Cell::default());
    }

    #[test]
    fn trails_leave_a_wake() {
        let mut world = world_with_blob();
        let palette = Palette::build(Scheme::Classic, world.seed, world.channels);
        let mut r = Renderer::new(Effects {
            relief: false,
            bloom: false,
            trails: true,
            backdrop: false,
        });
        {
            let input = RenderInput {
                world: &world,
                mode: RenderMode::HiRes,
                palette: &palette,
                tint: None,
                time: 0.0,
            };
            r.render(&input, 30, 10);
        }
        for v in world.cells.iter_mut() {
            *v = 0.0;
        }
        let input = RenderInput {
            world: &world,
            mode: RenderMode::HiRes,
            palette: &palette,
            tint: None,
            time: 0.0,
        };
        let f = r.render(&input, 30, 10);
        assert_ne!(f.get(15, 5), Cell::default(), "afterimage expected");
    }

    #[test]
    fn exposure_cancels_uniform_haze() {
        // 70% haze at 0.6, 30% creatures at 2.0.
        let mut e = vec![0.6; 700];
        e.extend(vec![2.0; 300]);
        let (black, white) = exposure_levels(&e, 2.0);
        assert!(black > 0.55 && black < 0.65, "black={black}");
        assert!(white > 1.9, "white={white}");
        // Sparse field: black stays at zero.
        let mut sparse = vec![0.0; 900];
        sparse.extend(vec![1.0; 100]);
        assert!(exposure_levels(&sparse, 1.0).0 < 0.01);
        assert_eq!(exposure_levels(&[], 0.0), (0.0, 1.0));
    }

    #[test]
    fn vivid_hue_normalizes() {
        let c = vivid_hue([0.5, 0.25, 0.0], 1.0);
        assert!((c[0] - 1.0).abs() < 1e-6);
        assert!(c[1] < 0.5);
        assert_eq!(vivid_hue([0.0; 3], 0.0), [0.0; 3]);
        let gray = vivid_hue([0.3, 0.3, 0.3], 1.0);
        assert!(gray.iter().all(|v| (v - 1.0).abs() < 1e-5));
    }

    #[test]
    fn governor_sheds_and_restores() {
        let mut r = Renderer::new(Effects::default());
        for _ in 0..60 {
            r.govern(40.0);
        }
        assert_eq!(r.shed, 2);
        assert!(!r.bloom_on() && !r.relief_on());
        assert!(r.fx_label().contains("auto-lite"));
        for _ in 0..2000 {
            r.govern(0.1);
        }
        assert_eq!(r.shed, 0);
        assert!(r.bloom_on() && r.relief_on());
    }

    #[test]
    fn hires_render_fits_budget_at_200x60() {
        let mut world = World::from_seed(11, 200, 120, None);
        for _ in 0..4 {
            world.seed_life();
        }
        let palette = Palette::build(Scheme::Aurora, world.seed, world.channels);
        let mut r = Renderer::new(Effects {
            trails: true,
            ..Effects::default()
        });
        let input = RenderInput {
            world: &world,
            mode: RenderMode::HiRes,
            palette: &palette,
            tint: None,
            time: 0.0,
        };
        let start = Instant::now();
        for _ in 0..5 {
            r.render_untimed(&input, 200, 60);
        }
        let ms = start.elapsed().as_secs_f32() * 1000.0 / 5.0;
        eprintln!("hi-res 200x60 render: {ms:.2} ms/frame");
        // Generous bound so debug-mode CI doesn't flake; release is ~1-3ms.
        assert!(ms < 400.0);
    }
}
