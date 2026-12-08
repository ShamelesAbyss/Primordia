//! Pure color math: channel palettes, additive truecolor mixing with tone
//! mapping, and a heat palette for total-mass view.

use ratatui::style::Color;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rgb(pub u8, pub u8, pub u8);

impl Rgb {
    pub const BLACK: Rgb = Rgb(0, 0, 0);

    pub fn to_color(self) -> Color {
        Color::Rgb(self.0, self.1, self.2)
    }

    /// Perceived brightness 0..255 (Rec. 601 luma).
    pub fn luma(self) -> u8 {
        (0.299 * self.0 as f32 + 0.587 * self.1 as f32 + 0.114 * self.2 as f32).round() as u8
    }

    pub fn is_dark(self) -> bool {
        self.0 < 4 && self.1 < 4 && self.2 < 4
    }
}

/// Approximate sRGB for ratatui colors (named colors use vivid xterm-ish
/// values so the mix reads like the glyph view).
pub fn color_to_rgb(c: Color) -> Rgb {
    match c {
        Color::Rgb(r, g, b) => Rgb(r, g, b),
        Color::Black | Color::Reset => Rgb(0, 0, 0),
        Color::Red => Rgb(230, 40, 40),
        Color::Green => Rgb(30, 220, 60),
        Color::Yellow => Rgb(255, 210, 0),
        Color::Blue => Rgb(50, 90, 255),
        Color::Magenta => Rgb(220, 40, 220),
        Color::Cyan => Rgb(0, 220, 230),
        Color::Gray => Rgb(190, 190, 190),
        Color::DarkGray => Rgb(110, 110, 110),
        Color::LightRed => Rgb(255, 110, 110),
        Color::LightGreen => Rgb(150, 255, 90),
        Color::LightYellow => Rgb(255, 255, 140),
        Color::LightBlue => Rgb(120, 160, 255),
        Color::LightMagenta => Rgb(255, 120, 220),
        Color::LightCyan => Rgb(140, 255, 255),
        Color::White => Rgb(240, 240, 240),
        Color::Indexed(i) => indexed_to_rgb(i),
    }
}

fn indexed_to_rgb(i: u8) -> Rgb {
    match i {
        16..=231 => {
            let i = i - 16;
            let lvl = |v: u8| if v == 0 { 0 } else { 55 + v * 40 };
            Rgb(lvl(i / 36), lvl((i / 6) % 6), lvl(i % 6))
        }
        232..=255 => {
            let g = 8 + (i - 232) * 10;
            Rgb(g, g, g)
        }
        _ => Rgb(128, 128, 128),
    }
}

/// How a channel contributes to the additive mix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Contribution {
    /// Emits light of this color.
    Light([f32; 3]),
    /// "Dark matter" channel: absorbs light (multiplicative darkening).
    Absorb,
}

/// Linear-ish contribution for every channel of a world. Pure black channels
/// become absorbers so they stay visible as shadows instead of vanishing.
pub fn channel_palette(channels: usize, color_of: impl Fn(usize) -> Color) -> Vec<Contribution> {
    (0..channels)
        .map(|c| {
            let rgb = color_to_rgb(color_of(c));
            if rgb.is_dark() {
                Contribution::Absorb
            } else {
                Contribution::Light([
                    srgb_to_linear(rgb.0),
                    srgb_to_linear(rgb.1),
                    srgb_to_linear(rgb.2),
                ])
            }
        })
        .collect()
}

pub fn srgb_to_linear(v: u8) -> f32 {
    (v as f32 / 255.0).powf(2.2)
}

pub fn linear_to_srgb(v: f32) -> u8 {
    (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8
}

/// Exponential tone mapping: maps 0..inf energy onto 0..1 smoothly.
pub fn tonemap(x: f32, exposure: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        1.0 - (-x * exposure).exp()
    }
}

/// Energy below which a cell is considered empty (rendered as background).
pub const MIX_FLOOR: f32 = 0.006;
pub const DEFAULT_EXPOSURE: f32 = 2.4;

/// Additive mix in linear light, tone mapped to 0..1 per component.
/// Returns `(linear_rgb, emissive_energy)`; energy below [`MIX_FLOOR`]
/// yields black.
#[inline]
pub fn mix_linear(values: &[f32], palette: &[Contribution], exposure: f32) -> ([f32; 3], f32) {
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
    if energy < MIX_FLOOR {
        return ([0.0; 3], energy);
    }
    let shade = (1.0 - absorb * 0.75).clamp(0.15, 1.0);
    (
        [
            tonemap(acc[0], exposure) * shade,
            tonemap(acc[1], exposure) * shade,
            tonemap(acc[2], exposure) * shade,
        ],
        energy,
    )
}

const LUT_SIZE: usize = 4096;

fn encode_lut() -> &'static [u8; LUT_SIZE + 1] {
    static LUT: std::sync::OnceLock<[u8; LUT_SIZE + 1]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0u8; LUT_SIZE + 1];
        for (i, v) in t.iter_mut().enumerate() {
            *v = linear_to_srgb(i as f32 / LUT_SIZE as f32);
        }
        t
    })
}

/// Fast linear → sRGB byte via lookup table (hot path of every renderer).
#[inline]
pub fn encode_fast(v: f32) -> u8 {
    let lut = encode_lut();
    let i = (v.clamp(0.0, 1.0) * LUT_SIZE as f32) as usize;
    lut[i]
}

/// Convert a linear 0..1 triple to sRGB bytes.
#[inline]
pub fn encode(lin: [f32; 3]) -> Rgb {
    Rgb(
        encode_fast(lin[0]),
        encode_fast(lin[1]),
        encode_fast(lin[2]),
    )
}

pub fn decode(rgb: Rgb) -> [f32; 3] {
    [
        srgb_to_linear(rgb.0),
        srgb_to_linear(rgb.1),
        srgb_to_linear(rgb.2),
    ]
}

/// Terminal color capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorDepth {
    TrueColor,
    Ansi256,
}

impl ColorDepth {
    /// Detect from `PRIMORDIA_COLOR` (override: `truecolor`/`256`) or
    /// `COLORTERM` (`truecolor`/`24bit`).
    pub fn detect() -> Self {
        Self::from_env(
            std::env::var("PRIMORDIA_COLOR").ok().as_deref(),
            std::env::var("COLORTERM").ok().as_deref(),
        )
    }

    pub fn from_env(override_var: Option<&str>, colorterm: Option<&str>) -> Self {
        match override_var.map(|s| s.to_ascii_lowercase()) {
            Some(s) if s == "256" || s == "ansi256" => return ColorDepth::Ansi256,
            Some(s) if s == "truecolor" || s == "24bit" => return ColorDepth::TrueColor,
            _ => {}
        }
        match colorterm.map(|s| s.to_ascii_lowercase()) {
            Some(s) if s.contains("truecolor") || s.contains("24bit") => ColorDepth::TrueColor,
            _ => ColorDepth::Ansi256,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ColorDepth::TrueColor => "24bit",
            ColorDepth::Ansi256 => "256c",
        }
    }

    pub fn toggle(self) -> Self {
        match self {
            ColorDepth::TrueColor => ColorDepth::Ansi256,
            ColorDepth::Ansi256 => ColorDepth::TrueColor,
        }
    }

    /// Adapt a color to this depth (only RGB colors are quantized).
    #[inline]
    pub fn adapt(self, c: Color) -> Color {
        match (self, c) {
            (ColorDepth::Ansi256, Color::Rgb(r, g, b)) => {
                Color::Indexed(rgb_to_ansi256(Rgb(r, g, b)))
            }
            _ => c,
        }
    }
}

/// Nearest xterm-256 index (6x6x6 cube or 24-step gray ramp).
pub fn rgb_to_ansi256(c: Rgb) -> u8 {
    const LV: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let near = |v: u8| -> usize {
        let mut best = 0;
        for (i, l) in LV.iter().enumerate() {
            if (*l as i32 - v as i32).abs() < (LV[best] as i32 - v as i32).abs() {
                best = i;
            }
        }
        best
    };
    let (ri, gi, bi) = (near(c.0), near(c.1), near(c.2));
    let cube = Rgb(LV[ri], LV[gi], LV[bi]);
    let avg = (c.0 as u32 + c.1 as u32 + c.2 as u32) / 3;
    let gi_idx = (((avg as i32 - 8).max(0) + 5) / 10).min(23) as u8;
    let gv = 8 + gi_idx * 10;
    let gray = Rgb(gv, gv, gv);
    let d = |a: Rgb, b: Rgb| {
        let dr = a.0 as i32 - b.0 as i32;
        let dg = a.1 as i32 - b.1 as i32;
        let db = a.2 as i32 - b.2 as i32;
        dr * dr + dg * dg + db * db
    };
    if d(gray, c) < d(cube, c) {
        232 + gi_idx
    } else {
        16 + (36 * ri + 6 * gi + bi) as u8
    }
}

/// Additively mix all channel values (0..1 each) into one truecolor value.
/// Returns `None` for effectively empty cells so callers can use the
/// terminal's default background.
pub fn mix_channels(values: &[f32], palette: &[Contribution], exposure: f32) -> Option<Rgb> {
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
    if energy < MIX_FLOOR {
        return None;
    }
    let shade = (1.0 - absorb * 0.75).clamp(0.15, 1.0);
    let out = Rgb(
        linear_to_srgb(tonemap(acc[0], exposure) * shade),
        linear_to_srgb(tonemap(acc[1], exposure) * shade),
        linear_to_srgb(tonemap(acc[2], exposure) * shade),
    );
    if out.is_dark() {
        None
    } else {
        Some(out)
    }
}

/// Heat palette (black → indigo → crimson → orange → yellow → white) for a
/// normalized intensity `t` in 0..1.
pub fn heat(t: f32) -> Rgb {
    const STOPS: [(f32, [f32; 3]); 6] = [
        (0.00, [0.0, 0.0, 0.0]),
        (0.18, [40.0, 10.0, 90.0]),
        (0.42, [180.0, 20.0, 70.0]),
        (0.65, [250.0, 110.0, 20.0]),
        (0.85, [255.0, 220.0, 60.0]),
        (1.00, [255.0, 255.0, 240.0]),
    ];
    let t = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
            let lerp = |a: f32, b: f32| (a + (b - a) * f).round() as u8;
            return Rgb(lerp(c0[0], c1[0]), lerp(c0[1], c1[1]), lerp(c0[2], c1[2]));
        }
    }
    Rgb(255, 255, 240)
}

/// Heat color for the summed channel mass of a cell, or `None` if empty.
pub fn heat_for_total(total: f32) -> Option<Rgb> {
    if total < MIX_FLOOR {
        return None;
    }
    let c = heat(tonemap(total, 1.3));
    if c.is_dark() {
        None
    } else {
        Some(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pal() -> Vec<Contribution> {
        channel_palette(3, |c| match c {
            0 => Color::Rgb(255, 0, 0),
            1 => Color::Rgb(0, 0, 255),
            _ => Color::Black,
        })
    }

    #[test]
    fn black_channel_absorbs() {
        let p = pal();
        assert_eq!(p[2], Contribution::Absorb);
        let lit = mix_channels(&[0.5, 0.0, 0.0], &p, DEFAULT_EXPOSURE).unwrap();
        let shaded = mix_channels(&[0.5, 0.0, 0.8], &p, DEFAULT_EXPOSURE).unwrap();
        assert!(shaded.0 < lit.0);
        // Absorber alone emits nothing.
        assert_eq!(mix_channels(&[0.0, 0.0, 1.0], &p, DEFAULT_EXPOSURE), None);
    }

    #[test]
    fn empty_is_none_and_mix_is_additive() {
        let p = pal();
        assert_eq!(mix_channels(&[0.0, 0.0, 0.0], &p, DEFAULT_EXPOSURE), None);
        assert_eq!(mix_channels(&[0.001, 0.0, 0.0], &p, DEFAULT_EXPOSURE), None);
        let red = mix_channels(&[0.6, 0.0, 0.0], &p, DEFAULT_EXPOSURE).unwrap();
        assert!(red.0 > 100 && red.1 == 0 && red.2 == 0);
        let purple = mix_channels(&[0.6, 0.6, 0.0], &p, DEFAULT_EXPOSURE).unwrap();
        assert_eq!(purple.0, red.0);
        assert!(purple.2 > 100);
    }

    #[test]
    fn mix_is_monotonic_and_saturates() {
        let p = pal();
        let mut prev = 0u8;
        for i in 1..=20 {
            let v = i as f32 / 20.0;
            let c = mix_channels(&[v, 0.0, 0.0], &p, DEFAULT_EXPOSURE).unwrap();
            assert!(c.0 >= prev);
            prev = c.0;
        }
        // Many overlapping channels must never overflow.
        let many = channel_palette(13, |_| Color::White);
        let c = mix_channels(&[1.0; 13], &many, DEFAULT_EXPOSURE).unwrap();
        assert!(c.0 >= 250);
    }

    #[test]
    fn tonemap_bounds() {
        assert_eq!(tonemap(0.0, 2.0), 0.0);
        assert_eq!(tonemap(-1.0, 2.0), 0.0);
        assert!(tonemap(100.0, 2.0) <= 1.0);
        assert!(tonemap(0.5, 2.0) < tonemap(1.0, 2.0));
    }

    #[test]
    fn gamma_roundtrip() {
        for v in [0u8, 1, 64, 128, 200, 255] {
            let back = linear_to_srgb(srgb_to_linear(v));
            assert!((back as i32 - v as i32).abs() <= 1, "{v} -> {back}");
        }
    }

    #[test]
    fn heat_endpoints_and_monotonic_luma() {
        assert_eq!(heat(0.0), Rgb(0, 0, 0));
        assert_eq!(heat(1.0), Rgb(255, 255, 240));
        assert_eq!(heat(f32::NAN), Rgb(0, 0, 0));
        let mut prev = 0;
        for i in 0..=50 {
            let l = heat(i as f32 / 50.0).luma();
            assert!(l + 2 >= prev, "luma regressed at {i}");
            prev = l;
        }
        assert_eq!(heat_for_total(0.0), None);
        assert!(heat_for_total(2.0).is_some());
    }

    #[test]
    fn mix_linear_agrees_with_mix_channels() {
        let p = pal();
        let v = [0.4, 0.2, 0.1];
        let (lin, e) = mix_linear(&v, &p, DEFAULT_EXPOSURE);
        assert!((e - 0.6).abs() < 1e-6);
        let a = encode(lin);
        let b = mix_channels(&v, &p, DEFAULT_EXPOSURE).unwrap();
        for (x, y) in [(a.0, b.0), (a.1, b.1), (a.2, b.2)] {
            assert!((x as i32 - y as i32).abs() <= 2, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn color_depth_detection_and_quantize() {
        use ColorDepth::*;
        assert_eq!(ColorDepth::from_env(None, Some("truecolor")), TrueColor);
        assert_eq!(ColorDepth::from_env(None, Some("24bit")), TrueColor);
        assert_eq!(ColorDepth::from_env(None, None), Ansi256);
        assert_eq!(
            ColorDepth::from_env(Some("256"), Some("truecolor")),
            Ansi256
        );
        assert_eq!(ColorDepth::from_env(Some("truecolor"), None), TrueColor);
        assert_eq!(rgb_to_ansi256(Rgb(255, 0, 0)), 196);
        assert_eq!(rgb_to_ansi256(Rgb(0, 0, 0)), 16);
        assert_eq!(rgb_to_ansi256(Rgb(128, 128, 128)), 244);
        assert_eq!(
            Ansi256.adapt(Color::Rgb(255, 255, 255)),
            Color::Indexed(231)
        );
        assert_eq!(Ansi256.adapt(Color::Cyan), Color::Cyan);
        assert_eq!(TrueColor.adapt(Color::Rgb(1, 2, 3)), Color::Rgb(1, 2, 3));
    }

    #[test]
    fn named_colors_map() {
        assert_eq!(color_to_rgb(Color::Rgb(1, 2, 3)), Rgb(1, 2, 3));
        assert_eq!(color_to_rgb(Color::Black), Rgb::BLACK);
        assert_eq!(color_to_rgb(Color::Indexed(16)), Rgb(0, 0, 0));
        assert_eq!(color_to_rgb(Color::Indexed(231)), Rgb(255, 255, 255));
    }
}
