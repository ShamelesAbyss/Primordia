//! Per-universe procedural palettes.
//!
//! Every palette has 13 slots matching the simulation's channel set. Slot 11
//! (the "black" channel) is always an absorber: it darkens instead of
//! emitting light, so it reads as shadow / dark matter in every scheme.

use super::color::{channel_palette, color_to_rgb, Contribution, Rgb};
use ratatui::style::Color;

pub const SLOTS: usize = 13;
pub const ABSORBER_SLOT: usize = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    Classic,
    Analogous,
    Triadic,
    Abyss,
    Ember,
    Aurora,
}

impl Scheme {
    pub const PROCEDURAL: [Scheme; 5] = [
        Scheme::Analogous,
        Scheme::Triadic,
        Scheme::Abyss,
        Scheme::Ember,
        Scheme::Aurora,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Scheme::Classic => "classic",
            Scheme::Analogous => "analogous",
            Scheme::Triadic => "triadic",
            Scheme::Abyss => "abyss",
            Scheme::Ember => "ember",
            Scheme::Aurora => "aurora",
        }
    }

    /// Scheme a universe "naturally" has, derived from its seed.
    pub fn for_seed(seed: u64) -> Scheme {
        let idx = (splitmix64(seed ^ 0x9A1E_77E5) % Self::PROCEDURAL.len() as u64) as usize;
        Self::PROCEDURAL[idx]
    }
}

/// User-facing palette selection, cycled with `P`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteChoice {
    /// Seed-derived procedural scheme (changes with each universe).
    Auto,
    Fixed(Scheme),
}

impl PaletteChoice {
    pub fn next(self) -> Self {
        use Scheme::*;
        match self {
            PaletteChoice::Auto => PaletteChoice::Fixed(Classic),
            PaletteChoice::Fixed(Classic) => PaletteChoice::Fixed(Analogous),
            PaletteChoice::Fixed(Analogous) => PaletteChoice::Fixed(Triadic),
            PaletteChoice::Fixed(Triadic) => PaletteChoice::Fixed(Abyss),
            PaletteChoice::Fixed(Abyss) => PaletteChoice::Fixed(Ember),
            PaletteChoice::Fixed(Ember) => PaletteChoice::Fixed(Aurora),
            PaletteChoice::Fixed(Aurora) => PaletteChoice::Auto,
        }
    }

    pub fn resolve(self, seed: u64) -> Scheme {
        match self {
            PaletteChoice::Auto => Scheme::for_seed(seed),
            PaletteChoice::Fixed(s) => s,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Palette {
    pub scheme: Scheme,
    pub seed: u64,
    /// `None` marks an absorbing channel.
    pub colors: Vec<Option<Rgb>>,
    pub contributions: Vec<Contribution>,
}

impl Palette {
    pub fn build(scheme: Scheme, seed: u64, channels: usize) -> Self {
        let slots: Vec<Option<Rgb>> = match scheme {
            Scheme::Classic => (0..SLOTS)
                .map(|c| {
                    let rgb = color_to_rgb(primordia_classic(c));
                    (!rgb.is_dark()).then_some(rgb)
                })
                .collect(),
            _ => procedural(scheme, seed),
        };
        let colors: Vec<Option<Rgb>> = (0..channels).map(|c| slots[c % SLOTS]).collect();
        let contributions = channel_palette(channels, |c| match colors[c] {
            Some(rgb) => rgb.to_color(),
            None => Color::Black,
        });
        Self {
            scheme,
            seed,
            colors,
            contributions,
        }
    }

    /// Color used for labels/brush indicators (absorbers shown as gray).
    pub fn label_color(&self, c: usize) -> Color {
        if self.scheme == Scheme::Classic {
            return primordia_classic(c);
        }
        match self.colors.get(c).copied().flatten() {
            Some(rgb) => rgb.to_color(),
            None => Color::DarkGray,
        }
    }

    pub fn matches(&self, scheme: Scheme, seed: u64, channels: usize) -> bool {
        self.scheme == scheme
            && self.colors.len() == channels
            && (scheme == Scheme::Classic || self.seed == seed)
    }
}

/// The original fixed palette (mirrors `World::channel_color`).
pub fn primordia_classic(c: usize) -> Color {
    crate::World::channel_color(c)
}

fn procedural(scheme: Scheme, seed: u64) -> Vec<Option<Rgb>> {
    let mut rng = SplitMix(seed ^ (scheme as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
    let base = rng.unit() * 360.0;
    (0..SLOTS)
        .map(|i| {
            if i == ABSORBER_SLOT {
                return None;
            }
            let j = rng.unit();
            let k = rng.unit();
            let (l, c, h) = match scheme {
                Scheme::Analogous => (
                    0.66 + 0.22 * k,
                    0.13 + 0.07 * j,
                    base + (i as f32 - 6.0) * 9.0 + (j - 0.5) * 6.0,
                ),
                Scheme::Triadic => (
                    0.64 + 0.24 * k,
                    0.14 + 0.06 * j,
                    base + [0.0, 120.0, 240.0][i % 3] + (j - 0.5) * 22.0,
                ),
                Scheme::Abyss => {
                    // Bioluminescent deep sea: cyan→violet, rare magenta sparks.
                    let h = if i % 5 == 4 {
                        325.0 + 20.0 * j
                    } else {
                        175.0 + 115.0 * k
                    };
                    (0.62 + 0.28 * j, 0.11 + 0.09 * k, h)
                }
                Scheme::Ember => {
                    if i == SLOTS - 1 {
                        (0.97, 0.03, 85.0)
                    } else {
                        (0.55 + 0.33 * k, 0.15 + 0.06 * j, 18.0 + 70.0 * k)
                    }
                }
                Scheme::Aurora => {
                    let h = if i % 3 == 2 {
                        285.0 + 40.0 * j
                    } else {
                        135.0 + 60.0 * j
                    };
                    (0.68 + 0.22 * k, 0.12 + 0.08 * j, h)
                }
                Scheme::Classic => unreachable!(),
            };
            Some(oklch_to_rgb(l, c, h))
        })
        .collect()
}

/// OKLCH (L 0..1, C ~0..0.37, hue in degrees) → gamut-clipped sRGB.
pub fn oklch_to_rgb(l: f32, c: f32, h_deg: f32) -> Rgb {
    let h = h_deg.to_radians();
    // Reduce chroma until in gamut (cheap binary-ish walk).
    let mut chroma = c;
    for _ in 0..8 {
        let (r, g, b) = oklab_to_linear(l, chroma * h.cos(), chroma * h.sin());
        if (-0.001..=1.001).contains(&r)
            && (-0.001..=1.001).contains(&g)
            && (-0.001..=1.001).contains(&b)
        {
            break;
        }
        chroma *= 0.8;
    }
    let (r, g, b) = oklab_to_linear(l, chroma * h.cos(), chroma * h.sin());
    let enc = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as u8
    };
    Rgb(enc(r), enc(g), enc(b))
}

fn oklab_to_linear(l: f32, a: f32, b: f32) -> (f32, f32, f32) {
    let l_ = l + 0.396_337_78 * a + 0.215_803_76 * b;
    let m_ = l - 0.105_561_346 * a - 0.063_854_17 * b;
    let s_ = l - 0.089_484_18 * a - 1.291_485_5 * b;
    let (l3, m3, s3) = (l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_);
    (
        4.076_741_7 * l3 - 3.307_711_6 * m3 + 0.230_969_94 * s3,
        -1.268_438 * l3 + 2.609_757_4 * m3 - 0.341_319_38 * s3,
        -0.004_196_086_3 * l3 - 0.703_418_6 * m3 + 1.707_614_7 * s3,
    )
}

pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct SplitMix(u64);

impl SplitMix {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (splitmix64(self.0) >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palettes_are_deterministic_and_sized() {
        for scheme in Scheme::PROCEDURAL {
            let a = Palette::build(scheme, 42, 13);
            let b = Palette::build(scheme, 42, 13);
            assert_eq!(a.colors, b.colors);
            assert_eq!(a.colors.len(), 13);
            assert_eq!(a.colors[ABSORBER_SLOT], None);
            assert_eq!(a.contributions[ABSORBER_SLOT], Contribution::Absorb);
            assert!(a.colors.iter().flatten().all(|c| c.luma() > 40));
            let c = Palette::build(scheme, 43, 13);
            assert_ne!(a.colors, c.colors, "{scheme:?} ignores seed");
        }
    }

    #[test]
    fn classic_matches_world_colors() {
        let p = Palette::build(Scheme::Classic, 7, 13);
        assert_eq!(p.colors[0], Some(color_to_rgb(Color::Cyan)));
        assert_eq!(p.colors[11], None);
        assert_eq!(p.label_color(3), Color::Red);
        assert!(p.matches(Scheme::Classic, 999, 13));
    }

    #[test]
    fn palette_wraps_extra_channels() {
        let p = Palette::build(Scheme::Ember, 1, 15);
        assert_eq!(p.colors[13], p.colors[0]);
    }

    #[test]
    fn choice_cycle_is_closed() {
        let mut c = PaletteChoice::Auto;
        let mut seen = 0;
        loop {
            c = c.next();
            seen += 1;
            if c == PaletteChoice::Auto {
                break;
            }
            assert!(seen < 20);
        }
        assert_eq!(seen, 7);
        assert!(Scheme::PROCEDURAL.contains(&PaletteChoice::Auto.resolve(12345)));
    }

    #[test]
    fn oklch_extremes() {
        assert_eq!(oklch_to_rgb(0.0, 0.0, 0.0), Rgb(0, 0, 0));
        let w = oklch_to_rgb(1.0, 0.0, 0.0);
        assert!(w.0 >= 254 && w.1 >= 254 && w.2 >= 254);
        // Out-of-gamut request is clipped, not wrapped.
        let _ = oklch_to_rgb(0.7, 0.4, 140.0);
    }
}
