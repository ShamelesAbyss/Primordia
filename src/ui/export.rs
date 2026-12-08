//! Frame export: ANSI art (`.ans`) of the rendered frame and a
//! dependency-free binary PPM (`.ppm`) of the whole field.

use super::color::color_to_rgb;
use super::field::{Effects, FrameBuf, RenderInput, RenderMode, Renderer};
use super::palette::Palette;
use crate::World;
use ratatui::style::Color;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub const SNAPSHOT_DIR: &str = "saves/snapshots";

/// Serialize a frame as truecolor ANSI text, one terminal row per line.
pub fn frame_to_ansi(frame: &FrameBuf) -> String {
    let mut out = String::with_capacity(frame.cells.len() * 12);
    for y in 0..frame.rows {
        let mut fg: Option<Color> = None;
        let mut bg: Option<Color> = None;
        for x in 0..frame.cols {
            let c = frame.get(x, y);
            if fg != Some(c.fg) {
                push_sgr(&mut out, c.fg, true);
                fg = Some(c.fg);
            }
            if bg != Some(c.bg) {
                push_sgr(&mut out, c.bg, false);
                bg = Some(c.bg);
            }
            out.push(c.ch);
        }
        out.push_str("\x1b[0m\n");
    }
    out
}

fn push_sgr(out: &mut String, c: Color, fg: bool) {
    if c == Color::Reset {
        out.push_str(if fg { "\x1b[39m" } else { "\x1b[49m" });
        return;
    }
    let rgb = color_to_rgb(c);
    let _ = write!(
        out,
        "\x1b[{};2;{};{};{}m",
        if fg { 38 } else { 48 },
        rgb.0,
        rgb.1,
        rgb.2
    );
}

/// Binary PPM (P6) of the entire field, rendered with the hi-res pipeline
/// (auto-exposure, relief, bloom, deep-sea backdrop) at one pixel per cell.
pub fn field_to_ppm(world: &World, palette: &Palette) -> Vec<u8> {
    let mut r = Renderer::new(Effects {
        trails: false,
        ..Effects::default()
    });
    let input = RenderInput {
        world,
        mode: RenderMode::HiRes,
        palette,
        tint: None,
        time: 0.0,
    };
    r.render_untimed(&input, world.w, world.h / 2);
    let (w, h, px) = r.pixel_image(&input);
    let header = format!("P6\n{w} {h}\n255\n");
    let mut out = Vec::with_capacity(header.len() + px.len() * 3);
    out.extend_from_slice(header.as_bytes());
    for c in px {
        out.extend_from_slice(&[c.0, c.1, c.2]);
    }
    out
}

pub fn snapshot_stem(seed: u64, tick: u64) -> String {
    format!("primordia-{seed}-{tick}")
}

/// Write both `.ans` and `.ppm` snapshots into `dir`; returns the paths.
pub fn write_snapshot(
    dir: &Path,
    world: &World,
    palette: &Palette,
    frame: &FrameBuf,
) -> std::io::Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(dir)?;
    let stem = snapshot_stem(world.seed, world.tick);
    let ans = dir.join(format!("{stem}.ans"));
    let ppm = dir.join(format!("{stem}.ppm"));
    std::fs::write(&ans, frame_to_ansi(frame))?;
    std::fs::write(&ppm, field_to_ppm(world, palette))?;
    Ok((ans, ppm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::field::Cell;
    use crate::ui::palette::Scheme;

    #[test]
    fn ansi_rows_and_codes() {
        let mut f = FrameBuf::default();
        f.reset(2, 2);
        f.cells[0] = Cell {
            ch: '▀',
            fg: Color::Rgb(1, 2, 3),
            bg: Color::Rgb(4, 5, 6),
        };
        f.cells[1] = f.cells[0];
        let s = frame_to_ansi(&f);
        assert_eq!(s.lines().count(), 2);
        assert!(s.starts_with("\x1b[38;2;1;2;3m\x1b[48;2;4;5;6m▀▀"));
        // Repeated colors are not re-emitted.
        assert_eq!(s.matches("38;2;1;2;3").count(), 1);
        assert!(s.contains("\x1b[39m\x1b[49m  \x1b[0m"));
    }

    #[test]
    fn ppm_layout_and_write() {
        let mut w = World::from_seed(5, 30, 14, None);
        w.cells.iter_mut().for_each(|v| *v = 0.0);
        w.cells[0] = 1.0;
        let p = Palette::build(Scheme::Classic, w.seed, w.channels);
        let bytes = field_to_ppm(&w, &p);
        let header = b"P6\n30 14\n255\n";
        assert!(bytes.starts_with(header));
        assert_eq!(bytes.len(), header.len() + 30 * 14 * 3);
        let px = |i: usize| {
            let o = header.len() + i * 3;
            bytes[o] as u32 + bytes[o + 1] as u32 + bytes[o + 2] as u32
        };
        // The lit cell outshines empty (backdrop-only) space.
        assert!(
            px(0) > px(15 + 7 * 30) + 30,
            "{} vs {}",
            px(0),
            px(15 + 7 * 30)
        );

        let dir = std::env::temp_dir().join(format!("primordia-snap-{}", std::process::id()));
        let mut f = FrameBuf::default();
        f.reset(3, 1);
        let (ans, ppm) = write_snapshot(&dir, &w, &p, &f).unwrap();
        assert!(ans.ends_with(format!("{}.ans", snapshot_stem(w.seed, w.tick))));
        assert!(ppm.exists() && ans.exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
