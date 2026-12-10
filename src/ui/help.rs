//! Key binding reference and the centered help overlay.

use ratatui::layout::Rect;

/// (keys, description) pairs grouped by section.
pub const BINDINGS: &[(&str, &[(&str, &str)])] = &[
    (
        "Universe",
        &[
            ("q / Esc", "save & quit"),
            ("s", "save genome + chronicle"),
            ("r", "rebirth new universe"),
            ("l / L", "load random / best genome"),
            ("m / n", "mutate current / best"),
            ("b / B", "breed best two / random two"),
            ("g", "toggle CPU / GPU engine"),
            ("G", "GPU detail: auto / 1x / 2x / 3x"),
        ],
    ),
    (
        "Time",
        &[
            ("space", "pause / resume"),
            (".", "single step (while paused)"),
            ("+ / -", "sim speed 0.25x .. 8x"),
        ],
    ),
    (
        "Vision",
        &[
            ("v", "view: glyph / hi-res / braille / heat"),
            ("P", "palette: auto / classic / procedural"),
            ("T", "motion trails"),
            ("x", "relief + bloom lighting"),
            ("D", "deep-sea backdrop"),
            ("C", "truecolor / 256-color"),
            ("t", "telemetry sparklines"),
            ("p", "snapshot .ans + .ppm"),
        ],
    ),
    (
        "Intervention",
        &[
            ("left drag", "paint life"),
            ("right drag", "erase life"),
            ("wheel / [ ]", "brush size"),
            ("1-9, 0 / c", "brush channel / cycle"),
        ],
    ),
    ("Help", &[("? / h", "toggle this help")]),
];

/// One-line hint for the footer.
pub const HINT: &str =
    "? help  q quit  space pause  v view  P palette  T trails  t telemetry  p snap  mouse paints";

pub fn line_count() -> usize {
    BINDINGS.iter().map(|(_, b)| b.len() + 1).sum::<usize>() + BINDINGS.len() - 1
}

/// Rectangle of at most `w x h` centered in `area` (clamped to fit).
pub fn centered_rect(w: u16, h: u16, area: Rect) -> Rect {
    let w = w.min(area.width);
    let h = h.min(area.height);
    Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centered_rect_fits() {
        let area = Rect::new(0, 0, 100, 40);
        assert_eq!(centered_rect(50, 20, area), Rect::new(25, 10, 50, 20));
        let small = Rect::new(2, 3, 10, 5);
        let r = centered_rect(50, 20, small);
        assert_eq!(r, Rect::new(2, 3, 10, 5));
    }

    #[test]
    fn bindings_cover_core_keys() {
        let keys: Vec<&str> = BINDINGS
            .iter()
            .flat_map(|(_, b)| b.iter().map(|(k, _)| *k))
            .collect();
        for k in ["s", "r", "g", "space", "v", "p", "t", "? / h"] {
            assert!(keys.contains(&k), "missing {k}");
        }
        assert!(line_count() > 20);
    }
}
