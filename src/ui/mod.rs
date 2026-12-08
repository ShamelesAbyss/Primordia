//! Terminal UI helpers: pure color math, field rendering, brushes, telemetry
//! history and frame export. Everything here is free of terminal I/O so it
//! can be unit tested; `main.rs` wires it into the interactive loop.

pub mod brush;
pub mod color;
pub mod export;
pub mod field;
pub mod help;
pub mod palette;
pub mod ring;
