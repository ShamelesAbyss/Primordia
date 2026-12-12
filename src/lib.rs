//! Primordia: infinite artificial life in the terminal.
//!
//! The library exposes the simulation core so it can be tested, benchmarked
//! and driven headlessly; the `primordia` binary layers the terminal UI on top.

pub mod bestiary;
pub mod census;
pub mod checkpoint;
pub mod chronicle;
pub mod classic_lenia;
pub mod cli;
#[cfg(feature = "desktop")]
pub mod desktop;
pub mod detail;
pub mod diagnose;
pub mod genome;
pub mod gpu;
pub mod headless;
pub mod naturalist;
pub mod survey;
pub mod tidal;
pub mod ui;
pub mod world;

pub use world::World;
