# Changelog

All notable changes to Primordia are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/).

## [0.4.0] | Apotheosis

- Darkfield native desktop observatory and Lumen Veil optics, alongside the terminal and headless modes.
- Glass Archive exact seeded CPU checkpoints and Specimen Atlas observation exports.
- Tidal Lens conservative transport experiment, with a matched diffusion control and Manyfold surveys.
- Pulse Weave CPU scratch reuse and Marrowlight opt-in direct GPU simulation and presentation.
- Starlung adaptive native pacing, bounded telemetry and quiet/balanced/rapid modes.
- Signed kernels retain inhibitory weights during mutation and breeding.

See the [Apotheosis release notes](docs/releases/v0.4.0.md).

## [0.3.0] - 2026-12-10

### Fixed
- **GPU mode was slower than CPU and became unstable.** The shader ran a
  different equation, every tick did a full upload plus a blocking full
  readback, and rule changes created a new GPU device each time. See
  [docs/GPU.md](docs/GPU.md).

### Added
- `GpuSim`: one persistent device; cached pipeline, buffers and bind groups;
  resident ping-pong state; up to 64 ticks per submission with one readback;
  16x16 shared-memory tiled shader matching the CPU math (including the
  64-bit noise hash); error, out-of-memory and device-loss capture with CPU
  fallback; VRAM budget (`PRIMORDIA_GPU_MEM_MB`).
- GPU detail mode (`G`): 2x/3x finer simulation grid with resampled kernels,
  auto quality scaling and watchdog-safe step-down.
- Automatic return to CPU when the GPU measures slower than the CPU.
- `--gpu-diagnose`, headless `--gpu` and `--detail K`.
- GPU/CPU parity tests, run in CI on Mesa lavapipe.
- Release binaries are built with `--features gpu`.

## [0.2.0]

<!-- TODO(root): bump `version` in Cargo.toml to 0.2.0 and set the release
date. Add entries for the UI keys (v/space/./+/-/mouse paint/t/?/p/P/T),
cosmos physics laws, multiverse evolution and Flow Lenia once merged. -->

### Added
- **Library crate and headless mode.** All simulation logic now lives in
  `primordia` (lib). `primordia --headless --seed N --ticks N --size WxH
  --every N [--json]` runs without a terminal and prints deterministic
  reports, which suits sweeps, CI and scripting. There are also `--help` and
  `--version`.
- **Classic Lenia reference** (`classic_lenia`): exponential, polynomial and
  step shells; multi-peak β kernels; an RLE decoder; and Chan's canonical
  *Orbium unicaudatus*, verified as a stable glider.
- **Organism census** (`census`): Otsu thresholding, torus-aware union-find
  labelling, circular-mean centroids, inertia-tensor shape descriptors,
  frame-to-frame tracking with birth, death, fission and fusion events, and
  Shannon diversity.
- **Bestiary active-channel tags**: monochrome, few-channel, multi-channel
  and polychromatic, plus dominated and balanced. Rarity and promotion now
  use active channels.
- **Configurable save root** (`load_or_new_in`) for every persistent store.
- **Test suite**: about 60 unit tests plus `cli`, `headless`, `persistence`,
  `census` and `perf` integration tests.
- **CI and release workflows**:
  - fmt, clippy `-D warnings` and tests on Linux, macOS and Windows;
  - a `--features gpu` check;
  - a release-mode throughput guard (at least 60 ticks/s at 132×72);
  - tagged release binaries.
- **Documentation**: a new README, [docs/MATH.md](docs/MATH.md) and
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Changed
- **The world now runs about 19× faster.** `World::step` uses a padded,
  channel-planar, row-parallel SAXPY convolution, taking 132×72×13 from
  roughly 8.5 to roughly 165 ticks/s in release. The original gather
  implementation is kept as a test oracle.
- **Usable debug builds.** The dev and test profiles now build with
  `opt-level = 1`, so debug builds simulate at usable speed.
- **Crash-safe persistence.** Saves are written atomically (temporary file,
  fsync, rename). Corrupt JSON is quarantined as `*.corrupt-<unix>` instead of
  aborting.
- **Vault and bestiary pruning** now deletes evicted snapshot files and
  rejects candidates no better than the current worst entry.
- **`stamp_orbium_like`** now stamps the canonical O2u pattern.

### Fixed
- Breeding no longer clamps hybrids to 3–6 channels. It now uses the world's
  channel, rule and radius bounds.
- `Chronicle::suggest_bias` clamps its targets to valid ranges.
- `normalize_taps` falls back to uniform weights instead of producing an
  all-zero kernel.
- `mutate_rules` no longer panics on a snapshot with zero channels.
- Fixed an integer overflow in species naming.
- Genome and bestiary ids are sanitized before being used as file names.

### Known issues
- An empty field regrows spontaneously, from the noise term plus
  negative-weight rules, so the extinction-recovery path rarely triggers.
- Mutation and breeding renormalize kernel taps as non-negative, which
  discards the inhibitory taps of signed world kernels.
- The census is not yet surfaced in the TUI or the headless reports.

## [0.1.0]

- First Primordia release: a fork of Bert Wang-Chak Chan's
  [Lenia](https://github.com/Chakazul/Lenia), reimagined as a Rust terminal
  sim with 13 channels, procedurally sculpted kernel archetypes, a
  chronicle-biased universe generator, a genome vault (mutation and
  breeding) and a bestiary.

[0.2.0]: https://github.com/ShamelesAbyss/Primordia/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ShamelesAbyss/Primordia/releases/tag/v0.1.0
