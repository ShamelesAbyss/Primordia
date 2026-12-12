<div align="center">

<img src="assets/brand/primordia-hero.svg" alt="PRIMORDIA — Infinite artificial life. A new universe emerges every launch." width="100%"/>

# Primordia

**An artificial-life observatory for your desktop and terminal.**

[![Release](https://img.shields.io/github/v/release/ShamelesAbyss/Primordia?style=flat-square&color=c77dff&label=release)](https://github.com/ShamelesAbyss/Primordia/releases/latest)
[![CI](https://github.com/ShamelesAbyss/Primordia/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ShamelesAbyss/Primordia/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-native-63d8ff?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![License](https://img.shields.io/badge/license-MIT-9bf870?style=flat-square)](LICENSE.md)
[![WGPU](https://img.shields.io/badge/WGPU-optional-c77dff?style=flat-square)](docs/GPU.md)
[![Interface](https://img.shields.io/badge/interface-desktop%20%2B%20terminal-ffcc66?style=flat-square)](#the-observatory)

[Explore](#the-observatory) · [Run](#get-primordia) · [Controls](#controls) · [GPU](#gpu-compute) · [Research](#headless-laboratory) · [Architecture](#under-the-membrane) · [Docs](#documentation)

</div>

**Life without sprites. Evolution without a script. A universe without a predefined outcome.**

Primordia is a native Rust reinterpretation of [Lenia](https://github.com/Chakazul/Lenia): thirteen interacting continuous fields, procedurally sculpted kernels and a toroidal habitat where mathematical structures can emerge, move, fragment and disappear. Observe a new universe, intervene in its field, preserve its genome, and let earlier discoveries influence future runs.

The native Rust desktop window needs no browser engine or Python runtime. The CPU terminal and headless paths do not require a GPU. The complexity belongs to the universe inside the observatory.

*The banner is original conceptual artwork, not a captured simulation frame.*

<p align="center"><img src="assets/brand/primordia-divider.svg" alt="" width="100%"/></p>

## Get Primordia

| Distribution | Availability |
|---|---|
| Windows x86_64 | [Release ZIP](https://github.com/ShamelesAbyss/Primordia/releases/latest) |
| Linux x86_64 | [Release archive](https://github.com/ShamelesAbyss/Primordia/releases/latest) |
| macOS Intel / Apple Silicon | [Release archives](https://github.com/ShamelesAbyss/Primordia/releases/latest) |
| Android / Termux | CPU source-build target; no packaged APK or Android CI validation claimed |

Release assets include SHA-256 checksums. The standard source build needs a [Rust toolchain](https://rustup.rs/).

```sh
git clone https://github.com/ShamelesAbyss/Primordia
cd Primordia
cargo run --release
```

Revisit the initial conditions of a seeded universe:

```sh
cargo run --release -- --seed 0xC0FFEE
```

Interactive runs can also be influenced by the saved Chronicle, terminal dimensions and your interventions. For controlled comparisons, use headless mode with a fixed seed, size and tick count.

<details>
<summary>Android / Termux source-build instructions</summary>

```sh
pkg update
pkg install rust git
git clone https://github.com/ShamelesAbyss/Primordia
cd Primordia
cargo run --release
```

Use the default CPU build. These are source-build instructions, not a claim of verified compatibility on every Android device. A truecolor terminal and a landscape or expanded viewport are helpful; the renderer adapts to the available terminal area.

</details>

<p align="center"><img src="assets/brand/primordia-divider.svg" alt="" width="100%"/></p>

## The observatory

| View | What it reveals |
|---|---|
| Glyph | Traditional terminal-cell rendering |
| Hi-res | Unicode half-blocks for finer spatial detail |
| Braille | Subcell geometry and delicate field structures |
| Heat | Density and activity expressed as color |

The interface includes seed-derived palettes, motion trails, relief and bloom lighting, a deep-sea backdrop, truecolor/256-color output, live telemetry and a mouse-controlled brush. Use `v` to change views and `P` to change palettes. Press `p` to export an ANSI snapshot and a PPM field image.

### Darkfield native observatory

In the development build, Darkfield opens a Rust/WGPU window onto the CPU
field. Pause and step the simulation, zoom and pan, select an individual
cell, and switch between optical shading and the exact simulated cell grid.

```sh
cargo run --release --locked --features desktop -- --desktop --seed 7
```

See [Darkfield controls and native verification](docs/research/DARKFIELD.md)
and [Glass Archive](docs/research/GLASS-ARCHIVE.md) for resuming a world.
The [Specimen Atlas](docs/research/SPECIMEN-ATLAS.md) tracks sampled candidates in the window and can export their measured shapes.
The existing terminal and headless modes remain available. Press **O** for [Lumen Veil](docs/research/LUMEN-VEIL.md) phase-contrast optics, or **L** for the underlying cells.

Add `--resident` to try [Marrowlight](docs/research/MARROWLIGHT.md): the
native window draws directly from the GPU-simulated field, with no
per-frame field upload or readback. This preview is for fresh Lenia worlds;
use the default CPU mode for Atlas or checkpoints.

[Starlung](docs/research/STARLUNG.md) lets the window and simulation run at
separate rates. Pick `--pace quiet`, `balanced` or `rapid`; the adaptive
scheduler never changes the field equations or raw grid size.

### Explore, intervene, remember

| System | Function |
|---|---|
| **Genesis** | A seed generates an interacting continuous field and its kernel rules. |
| **Evolution** | Save, mutate and crossbreed world genomes; retain parentage and generation. |
| **Chronicle** | Remember noteworthy runs and bias future universe generation. |
| **Bestiary** | Promote notable runs into named, ranked discovery records. |
| **Census** | Segment toroidal fields, track organism candidates and measure morphology, motion and diversity. |
| **Naturalist** | Classify observed specimens by fingerprints and build a persistent taxonomy with portraits and Markdown export. |

The optional headless `--census` report follows sampled candidate structures
without changing the field. The full Naturalist catalogue remains a library
workflow. These are computational classifications, not evidence of
biological life.

[Tidal Lens](docs/research/TIDAL-LENS.md) is a separate experimental
mass-transport model with a matched diffusion control. It is not an
implementation of Flow-Lenia and does not replace Primordia’s default laws.
[Manyfold](docs/research/MANYFOLD.md) runs matched controls across multiple
independent seeds with an explicit CPU and memory budget.

### Controls

| Key | Action |
|---|---|
| `q` / `Esc` | Save and quit |
| `s` / `r` | Save genome and chronicle / rebirth a universe |
| `l` / `L` | Load a random / best saved genome |
| `m` / `n` | Mutate current / best genome |
| `b` / `B` | Breed best two / random two genomes |
| `Space` / `.` | Pause or resume / single step while paused |
| `+` / `-` | Adjust speed (0.25× to 8×) |
| `v` / `P` | Cycle render mode / palette |
| `T` / `x` / `D` | Motion trails / relief and bloom / deep-sea backdrop |
| `C` / `t` | Truecolor or 256-color / telemetry |
| `p` | Export ANSI and PPM snapshot |
| `g` / `G` | Toggle CPU/GPU / cycle GPU detail |
| Left / right drag | Paint / erase life |
| Mouse wheel / `[` `]` | Brush size |
| `1`–`9`, `0` / `c` | Select / cycle brush channel |
| `?` / `h` | Help |

<p align="center"><img src="assets/brand/primordia-divider.svg" alt="" width="100%"/></p>

## GPU compute

**v0.3.0** replaces the earlier experimental GPU path with a persistent WGPU device, resident ping-pong state, cached pipelines and batched simulation ticks. The implementation includes resource limits, error handling and CPU fallback. Release builds include GPU support; source builds opt in.

```sh
cargo run --release --features gpu
```

Press lowercase `g` to toggle GPU execution. Uppercase `G` cycles automatic or 1×/2×/3× detail. At 1× the GPU can fall back to CPU if slower; pressing `g` again can force it. Detail mode refines the simulation grid rather than pretending more terminal characters alone make the physics more detailed. Higher detail has a substantial computational cost.

Before extended GPU runs, diagnose your device:

```sh
cargo run --release --features gpu -- --gpu-diagnose
```

The diagnostic reports the adapter, CPU/GPU numerical comparison and measured throughput. GPU parity tests are run in CI on Mesa lavapipe, not a guarantee of stability or speed on every physical GPU. If your system becomes unstable, use the default CPU build and report the diagnostic output.

See [GPU design, detail scaling and environment options](docs/GPU.md).

## Performance

<img src="assets/brand/primordia-performance.svg" alt="Historical CPU throughput: 8.5 versus 165 ticks per second, approximately 19.4 times faster, on the documented 132 by 72 by 13 workload." width="100%"/>

These are the historical figures recorded in the [changelog](CHANGELOG.md): a 132×72×13 world went from about 8.5 to 165 ticks/s after replacing per-cell gather convolution with padded, channel-planar row sweeps. Hardware, seed, rules and kernel radius affect throughput. The interactive target is approximately 30 ticks/s at normal speed; headless mode runs without that display pacing.

```sh
cargo test --release --test perf -- --ignored --nocapture
```

<p align="center"><img src="assets/brand/primordia-divider.svg" alt="" width="100%"/></p>

## Headless laboratory

Run controlled experiments without a terminal UI. Compare identical initial conditions, generate machine-readable reports or benchmark simulation throughput without rendering. The default headless path does not write to the interactive save archive.

```sh
cargo run --release -- --headless --seed 42 --ticks 100 --json
cargo run --release -- --headless --seed 42 --size 200x120 --ticks 1000 --every 100 --json
```

Compare the CPU and GPU on the same workload:

```sh
cargo run --release -- --headless --seed 42 --size 132x72 --ticks 600 --json
cargo run --release --features gpu -- --headless --gpu --seed 42 --size 132x72 --ticks 600 --json
```

Reports contain seed, tick, dimensions, channel/rule counts, kernel radius, mass, channel masses, visible cells, motion, entropy, fitness score and throughput. CPU seed-based runs are tested for deterministic behavior; floating-point GPU results are checked within tolerance, not promised bitwise identical.

Run `cargo run --release -- --help` for the complete command-line reference.

<p align="center"><img src="assets/brand/primordia-divider.svg" alt="" width="100%"/></p>

## Under the membrane

Primordia's main engine operates on 13 channels with 4–24 base interaction rules plus one self-rule per channel. Kernels are procedurally shaped from Orbium, Manta, Medusa, Reef, Spiral and Predator archetypes. The growth function combines convolution-driven updates with diffusion, crowding pressure and deterministic noise.

```text
                     PRIMORDIA
                         |
                 Seed / genome vault
                         |
                13-channel world field
                    /           \
             CPU / Rayon       GPU / WGPU
                    \           /
                     Simulation
                 /       |       \
          Terminal    Headless    Analysis library
          renderer     reports    Census / Naturalist
                 \
               Chronicle / Bestiary
```

| Module | Responsibility |
|---|---|
| [world](src/world.rs) | Seeded universes, kernels, field evolution, telemetry |
| [classic_lenia](src/classic_lenia.rs) | Single-channel reference and canonical Orbium |
| [gpu](src/gpu.rs) / [detail](src/detail.rs) | WGPU compute and fine-grid refinement |
| [ui](src/ui) | Render modes, palettes, brushes, export, help |
| [genome](src/genome.rs) / [chronicle](src/chronicle.rs) / [bestiary](src/bestiary.rs) | Evolutionary archives |
| [census](src/census.rs) / [naturalist](src/naturalist) | Morphometry, tracking and taxonomy libraries |
| [cli](src/cli.rs) / [headless](src/headless.rs) / [diagnose](src/diagnose.rs) | Entry points for experiments and diagnostics |

### Evolutionary memory

Interactive persistence is stored under `saves/` in the working directory. The Chronicle retains recent and best runs, the genome vault retains up to 512 ranked genomes, and the Bestiary retains up to 256 discovery entries. Writes use atomic replacement and corrupt indices are quarantined. Back up this directory before deleting or moving it.

Known mathematical limitations: vacuum can regrow under the current update rules, making extinction recovery uncommon; mutation/breeding can discard inhibitory kernel taps. See [the mathematics](docs/MATH.md) and [changelog](CHANGELOG.md) for details.

## Validation

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --release
cargo test --features gpu
```

The repository includes deterministic CPU tests, reference Lenia checks, genome and persistence tests, census tests, GPU parity tests and a release throughput guard. CI covers Linux, macOS and Windows. Tests and workflow status are linked above; this documentation refresh does not claim a new hardware benchmark or release.

## Documentation

| Reference | Contents |
|---|---|
| [Mathematical foundations](docs/MATH.md) | Field equations, classical Lenia, census metrics and limitations |
| [Architecture](docs/ARCHITECTURE.md) | Module boundaries, persistence and data flow |
| [GPU engineering](docs/GPU.md) | Resident state, parity, detail mode and diagnostics |
| [Operation Apotheosis](docs/research/APOTHEOSIS.md) | Baseline samples, lineage audit and experiment notes |
| [Tidal Lens](docs/research/TIDAL-LENS.md) | Conservative transport and matched controls |
| [Changelog](CHANGELOG.md) | Version history and known issues |
| [Visual identity](docs/BRAND.md) | Logo, colors, art direction and asset usage |

<p align="center"><img src="assets/brand/primordia-divider.svg" alt="" width="100%"/></p>

## Lineage & attribution

> **Primordia began as a fork of [Lenia](https://github.com/Chakazul/Lenia) by
> Bert Wang-Chak Chan.**

Lenia showed that a continuous generalization of Conway's Game of Life
(smooth kernels, smooth growth, continuous time and states) supports a
zoology of self-organizing, self-propelling "lifeforms". Primordia is a
from-scratch Rust reinterpretation of those ideas for the terminal, with
13-channel procedural physics and an evolutionary memory layered on top. The
classic-Lenia module, the kernel shells, the growth function and the embedded
*Orbium unicaudatus* pattern come directly from Chan's work. The original
Python/JavaScript/Matlab implementations remain in the upstream repository.

If Primordia is useful in your work, please cite the original research:

- Bert Wang-Chak Chan. **Lenia: Biology of Artificial Life.** *Complex
  Systems* 28(3):251–286, 2019.
  [doi:10.25088/ComplexSystems.28.3.251](https://doi.org/10.25088/ComplexSystems.28.3.251) ·
  [arXiv:1812.05433](https://arxiv.org/abs/1812.05433)
- Bert Wang-Chak Chan. **Lenia and Expanded Universe.** *Proceedings of the
  2020 Conference on Artificial Life (ALIFE 2020)*, MIT Press, 2020.
  [doi:10.1162/isal_a_00297](https://doi.org/10.1162/isal_a_00297) ·
  [arXiv:2005.03742](https://arxiv.org/abs/2005.03742)
- Erwan Plantec, Gautier Hamon, Mayalen Etcheverry, Pierre-Yves Oudeyer,
  Clément Moulin-Frier, Bert Wang-Chak Chan. **Flow-Lenia: Towards
  open-ended evolution in cellular automata through mass conservation and
  parameter localization.** *ALIFE 2023*.
  [arXiv:2212.07906](https://arxiv.org/abs/2212.07906)

Related reading: the [Lenia portal](https://chakazul.github.io/lenia.html),
and Stephan Rafler's *SmoothLife* (2011), which Lenia builds on.

## License

[MIT](LICENSE.md). Bert Chan's original copyright and license notice are retained unchanged.

<p align="center"><img src="assets/brand/primordia-divider.svg" alt="" width="100%"/></p>

### In Loving Memory of Ashlan Haley Rapponotti

*June 21, 2003 – November 13, 2026*

For the beautiful woman who listened to my passions, believed in me, and made my world a happier place simply by being part of it.

Every creation, every discovery, and every milestone reached carries a piece of my heart dedicated to you.

**Forever loved. Forever missed. Forever remembered.** 💜

<div align="center">

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/primordia-logo-light.svg"/>
  <img src="assets/brand/primordia-logo-dark.svg" alt="Primordia — The mathematics of life" width="360"/>
</picture>

*Every universe is an experiment. Every discovery is a beginning.*

</div>
