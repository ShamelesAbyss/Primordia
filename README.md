# Primordia

[![CI](https://github.com/ShamelesAbyss/Primordia/actions/workflows/ci.yml/badge.svg)](https://github.com/ShamelesAbyss/Primordia/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)

**Infinite artificial life in your terminal.**

Every launch is an expedition into an unknown mathematical universe. Primordia
rolls a fresh set of physical laws (a 13-channel continuous cellular automaton
in the [Lenia](https://github.com/Chakazul/Lenia) family) and drops a few
clouds of primordial matter into a toroidal sea. What happens next is up to the
equations: soft-bodied gliders, pulsing reefs, predator rings, blooms that
swallow the world, or nothing at all. When a universe dies, Primordia
remembers what worked, breeds the survivors and tries again.

No GPU, no Python, no assets. One Rust binary, a terminal and a seed.

```
cargo run --release
```

---

## Contents

- [Quick start](#quick-start)
- [Headless mode](#headless-mode)
- [Key bindings](#key-bindings)
- [What's inside](#whats-inside)
- [Saves](#saves)
- [Build features](#build-features)
- [Performance](#performance)
- [Testing](#testing)
- [Documentation](#documentation)
- [Lineage & attribution](#lineage--attribution)
- [License](#license)

## Quick start

You need a stable Rust toolchain ([rustup.rs](https://rustup.rs)). There is
nothing else to set up.

```sh
git clone https://github.com/ShamelesAbyss/Primordia
cd Primordia
cargo run --release
```

A universe is fully determined by its 64-bit seed. To revisit one:

```sh
cargo run --release -- --seed 0xC0FFEE
```

Prebuilt binaries for Linux (x86_64), macOS (Apple Silicon and Intel) and
Windows (x86_64) are attached to each
[GitHub release](https://github.com/ShamelesAbyss/Primordia/releases).

A terminal of at least about 140×85 cells shows the whole 132×72 habitat.
Truecolor terminals look best.

## Headless mode

Primordia can run without a UI. This is useful for scripting, for sweeping
seeds and for CI. The same seed always produces the same universe, bit for bit.

```sh
# One human-readable summary after 600 ticks
primordia --headless --seed 42

# JSON report (one object per line), every 100 ticks, on a custom field
primordia --headless --seed 0x2a --ticks 1000 --size 200x120 --every 100 --json
```

```
USAGE:
    primordia [OPTIONS]

OPTIONS:
    -s, --seed <SEED>      Universe seed (decimal or 0x-prefixed hex). Same seed, same universe.
        --headless         Simulate without the terminal UI and print a report
    -t, --ticks <N>        Ticks to simulate in headless mode [default: 600]
        --size <WxH>       Field size for headless mode [default: 132x72]
        --json             Headless report as JSON
        --every <N>        Headless: print a report every N ticks
    -h, --help             Print this help
    -V, --version          Print version
```

A JSON report has these fields:

| field | meaning |
|---|---|
| `seed`, `tick`, `width`, `height` | which universe, and when |
| `channels`, `rules`, `kernel_radius` | the shape of its physics |
| `mass`, `channel_masses[]` | mean density overall and per channel |
| `visible_cells` | cells where some channel is at least 0.008 |
| `motion`, `entropy` | smoothed liveliness scores in `[0, 1]` |
| `score` | the fitness Primordia uses to decide what to remember |
| `ticks_per_second` | wall-clock throughput (the only non-deterministic field) |

Bad arguments print an error to stderr and exit with status `2`.

## Key bindings

<!--
  TODO(root): finalize this section once the UI branch lands.
  Planned additions from the UI agent: v, space, ., +, -, mouse paint, t, ?, p, P, T.
  Keep the table format; group by "Simulation", "Evolution", "View".
-->

| key | action |
|---|---|
| `q` / `Esc` | quit (autosaves chronicle, bestiary and notable genomes) |
| `s` | save the current genome to the vault |
| `r` | rebirth: record this universe, then roll a new one (memory-biased) |
| `l` / `L` | load a random / the best saved genome |
| `m` | mutate the current universe in place |
| `n` | spawn a mutated child of the best saved genome |
| `b` / `B` | breed the best two / a random pair of saved genomes |
| `g` | toggle CPU / GPU engine (`--features gpu` builds) |
| `G` | GPU detail: auto / 1x / 2x / 3x finer simulation grid |
| *TODO* | `v`, `space`, `.`, `+`/`-`, mouse paint, `t`, `?`, `p`, `P`, `T` |

## What's inside

**Multi-channel Lenia engine.** 13 interacting chemical channels on a torus.
Each universe draws 4 to 24 cross-channel rules plus one self-rule per channel.
Every rule has its own procedurally sculpted kernel (radius 4 to 8, chosen from
six archetypes: *Orbium, Manta, Medusa, Reef, Spiral, Predator*) and a Gaussian
growth curve. Add diffusion, a crowding pressure term and a whisper of
deterministic noise, and the result is a different ecology on every launch.
The engine is row-parallel (rayon) and auto-vectorized. See
[docs/MATH.md](docs/MATH.md).

**Classic Lenia reference.** `primordia::classic_lenia` is a faithful
single-channel Lenia implementation (exponential, polynomial and step shells,
multi-peak kernels). It ships with Bert Chan's canonical *Orbium unicaudatus*
pattern, and a test checks it glides as a stable soliton.

**Census.** `primordia::census` is a microscope that turns the continuous field
into discrete organisms. It does torus-aware connected-component labeling with
an Otsu threshold, then measures each organism: mass, centroid, radius of
gyration, eccentricity, orientation, compactness and channel composition. It
tracks identities across frames, with velocity, age, birth, death, fission and
fusion, and computes population diversity (Shannon entropy over species).
<!-- TODO(root): census is merged as a library module; update once it is surfaced in the UI / headless report. -->

**Memory and evolution.** Primordia learns across runs:
- The **chronicle** keeps rolling statistics of past universes. After a few
  good runs it nudges new universes toward the parameters that thrived.
- The **genome vault** stores full genomes (rules, kernels and optionally the
  body) with lineage (`parent_id`, `co_parent_id`, `generation`, branch
  label). It supports mutation and two-parent breeding.
- The **bestiary** promotes remarkable universes to named species, for example
  *"Abyssal Orbium Prime"*, with morphology, rarity and tags.
- **Extinction recovery** reinjects a mutated or hybrid genome from the vault
  when a universe stays extinct for 1000 ticks.
  <!-- TODO(root): World::is_extinct() requires an exactly-zero field, but the
  noise term and negative-weight rules regrow life from vacuum, so in practice
  this almost never fires. See docs/MATH.md "Vacuum is not stable". -->

**Field guide.** <!-- TODO(root): field guide (in-app species reference) not yet merged; describe here. -->

**Cosmos physics laws.** <!-- TODO(root): cosmos branch not yet merged; describe the per-universe physical laws here. -->

**Multiverse evolution.** <!-- TODO(root): multiverse branch not yet merged; describe parallel-universe evolution here. -->

**Flow Lenia physics.** <!-- TODO(root): Flow Lenia (mass-conservative, Plantec et al. 2022) not yet merged; describe here. -->

## Saves

All persistent state lives in `saves/`, relative to the working directory.
It is created on first save and is git-ignored. Every file is written
atomically (temp file, fsync, rename), so a crash cannot leave a half-written
index.

```
saves/
├── chronicle.json            # run history: recent 128 runs, best 32, rolling averages
├── genomes/
│   ├── index.json            # vault index (≤ 512 genomes, sorted by score)
│   └── genome-<reason>-<n>-<hex>-t<tick>.json   # one full genome (+ optional body)
└── bestiary/
    ├── index.json            # discovered species (≤ 256, sorted by score)
    └── <species-slug>-<n>-<hex>.json            # one species record
```

- When the vault or bestiary is full, the lowest-scoring entries are evicted
  and their files deleted.
- If an index is unreadable (corrupt or from an incompatible version), it is
  renamed to `index.json.corrupt-<unix-time>` rather than overwritten. Your
  history is never silently discarded.
- Older save formats load transparently; fields added later default sensibly.
- To start from scratch, delete `saves/`.

## Build features

| feature | default | what it does |
|---|---|---|
| `cpu` | yes | Rayon multi-threaded CPU engine |
| `gpu` | no (yes in release binaries) | `wgpu` compute backend: resident state, batched ticks, CPU-exact math, detail mode. Toggle with `g`, detail with `G` |

```sh
cargo run --release --features gpu
cargo run --release --features gpu -- --gpu-diagnose   # adapter, CPU==GPU check, benchmarks
```

Without a usable adapter, or if the GPU measures slower than the CPU, the
GPU build stays on the CPU engine. See [docs/GPU.md](docs/GPU.md).

## Performance

`World::step` was rewritten around a channel-planar, periodically padded copy
of the field. Each rule's convolution becomes contiguous, auto-vectorized
row sweeps, with no per-tap modulo and no per-cell allocation.

| build, 132×72×13 | ticks / second |
|---|---|
| before (per-cell gather) | ~8.5 |
| after (padded row-wise SAXPY) | ~165 |

These are approximate. Throughput depends on the universe (rule count and
kernel radius vary per seed) and on core count. The interactive UI is paced at
about 30 ticks/s; headless mode runs flat out. A regression guard asserts a
median of at least 60 ticks/s in release:

```sh
cargo test --release --test perf -- --ignored --nocapture
```

## Testing

```sh
cargo test                      # unit + integration tests
cargo test --release            # same, optimized (includes census timing checks)
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

The suite covers:
- deterministic headless runs (bitwise-identical fields per seed);
- field bounds and finiteness;
- CLI behavior and exit codes;
- save round-trips, backward compatibility, atomic writes and pruning;
- the classic Lenia math, including an Orbium soliton check;
- the optimized engine against the original reference implementation;
- census segmentation and tracking.

CI runs fmt, clippy and tests on Linux, macOS and Windows, plus a `gpu`
feature check and the release perf guard. Tagging `v*` builds and publishes
release archives.

## Documentation

- [docs/MATH.md](docs/MATH.md): the update equations as implemented, classic
  Lenia, and the census mathematics.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): module map, data flow and
  persistence.
- [CHANGELOG.md](CHANGELOG.md)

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

MIT. See [LICENSE.md](LICENSE.md). The license text and Bert Chan's original
copyright notice are retained from the upstream Lenia project, as the MIT
license requires.
