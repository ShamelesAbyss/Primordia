# Primordia architecture

Primordia is one Cargo package that produces two things:

- a **library** (`src/lib.rs`), which holds all simulation, analysis and
  persistence logic;
- a thin **binary** (`src/main.rs`), which adds terminal interaction and the
  command-line entry point, including the optional native window.

Everything that matters for reproducibility lives in the library, so the
integration tests and the headless mode exercise the same code that the TUI
runs.

## Module map

| module | role | key types / functions |
|---|---|---|
| `world` | Multi-channel Lenia engine: universe generation, kernel sculpting, the update step, liveliness scores, genome import/export. See [MATH.md §1–4](MATH.md). | `World`, `Rule`, `KernelTap`, `KernelArchetype`, `World::from_seed`, `World::step`, `World::genome_snapshot`, `World::from_genome_snapshot` |
| `classic_lenia` | Reference single-channel Lenia (Chan 2019), canonical *Orbium* RLE decoder. Serves as a correctness anchor and test oracle. | `ClassicLenia`, `ClassicKernel`, `orbium_like_kernel`, `decode_lenia_rle` |
| `census` | Turns the continuous field into organisms: Otsu threshold, torus union-find labelling, morphometry, frame-to-frame tracking, lifecycle events, diversity metrics. | `Census`, `CensusConfig`, `CensusFrame`, `Organism`, `CensusEvent`, `segment` |
| `chronicle` | Run history plus the "memory bias" that steers new universes toward historically lively parameters. It also hosts the shared atomic-write helpers. | `Chronicle`, `RunRecord`, `ChronicleBias`, `write_atomic`, `read_json_or_quarantine` |
| `genome` | Genome vault: snapshots of rules (and optionally cells), with mutation, breeding and ranking. | `GenomeVault`, `GenomeSnapshot`, `RuleGenome`, `score_entry` |
| `bestiary` | Catalogue of notable specimens with tags (motile, polychromatic, …), rarity and promotion logic. | `Bestiary`, `BestiaryEntry` |
| `cli` | Dependency-free argument parser. | `parse`, `Command`, `Options` |
| `headless` | Runs a world without a terminal and reports JSON or human-readable stats. | `run`, `report`, `Report` |
| `gpu` | Optional wgpu backend: persistent device, resident ping-pong state, batched, CPU-equivalent compute within floating-point tolerance (see [GPU.md](GPU.md)). Compiled to a stub without `--features gpu`. | `GpuSim`, `ResidentSim`, `probe_gpu` |
| `detail` | GPU detail mode: refine kernels/grid by k, lift CPU edits, box-filter for display. | `DetailField`, `refine_rule` |
| `diagnose` | `--gpu-diagnose`: adapter probe, CPU-vs-GPU parity, throughput. | `run` |

| `desktop` | Native Darkfield window, camera, optical WGPU presentation, cadence and specimen selection. | `run`, `Cadence` |
| `checkpoint` | Versioned CPU-world state, exact RNG replay and no-clobber saves. | `load`, `save_new` |
| `tidal` | Separate conservative finite-volume transport and diffusion control. | `Field`, `Transport` |
| `survey` | Bounded comparative Tidal/diffusion experiments across independent seeds. | `Plan`, `run` |

Dependencies between modules point downward, and there are no cycles:

```
main.rs (TUI) ──► cli, headless, world, chronicle, genome, bestiary, gpu
headless      ──► world
world         ──► chronicle (ChronicleBias, RunRecord), genome (GenomeSnapshot)
genome        ──► chronicle (write_atomic, read_json_or_quarantine), world consts
bestiary      ──► genome, chronicle helpers
census        ──► (none; operates on &[f32] fields)
classic_lenia ──► (none)
```

## Data flow

### One tick

```
              ┌──────────── World ─────────────┐
 seed ──► ChaCha12 ──► rules (from,to,K,μ,σ,h)   │
              │      cells  [W×H×C f32]        │
              │                                │
 step():      │  pad cells (halo = max reach)  │
              │  for each row (rayon):         │
              │    U_k = Σ taps · A_from       │  ← SAXPY sweeps
              │    D_c += h_k·G(U_k)           │
              │    A_c ← clip(A + dt·D + κ∇²A  │
              │              + ηξ − ρA²)       │
              │  update motion/entropy EMAs    │
              │  every 2400 ticks: seed_life() │
              └────────────────────────────────┘
                    │                    │
                    ▼                    ▼
          ratatui render (TUI)    headless::report → JSON
                    │
                    ▼
          census::Census::observe_field  (organisms, events, diversity)
```

Headless Census is opt-in. On the default native CPU path, Specimen Atlas
uses a bounded background sample and does not mutate field state. Both
surfaces report numerical candidates, not biological species.

### Native window (`desktop`)

```
CPU Lenia / Tidal -> encode optical texels -> texture -> WGPU presentation
Resident GPU Lenia -> read-only storage buffer -> optical compute texture -> presentation
```

The resident path uses one shared device/queue, not a CPU-visible texture
for simulation. A full-field read occurs at a reseed or an explicit Rust
snapshot, not ordinary frames. CPU checkpoints are versioned and remain
separate from resident optics. Starlung changes wall-clock cadence, never
scientific time per tick. Lumen Veil affects only presentation.

### Interactive loop (`main.rs`)

1. `cli::parse` selects `Help`, `Version`, `Headless` or `Interactive`.
2. `Chronicle`, `Bestiary` and `GenomeVault` are loaded from `saves/`.
3. `World::from_seed(seed, 132, 72, chronicle.suggest_bias())` creates the
   first universe.
4. Every 33 ms the loop polls keys, steps the world and redraws.
5. Key actions call into the vault: save, reroll, load, mutate, breed.
   Every outcome is recorded in the chronicle and, where it qualifies, in
   the bestiary.
6. Extinction recovery: after 1000 consecutive `is_extinct()` ticks, the loop
   tries, in order, a mutated best genome, a hybrid of the best two, the best
   genome itself, and finally a fresh random universe. In practice this
   rarely fires because vacuum is unstable; see MATH.md.

### Headless (`headless.rs`)

`headless::run(&Options, emit)` builds `World::from_seed` with the requested
size, then steps it `--ticks` times. It calls `emit(&Report)` every
`--every` ticks and once at the end. It never touches `saves/`, so it
is safe in CI and in parallel sweeps.

## Persistence

The default root is `saves/`, relative to the working directory
(`DEFAULT_SAVE_ROOT`). Every store also has a `load_or_new_in(root)`
constructor, which tests use with temporary directories.

```
saves/
├── chronicle.json            # Chronicle: recent runs (≤128), best runs (≤32), counters
├── genomes/
│   ├── index.json            # ranked GenomeIndexEntry list (≤512)
│   └── <genome_id>.json      # GenomeSnapshot: rules, params, lineage, optional cells
└── bestiary/
    ├── index.json            # BestiaryEntry list (≤256) with tags & rarity
    └── <entry_id>.json       # specimen snapshot
```

The stores share these guarantees:

- **Atomic writes.** `write_atomic` writes `path.tmp`, `fsync`s it, then
  `rename`s it over the target. A crash leaves either the old file or the new
  one, never a torn file.
- **Corruption quarantine.** `read_json_or_quarantine` renames unparsable
  files to `*.corrupt-<unix_ts>` and starts fresh, so one bad file never
  bricks the app.
- **Safe IDs.** File names pass through `sanitize_id`, so ids cannot contain
  path separators or `..`.
- **Bounded size.** When the vault or bestiary is full, the lowest-ranked
  entry is evicted and its file deleted. Candidates no better than the
  current worst are rejected.
- **Versioned and forward-tolerant.** Snapshots carry a `version` field, and
  serde defaults let new fields deserialize from old saves.

## Build features

| feature | default | effect |
|---|---|---|
| `cpu` | yes | Rayon-parallel CPU engine (always available). |
| `gpu` | no | Pulls in `wgpu`, `pollster` and `bytemuck` and enables `GpuSim`. Run `--gpu-diagnose` to check a machine. |

## Testing and CI

- **Unit tests** sit next to the code (`#[cfg(test)]` in each module). They
  include a fast-vs-reference `World::step` equivalence test and the
  canonical Orbium glider test.
- **Integration tests** live in `tests/`:
  - `cli.rs`: argument parsing and the binary's exit codes;
  - `headless.rs`: determinism and JSON shape;
  - `persistence.rs`: round-trips, corruption quarantine and pruning;
  - `census.rs`: segmentation and tracking, plus a release-only timing budget;
  - `perf.rs`: an `#[ignore]`d throughput guard of at least 60 ticks/s at
    132×72 in release.
- **CI** (`.github/workflows/ci.yml`) runs fmt, clippy (`-D warnings`) and
  tests on Linux, macOS and Windows, type-checks `--features gpu`, and runs the
  release perf guard on Ubuntu.
- **Release builds** (`.github/workflows/release.yml`) build release binaries
  for tagged versions.
