# Operation Apotheosis

## First Light — make the world observable

Audit anchor: Primordia `556206601cf2b1d916c1074dfd6b0335c4c7c82f`
(package 0.3.0); upstream Lenia `adfc542939266de7f4bb7ebb552e8499701ee107`.
The fork's license is byte-identical to the upstream MIT license. The
README memorial and artwork are unchanged. This is a development branch,
not a release.

### What the instruments measure

| Layer | Current behavior | Consequence |
|---|---|---|
| Classic reference | [Classic Lenia](https://arxiv.org/abs/1812.05433) is a continuous-state update sampled on a grid; the reference engine uses a normalized radial kernel and the upstream Orbium pattern. | Use the glider regression as a reference, not as proof that random Primordia worlds have equivalent dynamics. |
| Expanded worlds | [Expanded Lenia](https://arxiv.org/abs/2005.03742) generalizes dimensions, channels, and kernels. Primordia uses a 2D torus, signed sparse kernels, diffusion, quadratic crowding, seed/tick noise, and periodic reseeding. | Visual resemblance alone does not establish the same mechanism. Negative rule amplitudes and noise can excite empty space; the engine is not mass-conserving. |
| Flow research | [Flow Lenia](https://arxiv.org/abs/2212.07906) replaces net local creation/destruction with spatial redistribution and explores localizing rules. | It is a separate research direction, not a name for Primordia's diffusion term. Start a future conservative mode with closed-domain accounting and a transport reference test before adding complexity. |
| Inheritance | Before this patch, generated kernels had signed taps, but both mutation and recombination stripped inhibition. Offspring now share the generator's L1 normalization. | Past stored snapshots still load without a migration; future descendants can inherit inhibitory structure. This restores a mechanism, not a claim that more complex forms evolved. |
| Observation | Census labels connected components on a torus and follows them heuristically between frames. Naturalist clusters shape/behavior fingerprints; Chronicle records and biases run parameters; Bestiary stores selected snapshots. | Initially separate from the default headless run. `--census` exposes bounded tracking without writing to the simulation or the local save directory. Naturalist classification and archival are not wired into this new channel yet. |
| Compute | Native Rust CPU uses a halo and Rayon row sweeps; optional WGPU uses resident ping-pong buffers, batched kernels, and one readback per batch. Fine detail refines the simulated grid and filters it down to the displayed grid. | A native renderer should distinguish simulation texels, display sampling, and postprocessing. Measure tick time, frame time, and readback/upload separately before optimizing. |
| Persistence | Genome snapshots capture rules and optional body state, but not the live RNG needed across a reseed or all observer state. | Do not claim exact save/resume across reseed boundaries. Add a versioned full checkpoint before promising sustainable replay. |

### Pre-change CPU baseline

Linux x86-64 cloud host, reported AMD EPYC 9V74, Rust 1.97.1, locked release
dependencies, four Rayon threads, no terminal drawing, CPU simulation only.
Each case used 120 ticks, three fresh processes per seed, no periodic report
and no observer. Medians are ticks per second, rounded to one decimal.
This is one cloud-host sample, not an RTX, GUI, or optimization result.

| Grid | Seed 1 | Seed 2 | Seed `0xC0FFEE` |
|---|---:|---:|---:|
| 48×32 | 2233.9 | 2564.8 | 1839.3 |
| 132×72 | 480.1 | 674.0 | 448.2 |
| 264×144 | 168.2 | 205.8 | 123.3 |

[Raw 27 timing samples](first-light-cpu-baseline.csv).

```sh
cargo build --release --locked
RAYON_NUM_THREADS=4 target/release/primordia --headless --json --seed 0xC0FFEE --size 132x72 --ticks 120
```

### Inspect a seeded world

```sh
target/release/primordia --headless --seed 7 --size 48x32 --ticks 120 --every 20 --census --json
```

Each record reports the chosen density threshold, how many candidates and
covered cells it found, dominant-channel counts and diversity, movement and
shape for one track, and event counts since the previous report. The first
report is a baseline, not a burst of births. The tracker can miss short
events between samples, and changing the interval or threshold can change
the classification. A track ID is local to the run. On GPU detail runs, the
observer samples the downsampled field available to headless reporting, not
the fine grid. The observer is limited to 32,768 reported cells while matching
still considers all candidate pairs. Disable it for simulation-only timing.
No existing report changes when the flag is omitted.

The release-mode run above produced 3, 7, 12, 11, 10 and 10 thresholded
candidates at ticks 20 through 120. These counts alone do not establish
organism births, reproduction or adaptation; inspect the tracking records.
[Raw JSON Lines](first-light-seed7-census.jsonl) omit elapsed wall-clock timing.

Local check: `cargo test --locked --all-targets` passed 132 tests on the CPU
build (three existing opt-in tests ignored), formatting and strict Clippy
passed, and the release CLI produced the six reports above. The signed-kernel
regression exercises both mutation and breeding across 64 deterministic
test seeds. A separate headless test compares the entire field and default
report with and without the observer.

### Next experiments

1. **Darkfield:** render numeric fields in a genuine native Rust window. First
   validate a CPU reference upload, camera transforms and color mapping against
   the same seeded field. Then test rendering from a shared WGPU device.
2. **Glass Archive:** make replay state explicit (including reseeds), add
   specimen provenance and expose boundaries between segmentation and confirmed
   measurements.
3. **Tidal Lens:** test a separate conservative transport mode against a CPU
   reference, report mass residual and distinguish that field from the legacy
   engine. Proposed milestones, not shipped or named releases.

## Integration ledger

| Milestone | What can be reproduced |
|---|---|
| First Light | Fixed-seed baseline, signed-kernel preservation, bounded headless Census (above). |
| [Darkfield](DARKFIELD.md) | Native Rust/WGPU window and camera; CPU/Tidal rendering and terminal/headless compatibility. |
| [Glass Archive](GLASS-ARCHIVE.md) | Tested versioned CPU save/reopen, exact RNG restoration and no-clobber writes. |
| [Tidal Lens](TIDAL-LENS.md) | Closed-domain conservative transport compared with diffusion; raw mass accounting and rejected lattice behavior. |
| [Specimen Atlas](SPECIMEN-ATLAS.md) | Interactive candidates and measurements with opt-in, non-destructive export. |
| [Manyfold](MANYFOLD.md) | Reproducible 12-pair survey, exact one/four-worker agreement and bounded parallelism. |
| [Pulse Weave](PULSE-WEAVE.md) | 54 interleaved trials; 7–13% default-grid CPU gain, unchanged seeded outputs. |
| [Marrowlight](MARROWLIGHT.md) | Direct simulation-to-render path; real field transfers counted, CPU comparison fixtures. |
| [Starlung](STARLUNG.md) | Independent adaptive pacing and 36 measured native software-renderer runs. |
| [Lumen Veil](LUMEN-VEIL.md) | Reversible, read-only phase-contrast optics with matched native captures. |

These are successive engineering and research results, not premade
organism behaviors. Hardware-specific acceleration, GPU Atlas/replay and
long-term open-ended evolution remain incomplete. The 0.4.0 candidate is
for review, not a published release. See the [Windows acceptance procedure](APOTHEOSIS-ACCEPTANCE.md).

### Extended qualification (Linux x86-64, software Vulkan)

- CPU Lenia: seed 7, 48×32, 5,100 steps, compared uninterrupted to
  2,350 + 2,750 after saving and reopening. Both final checkpoint files
  were byte-identical: SHA-256
  `1faec478f2cb1a8c515676f798debfa1a68a5ffcbc5c55d0a89beb1e5d48c488`.
- Tidal Lens: seed 7, 48×32, 20,000 steps; final mass residual
  2.13×10⁻¹⁴, minimum density 0.00012775.
- Resident desktop: seed 7, 48×24, Rapid, actual X11 window advanced to
  tick 2,463 before a clean Escape exit. It crossed the tick-2,400
  reseed with exactly two CPU-to-GPU uploads and one readback in total.
  Over 44 seconds of samples the app process RSS ranged from 72,436
  to 72,708 KiB. This short software run is not a memory-leak proof or
  a benchmark for an NVIDIA adapter. A second native test resized the
  paused resident window to 480×300, 1190×830 and 500×850, preserving
  tick and transfer counts while rendering each size.

The source verification gates require a real adapter rather than treating
an unavailable GPU as a passing parity test. The package workflow also
pins the tested Rust toolchain and resolves the exact review commit rather
than packaging GitHub's temporary pull-request merge ref.
