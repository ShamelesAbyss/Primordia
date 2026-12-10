# GPU backend

Build with `cargo build --release --features gpu` (release binaries ship
with it). Press `g` to switch engines, `G` to cycle GPU detail
(auto / 1x / 2x / 3x). Without a usable adapter everything stays on the CPU.

## Diagnose on your machine

```sh
cargo run --release --features gpu -- --gpu-diagnose
cargo run --release --features gpu -- --gpu-diagnose --size 264x144 --ticks 600 --detail 3
```

It prints the adapter, a CPU-vs-GPU correctness check on an identical seed,
size and rules, CPU and GPU throughput on the same workload, the number of
submissions/readbacks/uploads, and detail-mode throughput. Exit code 0 means
the GPU is usable and matches the CPU. Every number is measured locally.

Headless runs for scripted benchmarks:

```sh
primordia --headless --seed 0xC0FFEE --size 264x144 -t 2000            # CPU
primordia --headless --gpu --seed 0xC0FFEE --size 264x144 -t 2000      # GPU, same work
primordia --headless --gpu --detail 2 --seed 0xC0FFEE --size 132x72 -t 2000
```

## What was wrong (v0.2.0)

* The shader ran a different equation from `World::step` (no diffusion,
  noise or pressure; different time step), so GPU worlds drifted, decayed
  and triggered extinction recovery.
* Each tick uploaded the whole field and all rule/tap tables, submitted one
  dispatch, then blocked on a full synchronous readback.
* Any change in rule or tap count (genome injection, extinction recovery)
  created a brand-new wgpu instance and device. With no error or device-loss
  handling, the result was growing driver pressure and eventual instability.

## Design now

* **One device per session**, created on first `g` and kept across toggles.
  The compute pipeline is cached per kernel halo. Buffers and bind groups are
  reused and only reallocated, with headroom, when the field shape or rule
  tables outgrow them.
* **Resident state**: two ping-pong storage buffers. The CPU copy is uploaded
  only when it differs from the last synced mirror (brush, reseed, genome
  injection, resize). Rule tables are uploaded only when they change.
* **Batched ticks**: up to 64 ticks per submission, each tick with its own
  slot in a dynamic-offset uniform ring (tick number for the noise hash).
  There is one readback per batch. Batches stop on the 2400-tick reseed
  boundary so `seed_life` fires on the same tick with the same RNG draw.
* **Shader**: 16x16 workgroups. Each rule's source channel is staged with its
  halo into workgroup memory, so taps read shared memory with no per-tap
  modulo. Accumulation order matches the CPU, and the 64-bit SplitMix-style
  noise hash is emulated with 32-bit limbs. GPU and CPU agree to about 3e-7
  after 48 ticks (`tests/gpu_parity.rs`).
* **Safety**: uncaptured-error and device-lost callbacks; out-of-memory and
  validation error scopes around allocation and pipeline creation; a VRAM
  budget (`PRIMORDIA_GPU_MEM_MB`, default 1024); storage-binding and
  workgroup-memory limit checks. Any fault returns to the CPU with the last
  good state, and a fresh device is made on the next `g`.
* **Pacing**: the app submits one batch per loop iteration and resizes the
  batch to fit its 22 ms simulation budget, shrinking in proportion to any
  overrun. Rendering reads the CPU copy, so terminal drawing never waits on
  per-tick GPU work.
* **Worth-it check**: at 1x, if the GPU measures slower per tick than this
  machine's CPU (software rasterizer, weak iGPU, power saving), the app goes
  back to the CPU and says so. Pressing `g` again forces the GPU.

## Detail mode

The same universe runs on a grid 2x or 3x finer than the terminal field and
is box-filtered back down for display. Kernels are resampled bilinearly onto
k·r and renormalised, and diffusion is scaled by k². Growth, decay, time step
and noise are unchanged. Organisms keep their character and apparent size
while membranes, filaments and interference fringes resolve much more finely.
Cost grows about k⁴, which is what the GPU is for. Auto mode raises detail
only when measured headroom covers the next level, drops it when the GPU
saturates, and steps down if a single tick exceeds 500 ms (to stay clear of
driver watchdogs). The maximum detail is limited by the device's workgroup
memory (kernel halo must fit the shared tile).

Telemetry note: in batched GPU runs, motion and entropy EMAs are folded once
per batch using the closed form for that many steps. Cell values match the
CPU; these two smoothed indicators can differ slightly from a per-tick run.

## Environment knobs

| variable | effect |
|---|---|
| `WGPU_BACKEND=vulkan\|dx12\|metal\|gl` | force a backend |
| `PRIMORDIA_GPU_MEM_MB` | VRAM budget for simulation buffers |
| `PRIMORDIA_GPU_FALLBACK_ADAPTER=1` | request the software adapter |
