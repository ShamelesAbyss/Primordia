# Starlung | Give the world room to breathe

`primordia --desktop --pace quiet --seed 7`

Starlung schedules simulation ticks and native redraws independently.
The chosen preset sets ceilings, not promised frame rates:

| Preset | Simulation ceiling | Redraw ceiling | Soft UI budget per lane |
|---|---:|---:|---:|
| Quiet | 15 ticks/s | 30 redraws/s | 25% |
| Balanced (default) | 30 ticks/s | 60 redraws/s | 38% |
| Rapid | 60 ticks/s | 120 redraws/s | 45% |

Each lane estimates its own recent UI-thread cost. It backs off quickly
under load, recovers gradually, and never runs a burst to repay missed
ticks. A redraw also depends on dirty state, the compositor and VSync.
A paused clean window has no periodic tick or redraw deadline. Where the
window system reports occlusion or a zero-sized surface, both lanes stop;
the window starts with fresh pacing estimates when it returns.

Nothing modifies the simulated field size, timestep, kernel, or seed.
A lower tick rate means fewer completed ticks per real second; it does not
change what mathematical update a numbered tick performs.

## Measuring

Run a fixed-frame capture with `--desktop --seed 7 --size 132x72 --frames 48`.
The output separates the tick count, the elapsed time from first to last
successful present, and the rolling p50/p95 UI service costs for both lanes
over a bounded window (last 128 observations). UI service costs include
any work the application waited for on the event thread. They are not
GPU timestamps, compositor-latency measurements, or battery readings.
Use identical CPUs, adapter, resolution and frame budget when comparing.

Headless benchmark commands are unchanged. They are preferable for
measuring raw simulation throughput independently of the desktop.

## Cloud software Vulkan measurements

[Raw 36-run timing log](starlung-software-vulkan.txt). Three runs per
engine, grid and preset; fixed seed 7 and 24 presented frames per run.
Xvfb at 1280×900, window 1040×680, Mesa llvmpipe (LLVM 19.1.7), four
pinned cloud CPUs, four Rayon and llvmpipe threads, one immutable executable.
The table reports the median across the three runs; the two p95 columns
are medians of per-run p95 service costs. These short runs are not a
long-duration stability test.

| Grid | Engine | Pace | Actual presents/s | Ticks completed | Tick p95 ms | Draw p95 ms |
|---|---|---|---:|---:|---:|---:|
| 132x72 | cpu | quiet | 21.6 | 16 | 5.5 | 16.3 |
| 132x72 | cpu | balanced | 35.5 | 19 | 3.1 | 13.3 |
| 132x72 | cpu | rapid | 38.5 | 32 | 3.1 | 13.1 |
| 132x72 | resident | quiet | 18.7 | 13 | 38.5 | 17.4 |
| 132x72 | resident | balanced | 25.9 | 13 | 34.1 | 20.9 |
| 132x72 | resident | rapid | 21.6 | 24 | 30.1 | 27.4 |
| 384x216 | cpu | quiet | 15.5 | 20 | 17.2 | 20.5 |
| 384x216 | cpu | balanced | 24.8 | 24 | 14.4 | 20.3 |
| 384x216 | cpu | rapid | 23.8 | 31 | 15.3 | 20.8 |
| 384x216 | resident | quiet | 4.4 | 21 | 177.5 | 152.4 |
| 384x216 | resident | balanced | 4.4 | 21 | 172.1 | 143.5 |
| 384x216 | resident | rapid | 5.3 | 18 | 198.3 | 163.4 |

Balanced increased actual presentation cadence over Quiet on the 132×72
CPU fixture (35.5 vs 21.6 presents/s). Rapid did not reliably produce a
smoother window under load: the 384×216 CPU fixture presented slightly
faster on Balanced, and the same-grid software GPU landed near 4–5
presents/s regardless of preset. CPU simulation is the default and
preferable on this software adapter. This evidence does not establish
performance on the owner's RTX or measure battery savings.
