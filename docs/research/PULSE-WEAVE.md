# Pulse Weave: reusable CPU workspaces

The CPU engine rebuilds a periodically padded, channel-planar field each
tick. Pulse Weave keeps the storage for that derived field and the packed
rule table in caller-owned scratch. It remembers row and column wrap
coordinates until dimensions or halo reach change. It still repacks
**all actual values** when a rule is edited. Scratch is not saved alongside
the world and is safe to reuse after a rule edit, resize, or a new world.
The headless stepper, terminal UI and Darkfield each reuse their own
scratch; the public one-tick convenience method still works independently.

## What the measured workloads show

Cloud Linux x86-64, reported AMD EPYC 9V74, Rust 1.97.1 locked release
build, same CPU set (0–3) and four Rayon threads. CPU simulation only;
no Census, no optical presentation. Before and after used the same seed,
geometry and step count and were interleaved in three fresh processes
per variant. The table uses the median engine ticks per second.
The [raw records](pulse-reuse-trials.csv) also include wall time.

| Field | Seed | Before TPS | Reuse TPS | Ratio |
|---|---:|---:|---:|---:|
| 48x32 | `1` | 1946.5 | 2573.4 | 1.322× |
| 48x32 | `2` | 2452.8 | 2966.4 | 1.209× |
| 48x32 | `0xC0FFEE` | 1581.2 | 1573.5 | 0.995× |
| 132x72 | `1` | 503.9 | 538.9 | 1.070× |
| 132x72 | `2` | 681.5 | 772.7 | 1.134× |
| 132x72 | `0xC0FFEE` | 402.7 | 444.8 | 1.105× |
| 264x144 | `1` | 148.9 | 163.8 | 1.100× |
| 264x144 | `2` | 187.1 | 218.9 | 1.170× |
| 264x144 | `0xC0FFEE` | 120.3 | 131.2 | 1.090× |

At the default 132×72 size the three case medians improved by 7–13%.
Eight of nine cases improved; one small-grid case was about 0.5% slower.
Reports matched exactly after removing elapsed-time telemetry. Measurements
do not imply the same percentage on another machine or renderer.

The [earlier map-only trial](pulse-halo-trials.csv) was not integrated:
it rebuilt the maps each tick and had inconsistent results, including
a roughly 10% loss on one large-grid case. It was measured without pinning
to the CPU set and should not be compared numerically to the final trial
as though that were an identical environment. This history is kept to make
the engineering choice auditable.

A regression test also checks reused scratch against the per-cell reference,
including an in-place rule edit and a resize. Computation order inside
each cell and checkpoint state are unchanged.
