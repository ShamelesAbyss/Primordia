# Tidal Lens

Can a local transport preference retain spatial structure without adding
matter from outside the system? Tidal Lens is a bounded, single-channel,
CPU reference experiment. The matched control keeps the same initial mass,
periodic boundary and diffusion, but disables directed transport.

```sh
cargo run --release --locked -- --headless --tidal --seed 7 --size 96x64 --ticks 1500 --every 250 --json
cargo run --release --locked -- --headless --tidal-control --seed 7 --size 96x64 --ticks 1500 --every 250 --json
cargo run --release --locked --features desktop -- --desktop --tidal --seed 7 --size 96x64
```

This is a different model, not a drop-in simulation backend or an
implementation of [Flow-Lenia](https://arxiv.org/abs/2212.07906). Flow-Lenia
is the inspiration for the conservation question. This reference does not
implement its continuous reintegration, localized inheritance or multichannel
experiments, and does not claim open-ended evolution.

## Update law

Let `A[i]` be nonnegative mass at cell `i` on a torus, without a
per-site clipping ceiling. Let `R[i]` give equal weight to two means:
the eight two-cell cardinal and one-cell diagonal neighbors, and the
four one-cell cardinal neighbors. The bounded
potential is:

```text
P[i] = exp(-0.5 * ((R[i] - 0.17) / 0.083)^2) - 0.84 * A[i] / (A[i] + 0.32)
W[i,j] = 0.045 + 2.8 * max(P[j] - P[i], 0)
F[i,j] = A[i] * 0.32 * W[i,j] / max(1, sum_j W[i,j])
A'[i] = A[i] + sum_j (F[j,i] - F[i,j])
```

The last three lines use the four cardinal neighbors. In the control,
`P[i] = 0`. Every emitted flux is subtracted from its source and appears
at its destination. Their sum cancels over a periodic grid in exact
arithmetic. No injection, damping loss or post-update clipping is hidden
under the transport step. The outflow cap leaves at least 68% of a cell's
old mass at its source before receipts, which gives a nonnegativity
argument in exact arithmetic. Numerical residual is explicitly reported.

Each face is accumulated as incoming minus outgoing. An initial
scatter implementation let a floating-point ordering disturbance in an
otherwise uniform field grow. Paired accumulation makes every face
difference exactly zero in a uniform field, including at periodic seams.
Tests also translate the initial field across seams and compare resulting
fields bit-for-bit. That rules out one numerical artifact, not every
possible lattice effect.

A second artifact was visible in the unmodified native viewport: a ring of
only even-offset samples can couple one checkerboard parity to itself.
Equal mixing with the odd-offset shell cancels that alternating mode
in the neighborhood mean. A perturbation test now checks that an exact
checkerboard density decays on an even torus. This does not rule out other
grid artifacts. The [original screen capture](tidal-lens-lattice-artifact.png)
(seed 7, tick 109) and [early matched runs](tidal-lens-even-ring-control.jsonl)
are kept as measurements of the earlier, biased model, not as evidence of
cellular membranes.

## Instrument limits

- Headless JSON records mass residual, min/max density, variance, coverage at
  the stated threshold, and gross mass transferred in the most recent
  tick. Gross transfer can occur in a uniform control even when net change
  is zero. Coverage is not an organism count.
- Headless work is limited to 50,000 ticks and 200 million cell-updates. A
  field is limited to 147,456 reported cells. Scratch buffers are bounded
  and reused; the solver is a CPU reference, not a speed claim.
- Darkfield uses the same solver with a new display mapping. Click a cell
  to see **raw mass density**. Texture brightness follows a fixed
  saturating exposure curve; smooth lighting and interpolation do not
  certify a structure or add mass.
- This experimental mode does not share legacy GPU kernels, Census
  classification or checkpoints. The built-in control is deliberate;
  do not label its dispersion as death or the Tidal contrast as evolution.

## Next experiments

A conservative field can preserve contrast without preserving an individual.
Track candidate patches across translations and small perturbations, then
compare their lifetimes to the diffusion control before naming a structure.
Test many seeds and finite-size effects before tuning visually; retain
uninteresting results as controls.

## A measured control experiment

Release-mode CPU execution at 96×64, 1,500 steps, same initial conditions
for each pair. Density variance distinguishes spatial contrast; it does
not measure persistence of individual organisms.

| Seed | Initial mass | Tidal variance | Diffusion variance | Tidal / control coverage |
|---|---:|---:|---:|---:|
| `1` | 30.114289584 | 9.901526e-04 | 4.134013e-05 | 156 / 11 |
| `7` | 21.095683383 | 6.861588e-04 | 3.189183e-05 | 107 / 0 |
| `0xC0FFEE` | 33.757427524 | 1.123472e-03 | 6.192921e-05 | 179 / 78 |

Coverage counts sites at or above 0.035 mass units. The largest absolute
observed mass residual was `7.10542736e-15` over all 36 sampled reports.
Each matched Tidal run retained higher variance at the final observation.
This is evidence for spatial contrast under this small control comparison,
not for inheritance, fission, adaptation or permanent pattern stability.
Raw records: [36 JSON observations](tidal-lens-matched.jsonl).

## Native capture

![Native Darkfield viewing Tidal Lens seed 7 at tick 113](tidal-lens-native.png)

The window above was captured on Linux/X11 through software Vulkan after
mixing both lattice parities. The mass readout was 21.09568. The visible
interior does not demonstrate a membrane: the solver still has cardinal
flux and the viewport applies gradient shading. This is an actual
1040×680 window capture, not an estimate of hardware performance.
PNG SHA-256: `7a4c362158ce705e7d71665bacf50f6f68aec6ad7cec0ce59347f15e14837315`.
