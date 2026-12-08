# The mathematics of Primordia

This document describes the equations exactly as they are implemented, with
pointers into the source. Notation:

- $A_c(\mathbf{x}, t) \in [0,1]$ is the density of channel $c \in \{0,\dots,C-1\}$
  at lattice site $\mathbf{x} = (x, y)$ on a $W \times H$ torus. Here $C = 13$.
- $\Delta t$ is the time step.
- $\operatorname{clip}(v) = \min(1, \max(0, v))$.

Contents:

1. [Primordia's multi-channel update](#1-primordias-multi-channel-update) (`src/world.rs`)
2. [Kernel archetypes](#2-kernel-archetypes)
3. [Universe generation and seeding](#3-universe-generation-and-seeding)
4. [Liveliness scores and fitness](#4-liveliness-scores-and-fitness)
5. [Evolution: mutation, breeding, memory bias](#5-evolution-mutation-breeding-memory-bias) (`src/genome.rs`, `src/chronicle.rs`)
6. [Classic Lenia reference](#6-classic-lenia-reference) (`src/classic_lenia.rs`)
7. [Census mathematics](#7-census-mathematics) (`src/census.rs`)
8. [References](#references)

---

## 1. Primordia's multi-channel update

A universe is a list of **rules** $k = 1,\dots,N$. Each rule has:

- a source channel $s_k$ and a target channel $t_k$;
- a sparse, signed kernel $K_k$, given as taps $(\delta x, \delta y, w)$;
- growth parameters $\mu_k, \sigma_k$ and a signed rule weight $h_k$.

For every rule, the **potential** is a toroidal correlation of the source
channel with that rule's kernel:

$$
U_k(\mathbf{x}) = \sum_{(\delta\mathbf{x},\, w) \in K_k} w \; A_{s_k}(\mathbf{x} + \delta\mathbf{x})
$$

Kernel taps are normalized by their **absolute** sum,
$\sum |w| = 1$. Kernels may contain inhibitory (negative) taps, so
$U_k \in [-1, 1]$. Classic Lenia instead has $K \ge 0$, $\sum K = 1$ and
$U \in [0,1]$.

The **growth** of a rule is the Lenia bell mapped to $[-1, 1]$:

$$
G_k(\mathbf{x}) = 2\exp\!\left(-\frac{(U_k(\mathbf{x}) - \mu_k)^2}{2\sigma_k^2}\right) - 1
$$

All rules that target a channel are summed, weighted by $h_k$:

$$
D_c(\mathbf{x}) = \sum_{k \,:\, t_k = c} h_k \, G_k(\mathbf{x})
$$

The **update** for each channel then adds diffusion, a quadratic crowding
pressure and a small deterministic noise:

$$
A_c^{t+1} = \operatorname{clip}\Big(
  A_c + \Delta t\, D_c
  + \kappa\, \nabla^2 A_c
  + \eta\, \xi_c(\mathbf{x}, t)
  - \rho\, A_c^2
\Big)
$$

| symbol | value | source |
|---|---|---|
| $\Delta t$ | `0.048` | `world::DT` |
| $\kappa$ (diffusion) | `0.007` | `World::step` |
| $\rho$ (pressure) | `0.060` | `World::step` |
| $\eta$ (noise amplitude) | `0.0007` | `World::step` |

The 5-point Laplacian is

$$
\nabla^2 A(x,y) = A(x{+}1,y) + A(x{-}1,y) + A(x,y{+}1) + A(x,y{-}1) - 4A(x,y)
$$

with periodic boundaries.

**Noise.** $\xi_c(\mathbf{x}, t) \in [-1, 1]$ is a pure function of
`(seed, tick, x, y, c)`: a SplitMix64-style integer hash (`deterministic_noise`).
It contains no hidden RNG state, so identical seeds give bitwise-identical
universes on every platform and thread count. The rayon partition only
changes *which thread* computes a row, never the order of floating-point
operations within a cell.

**Reseeding.** Every 2400 ticks, if the field is not exactly zero, fresh
matter is sprinkled in (§3).

### Vacuum is not stable

Classic Lenia has $A \equiv 0$ as a fixed point. Primordia does not. At
$A = 0$, every $U_k = 0$ and $G_k = 2e^{-\mu_k^2/2\sigma_k^2} - 1 \approx -1$,
so any rule with $h_k < 0$ contributes $+|h_k|\Delta t$. The noise term is
also positive at about half of all sites. An emptied 48×32 world regrows
nonzero density at roughly half its cell-channels within 50 ticks. A
consequence is that `World::is_extinct()`, which requires an exactly-zero
field, is almost never true.

### Implementation note

`World::step` builds a channel-planar copy of the field, padded periodically
by the largest tap reach $r$. A tap $(\delta x, \delta y)$ then becomes a fixed
flat offset, and $U_k$ for one row becomes $|K_k|$ contiguous SAXPY sweeps of
length $W$ that LLVM auto-vectorizes. A `#[cfg(test)]` reference
implementation (the original per-cell gather) checks that the fast path agrees
to $10^{-5}$.

---

## 2. Kernel archetypes

Each rule's kernel is sculpted procedurally by `Rule::random`, on the disc
$\|\delta\mathbf{x}\| \le R$, excluding the centre. $R \in [4, 8]$ is fixed per
universe. Write $\rho = \|\delta\mathbf{x}\|/R \in (0, 1]$ and
$\theta = \operatorname{atan2}(\delta y, \delta x)$. With $n$ rings,

$$
\tilde K(\rho,\theta) = \sum_{j=0}^{n-1}
  \beta_j \;
  \exp\!\left(-\frac{(\rho - c_j)^2}{2 w_j^2}\right)
  \left[1 + a\cos(L\theta + \varphi + j\,\omega)\right]
  B(\rho, \theta)
  \; (+\ \epsilon)
$$

- **Ring centres** are $c_j = \frac{j + 0.55}{n} + \mathcal{U}(\pm \text{jitter})$.
- **Ring widths** are $w_j = \max(0.012,\ w_0\,\mathcal{U}(0.72, 1.34))$.
  The jitter on $c_j$ and the scale on $w_j$ are re-drawn **for every tap**,
  so shells are slightly rough rather than perfectly smooth.
- **Ring weights** $\beta_j$ come from the archetype (table below). Negative
  values give inhibitory rings.
- **Angular modulation** uses an asymmetry $a$, a lobe count $L$, a phase
  $\varphi \sim \mathcal{U}(0, 2\pi)$ and a swirl
  $\omega \sim \mathcal{U}(-1, 1)$. The swirl twists successive rings.
- **Directional bias** $B$ breaks mirror symmetry for the motile archetypes.
- **Tap noise** $\epsilon \sim \mathcal{U}(-0.2, 0.2)$ is added with the
  archetype's `noise_mix` probability.

Taps with $|\tilde K| \le 10^{-4}$ are dropped. The rest are divided by
$\sum|\tilde K|$.

| archetype | rings $n$ | ring weights $\beta_j$ | lobes $L$ | directional bias $B$ |
|---|---|---|---|---|
| Orbium | 2–4 | $\mathcal{U}(0.18, 1)$ | 1 | none |
| Manta | 3–5 | $\pm$; every 3rd ring ($j \bmod 3 = 1$) negative | 2 | $1 + 0.65a\cos\theta$ |
| Medusa | 2–4 | $\mathcal{U}(0.25, 1.15)/\sqrt{j+1}$ | 1 | none |
| Reef | 3–5 | $+$ even rings, $-0.45\times$ odd rings | 3 | none |
| Spiral | 3–5 | alternating $\pm$ | $\mathcal{U}(3, 6)$ | $1 + 0.45a\sin(\theta + 6\rho)$ |
| Predator | 2–4 | inner ring negative, others positive | $\mathcal{U}(2, 5)$ | $1 + 0.55a\cos 2\theta$ |

Growth parameters start at $\mu \sim \mathcal{U}(0.12, 0.46)$,
$\sigma \sim \mathcal{U}(0.022, 0.095)$ and $h \sim \mathcal{U}(-0.46, 0.60)$.
Each archetype then rescales them; for example, Medusa widens $\sigma$ and
Predator narrows it. Finally they are clamped to
$\mu \in [0.08, 0.55]$, $\sigma \in [0.012, 0.14]$ and $h \in [-0.85, 0.85]$.

---

## 3. Universe generation and seeding

`World::from_seed(seed, …)` seeds a `StdRng` and draws, in order:

- $C$ (fixed at 13);
- the number of cross-channel rules, $N_\text{base} \in [4, 24]$;
- the kernel radius $R \in [4, 8]$;
- $N_\text{base}$ random rules with random $s_k, t_k$;
- one **self-rule** per channel, with $s_k = t_k = c$.

That gives $N = N_\text{base} + 13$ rules in total.

`seed_life` stamps 4 to 9 soft discs, each of radius $r \in [3, 8]$. At
distance $d \le r$ from a disc centre, each channel independently (with
probability 0.72) gains $\mathcal{U}(0.06, 0.85)\,(1 - d/r)$.

---

## 4. Liveliness scores and fitness

After each step, `update_motion_memory` computes two exponentially smoothed
scores in $[0,1]$, using $\alpha = 0.015$, so
$s \leftarrow 0.985\,s + 0.015\,s_\text{raw}$.

**Motion.** Let $\bar{\mathbf{x}}$ be the planar, mass-weighted centre of mass
of the whole field. Then

$$
s_\text{raw}^\text{motion} = \min\!\left(1,\ 20\,\frac{\|\bar{\mathbf{x}}_t - \bar{\mathbf{x}}_{t-1}\|}{\max(W, H)}\right)
$$

This centre of mass is *not* torus-aware. Mass crossing a seam can produce a
one-tick spike, which the smoothing damps.

**Entropy** (really a liveliness heuristic). Over all $WHC$ cell-channel
values, let $a$ be the fraction with $v > 0.03$, $s$ the fraction with
$v > 0.82$ and $d$ the fraction with $v < 0.01$. Then

$$
s_\text{raw}^\text{entropy} = 0.45\min(1, 2.2a) + 0.35\max(0, 1 - 4s) + 0.20\max(0, 1 - 0.85d)
$$

**Fitness score** (`World::chronicle_record`). Let $m$ be the mean density and
$m_c$ the per-channel means. Then

$$
\begin{aligned}
\text{health} &= \operatorname{clip}(1 - 4|m - 0.18|) \\
\text{balance} &= \operatorname{clip}\!\big(1 - 30\operatorname{Var}_c(m_c)\big) \\
\text{activity} &= \min(1, t / 300) \\
\text{score} &= \operatorname{clip}(0.28\,\text{health} + 0.22\,\text{balance} + 0.14\,\text{activity} + 0.20\,s^\text{motion} + 0.16\,s^\text{entropy})
\end{aligned}
$$

The genome vault ranks entries by a related score, `genome::score_entry`:

$$
0.38\,s^\text{motion} + 0.34\,s^\text{entropy} + 0.18\,m
+ 0.003\,\text{generation} + 0.018\,[\text{hybrid}] + 0.006\,[\text{body}]
- 0.004\,\text{times\_loaded} - 0.002\,\text{children}
$$

The last two terms are an over-use penalty. They keep the vault from
collapsing onto a single elite.

---

## 5. Evolution: mutation, breeding, memory bias

**Mutation** with strength $\varepsilon$ (`genome::mutate_rules`). For each
rule:

- $\mu \mathrel{+}= \mathcal{U}(\pm\varepsilon)$;
- $\sigma \mathrel{+}= 0.35\,\mathcal{U}(\pm\varepsilon)$;
- $h \mathrel{+}= 2\,\mathcal{U}(\pm\varepsilon)$, re-clamped to the ranges in §2;
- each tap has an 18% chance of $w \mathrel{+}= 0.15\,\mathcal{U}(\pm\varepsilon)$
  (floored at 0), after which taps are renormalized to $\sum w = 1$.

  <!-- TODO(root): known issue. `normalize_taps` zeroes negative taps, so
  mutation and breeding erase the signed (inhibitory) kernel structure that
  `Rule::random` creates with sum|w| = 1. Loading a genome without mutation
  preserves it. Update this paragraph once genome.rs is fixed. -->
  Because world kernels are signed, this step currently discards their
  inhibitory taps (a known issue).

Then:

- with probability $\operatorname{clip}_{[0.02, 0.18]}(1.6\varepsilon)$, one
  rule is deleted (if more than 2 remain);
- with probability $\operatorname{clip}_{[0.02, 0.22]}(1.9\varepsilon)$, a
  random rule is duplicated, given new $s, t$ and perturbed.

**Breeding** (`genome::breed_snapshots`) works rule by rule, for index $i$:

- with probability 0.45, the parents' rules are *blended*:
  $\mu, \sigma, h$ are interpolated at $\lambda \sim \mathcal{U}(0.35, 0.65)$,
  and kernel taps are taken from one parent or crossed over tap by tap;
- otherwise one parent's rule is copied.

The child is then mutated at $0.75\varepsilon$, with $\varepsilon \sim \mathcal{U}(0.018, 0.095)$. Its generation is
$\max(g_a, g_b) + 1$.

**Memory bias** (`Chronicle::suggest_bias`). Once at least 3 runs exist, the
top 8 runs are averaged, weighted by score (floored at 0.05). This gives
target $C, N_\text{base}, R, \mu, \sigma, h$. The bias strength is
$\operatorname{clip}_{[0.08, 0.38]}(\text{runs}/32)$. New universes adopt each
target with that probability, and new rules blend toward
$(\mu, \sigma, h)$ by that amount.

---

## 6. Classic Lenia reference

`src/classic_lenia.rs` implements single-channel Lenia exactly as in
Chan (2019):

$$
A^{t+\Delta t} = \operatorname{clip}\!\Big(A^t + \Delta t\; G\big(K * A^t\big)\Big),
\qquad G(u) = 2\exp\!\left(-\frac{(u-\mu)^2}{2\sigma^2}\right) - 1
$$

The kernel is radial, $K(\mathbf{x}) \propto \beta_{\lfloor B\rho \rfloor}\, K_C(B\rho \bmod 1)$
for $\rho = \|\mathbf{x}\|/R < 1$, with $B$ peaks $\beta$ and $\sum K = 1$.
The available shells $K_C(r)$ are:

| shell | $K_C(r)$ |
|---|---|
| exponential | $\exp\!\big(\alpha(1 - \tfrac{1}{4r(1-r)})\big)$, $\alpha = 4$ |
| polynomial | $(4r(1-r))^4$ |
| step | $\mathbf{1}[\tfrac14 \le r \le \tfrac34]$ |

`orbium_like_kernel()` returns the parameters of *Orbium unicaudatus*:
$R = 13$, $\mu = 0.15$, $\sigma = 0.015$, $\Delta t = 0.1$ (T = 10),
$\beta = [1]$, exponential shell. `stamp_orbium_like` places Chan's published
20×20 O2u pattern, decoded from `animals.json` RLE. The test
`canonical_orbium_is_a_stable_glider` checks the soliton property on a 48×48
torus: over 60 steps, mass stays within 85–105% of its initial value, it
drifts by less than 3% between ticks 30 and 60, the body stays compact, and
it glides more than 3 cells.

Edge case: with $R = 1$, only the centre has $\rho < 1$, and both smooth shells
vanish at $r = 0$. The kernel is then all zeros.

---

## 7. Census mathematics

`src/census.rs` turns the continuous field into discrete organisms.

### 7.1 Density and threshold

Each site is reduced to a scalar. The default is the strongest channel,
$\phi(\mathbf{x}) = \max_c A_c(\mathbf{x})$. The alternative is the total
$\sum_c A_c$, which in dense worlds tends to form a percolating "sea".

The threshold $\tau$ is chosen by **Otsu's method**. Take the sites with
$\phi > \phi_\text{floor}$ (default 0.05), so the empty background does not
swamp the histogram, and build a 256-bin histogram of them. Otsu picks the
cut that maximizes the between-class variance:

$$
\tau^\star = \arg\max_\tau\ \omega_0(\tau)\,\omega_1(\tau)\,\big(\mu_0(\tau) - \mu_1(\tau)\big)^2
$$

Here $\omega_i$ are the class weights and $\mu_i$ the class means. This is
equivalent to minimizing the within-class variance. Fixed and mean-fraction
thresholds are also available.

### 7.2 Connected components on a torus (union-find)

Every active site $i = yW + x$ starts as its own set. Each active site is
unioned with its active E, SE, S and SW neighbours, with indices taken modulo
$W, H$. Together with the symmetric unions issued by the other sites, this
covers the full 8-neighbourhood, and blobs that straddle the wrap seams are
joined automatically.

`find` uses **path halving** and `union` links **by size**. That gives an
amortized cost of $O(\alpha(N))$ per operation, where $\alpha$ is the inverse
Ackermann function. Components smaller than `min_cells` (default 4) are
discarded.

### 7.3 Torus centroid: circular mean, then minimal-image refinement

The arithmetic mean is wrong on a torus: a blob covering columns
$W{-}2, W{-}1, 0, 1$ would average to $W/2$. Instead, each axis is mapped to
an angle, $\theta_i = 2\pi x_i / W$, and the mass-weighted **circular mean** is
taken:

$$
\bar\theta = \operatorname{atan2}\!\Big(\sum_i m_i \sin\theta_i,\ \sum_i m_i\cos\theta_i\Big),
\qquad a = \frac{W\bar\theta}{2\pi} \bmod W
$$

The circular mean is slightly biased for asymmetric shapes, so it is used
only as an anchor. The centroid is then refined with minimal-image
displacements $\delta(p, q) \in [-W/2, W/2)$:

$$
\bar x = a + \frac{\sum_i m_i\, \delta(a, x_i)}{\sum_i m_i}
$$

For any blob spanning less than half the torus, this equals the planar centre
of mass of the unwrapped blob.

### 7.4 Shape: inertia tensor

Using the same minimal-image deltas $(\delta x_i, \delta y_i)$ from the
centroid and cell masses $m_i = \sum_c A_c$, the inertia tensor is

$$
I = \frac{1}{M}\sum_i m_i
\begin{pmatrix} \delta x_i^2 & \delta x_i \delta y_i \\ \delta x_i\delta y_i & \delta y_i^2 \end{pmatrix},
\qquad
\lambda_{1,2} = \frac{I_{xx} + I_{yy}}{2} \pm \sqrt{\Big(\frac{I_{xx} - I_{yy}}{2}\Big)^2 + I_{xy}^2}
$$

The derived shape measures are:

- **Radius of gyration:** $R_g = \sqrt{\operatorname{tr} I} = \sqrt{\lambda_1 + \lambda_2}$.
- **Eccentricity:** $e = \sqrt{1 - \lambda_2/\lambda_1}$. This is 0 for
  isotropic blobs and tends to 1 for filaments.
- **Orientation:** $\vartheta = \tfrac12\operatorname{atan2}(2I_{xy},\, I_{xx} - I_{yy})$.
- **Perimeter** $P$: the number of 4-neighbour edges that leave the component.
- **Compactness:** $16A/P^2$, the lattice isoperimetric quotient. It is 1 for
  a square, about $\pi/4$ for a digital disc, and tends to 0 for filaments.
- **Composition:** $p_c = M_c / M$. The dominant channel
  $\arg\max_c p_c$ serves as the organism's "species".

### 7.5 Tracking

For organism $p$ from the previous frame, its predicted centroid is
$\hat{\mathbf{x}}_p = \mathbf{x}_p + \mathbf{v}_p\,\Delta t$. Each pair
(previous $p$, new component $n$) gets a cost:

$$
\text{cost}(p, n) = \frac{d_\text{torus}(\hat{\mathbf{x}}_p, \mathbf{x}_n)}{d_\text{gate}}
+ w_\text{comp}\,\big(1 - S(p, n)\big)
- w_\text{ov}\,\frac{|p \cap n|}{\min(|p|, |n|)}
$$

Here $S = 1 - \tfrac12\sum_c |p_c - q_c|$, one minus the total-variation
distance between the two compositions. A pair is admissible only if it is
within the gate $d_\text{gate}$ (default 8 cells) or the two bodies overlap.

Pairs are matched greedily in order of increasing cost. Unmatched new
components that overlap or sit near a matched parent are recorded as
**fission** offspring; the rest are **births**. Unmatched previous organisms
absorbed by a matched component are **fusion**; the rest are **deaths**.

### 7.6 Diversity

With $n_s$ organisms per species (dominant channel) and $p_s = n_s / \sum n$,
diversity is the Shannon entropy in nats:

$$
H = -\sum_{s:\, n_s > 0} p_s \ln p_s
$$

It ranges from 0 (one species) to $\ln C$ (all species equally common).
*Richness* is the number of species with $n_s > 0$.

---

## References

- B. W.-C. Chan, "Lenia: Biology of Artificial Life," *Complex Systems*
  28(3):251–286, 2019. <https://doi.org/10.25088/ComplexSystems.28.3.251>
- B. W.-C. Chan, "Lenia and Expanded Universe," *ALIFE 2020*, MIT Press.
  <https://doi.org/10.1162/isal_a_00297>, <https://arxiv.org/abs/2005.03742>
- E. Plantec, G. Hamon, M. Etcheverry, P.-Y. Oudeyer, C. Moulin-Frier,
  B. W.-C. Chan, "Flow-Lenia: Towards open-ended evolution in cellular automata
  through mass conservation and parameter localization," *ALIFE 2023*.
  <https://arxiv.org/abs/2212.07906>
- N. Otsu, "A Threshold Selection Method from Gray-Level Histograms,"
  *IEEE Trans. SMC* 9(1):62–66, 1979.
- R. E. Tarjan, "Efficiency of a Good But Not Linear Set Union Algorithm,"
  *J. ACM* 22(2):215–225, 1975.
- C. E. Shannon, "A Mathematical Theory of Communication," *Bell System
  Technical Journal* 27, 1948.
