#![allow(dead_code)]

#[derive(Clone, Copy, Debug)]
pub enum ClassicKernelShell {
    Exponential,
    Polynomial,
    Step,
}

#[derive(Clone, Debug)]
pub struct ClassicKernel {
    pub radius: usize,
    pub peaks: Vec<f32>,
    pub shell: ClassicKernelShell,
    pub weights: Vec<f32>,
    pub size: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ClassicGrowth {
    pub mu: f32,
    pub sigma: f32,
    pub weight: f32,
    pub dt: f32,
}

#[derive(Clone, Debug)]
pub struct ClassicLeniaField {
    pub w: usize,
    pub h: usize,
    pub cells: Vec<f32>,
}

impl ClassicLeniaField {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            cells: vec![0.0; w * h],
        }
    }

    pub fn idx(&self, x: usize, y: usize) -> usize {
        y * self.w + x
    }

    pub fn get_wrap(&self, x: i32, y: i32) -> f32 {
        let xx = x.rem_euclid(self.w as i32) as usize;
        let yy = y.rem_euclid(self.h as i32) as usize;
        self.cells[self.idx(xx, yy)]
    }

    pub fn set(&mut self, x: usize, y: usize, v: f32) {
        let idx = self.idx(x, y);
        self.cells[idx] = v.clamp(0.0, 1.0);
    }
}

impl ClassicKernel {
    pub fn new(radius: usize, peaks: Vec<f32>, shell: ClassicKernelShell) -> Self {
        let radius = radius.max(1);
        let size = radius * 2 + 1;
        let mut weights = vec![0.0; size * size];
        let mut sum = 0.0f32;

        let peak_count = peaks.len().max(1);

        for ky in 0..size {
            for kx in 0..size {
                let dx = kx as i32 - radius as i32;
                let dy = ky as i32 - radius as i32;
                let dist = ((dx * dx + dy * dy) as f32).sqrt();
                let r = dist / radius as f32;

                if r >= 1.0 {
                    continue;
                }

                let band_pos = r * peak_count as f32;
                let band = band_pos.floor() as usize;
                let band = band.min(peak_count - 1);
                let local_r = band_pos.fract();

                let peak = peaks.get(band).copied().unwrap_or(1.0);
                let shell_v = kernel_shell(shell, local_r);
                let v = peak * shell_v;

                let idx = ky * size + kx;
                weights[idx] = v;
                sum += v;
            }
        }

        if sum > 0.0 {
            for v in &mut weights {
                *v /= sum;
            }
        }

        Self {
            radius,
            peaks,
            shell,
            weights,
            size,
        }
    }

    pub fn sample(&self, field: &ClassicLeniaField, x: usize, y: usize) -> f32 {
        let r = self.radius as i32;
        let (w, h) = (field.w as i32, field.h as i32);
        let interior_x = x as i32 >= r && (x as i32 + r) < w;
        let mut acc = 0.0f32;

        for ky in 0..self.size {
            let yy = (y as i32 + ky as i32 - r).rem_euclid(h) as usize;
            let row = &field.cells[yy * field.w..(yy + 1) * field.w];
            let weights = &self.weights[ky * self.size..(ky + 1) * self.size];

            if interior_x {
                let start = x - self.radius;
                let cells = &row[start..start + self.size];
                for (weight, cell) in weights.iter().zip(cells) {
                    acc += cell * weight;
                }
            } else {
                for (kx, weight) in weights.iter().enumerate() {
                    if *weight == 0.0 {
                        continue;
                    }
                    let xx = (x as i32 + kx as i32 - r).rem_euclid(w) as usize;
                    acc += row[xx] * weight;
                }
            }
        }

        acc
    }
}

pub fn kernel_shell(shell: ClassicKernelShell, r: f32) -> f32 {
    let r = r.clamp(0.0, 1.0);

    match shell {
        ClassicKernelShell::Exponential => {
            let k = 4.0 * r * (1.0 - r);
            if k <= 0.0 {
                0.0
            } else {
                (4.0 * (1.0 - 1.0 / k)).exp()
            }
        }
        ClassicKernelShell::Polynomial => {
            let k = 4.0 * r * (1.0 - r);
            k.max(0.0).powf(4.0)
        }
        ClassicKernelShell::Step => {
            if (0.25..=0.75).contains(&r) {
                1.0
            } else {
                0.0
            }
        }
    }
}

pub fn growth_gaussian(u: f32, mu: f32, sigma: f32) -> f32 {
    let sigma = sigma.max(0.0001);
    let d = u - mu;
    2.0 * (-(d * d) / (2.0 * sigma * sigma)).exp() - 1.0
}

pub fn step_classic_lenia(
    field: &ClassicLeniaField,
    kernel: &ClassicKernel,
    growth: ClassicGrowth,
) -> ClassicLeniaField {
    let mut next = ClassicLeniaField::new(field.w, field.h);

    for y in 0..field.h {
        for x in 0..field.w {
            let idx = field.idx(x, y);
            let u = kernel.sample(field, x, y);
            let g = growth_gaussian(u, growth.mu, growth.sigma);
            let v = field.cells[idx] + growth.dt * growth.weight * g;
            next.cells[idx] = v.clamp(0.0, 1.0);
        }
    }

    next
}

pub fn orbium_like_kernel() -> (ClassicKernel, ClassicGrowth) {
    (
        ClassicKernel::new(13, vec![1.0], ClassicKernelShell::Exponential),
        ClassicGrowth {
            mu: 0.15,
            sigma: 0.015,
            weight: 1.0,
            dt: 0.1,
        },
    )
}

/// Canonical *Orbium unicaudatus* ("O2u") cell pattern from Bert Chan's Lenia
/// (github.com/Chakazul/Lenia, `Python/animals.json`), in Lenia RLE format.
/// Params: R=13, T=10 (dt=0.1), m=0.15, s=0.015, b=[1], exponential kernel.
pub const ORBIUM_RLE: &str = "7.MD6.qL$6.pKqEqFURpApBRAqQ$5.VqTrSsBrOpXpWpTpWpUpCrQ$4.CQrQsTsWsApITNPpGqGvL$3.IpIpWrOsGsBqXpJ4.LsFrL$A.DpKpSpJpDqOqUqSqE5.ExD$qL.pBpTT2.qCrGrVrWqM5.sTpP$.pGpWpD3.qUsMtItQtJ6.tL$.uFqGH3.pXtOuR2vFsK5.sM$.tUqL4.GuNwAwVxBwNpC4.qXpA$2.uH5.vBxGyEyMyHtW4.qIpL$2.wV5.tIyG3yOxQqW2.FqHpJ$2.tUS4.rM2yOyJyOyHtVpPMpFqNV$2.HsR4.pUxAyOxLxDxEuVrMqBqGqKJ$3.sLpE3.pEuNxHwRwGvUuLsHrCqTpR$3.TrMS2.pFsLvDvPvEuPtNsGrGqIP$4.pRqRpNpFpTrNtGtVtStGsMrNqNpF$5.pMqKqLqRrIsCsLsIrTrFqJpHE$6.RpSqJqPqVqWqRqKpRXE$8.OpBpIpJpFTK!";

/// Decode a 2D Lenia RLE string into rows of cell values in [0, 1].
///
/// Format: `.`/`b` = 0, `o` = 255, `A`..`X` = 1..24, two-letter `pA`..`yO` =
/// 25..255, an optional decimal run length prefixes a token, `$` ends a row
/// and `!` ends the pattern. Values are divided by 255. Rows are right-padded
/// with zeros to a rectangle.
pub fn decode_lenia_rle(rle: &str) -> Vec<Vec<f32>> {
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut row: Vec<f32> = Vec::new();
    let mut count = 0usize;
    let mut prefix: Option<char> = None;

    for ch in rle.chars() {
        if let Some(digit) = ch.to_digit(10) {
            count = count * 10 + digit as usize;
            continue;
        }
        let run = count.max(1);
        count = 0;

        let value = match (prefix.take(), ch) {
            (None, 'p'..='y') => {
                prefix = Some(ch);
                count = run;
                continue;
            }
            (Some(p), 'A'..='X') => {
                Some((p as u32 - 'p' as u32) * 24 + (ch as u32 - 'A' as u32 + 25))
            }
            (None, '.' | 'b') => Some(0),
            (None, 'o') => Some(255),
            (None, 'A'..='X') => Some(ch as u32 - 'A' as u32 + 1),
            (None, '$') => {
                rows.push(std::mem::take(&mut row));
                for _ in 1..run {
                    rows.push(Vec::new());
                }
                None
            }
            (None, '!') => break,
            _ => None,
        };

        if let Some(v) = value {
            let v = (v.min(255) as f32) / 255.0;
            row.extend(std::iter::repeat_n(v, run));
        }
    }
    if !row.is_empty() {
        rows.push(row);
    }

    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    for r in &mut rows {
        r.resize(width, 0.0);
    }
    rows
}

/// Additively stamp a pattern centred on (`cx`, `cy`) with toroidal wrap.
pub fn stamp_pattern(
    field: &mut ClassicLeniaField,
    pattern: &[Vec<f32>],
    cx: usize,
    cy: usize,
    scale: f32,
) {
    let ph = pattern.len() as i32;
    let pw = pattern.first().map_or(0, Vec::len) as i32;

    for (py, row) in pattern.iter().enumerate() {
        for (px, value) in row.iter().enumerate() {
            let x = (cx as i32 + px as i32 - pw / 2).rem_euclid(field.w as i32) as usize;
            let y = (cy as i32 + py as i32 - ph / 2).rem_euclid(field.h as i32) as usize;
            let idx = field.idx(x, y);
            field.cells[idx] = (field.cells[idx] + value * scale).clamp(0.0, 1.0);
        }
    }
}

/// Stamp the canonical Orbium. Use with [`orbium_like_kernel`]; `scale` = 1.0
/// reproduces the published glider.
///
/// (This previously stamped a hand-drawn 7x7 ring that is not viable under
/// Orbium parameters: it died within 10 steps.)
pub fn stamp_orbium_like(field: &mut ClassicLeniaField, cx: usize, cy: usize, scale: f32) {
    stamp_pattern(field, &decode_lenia_rle(ORBIUM_RLE), cx, cy, scale);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mass(f: &ClassicLeniaField) -> f32 {
        f.cells.iter().sum()
    }

    /// Centre of mass on a torus (circular mean per axis).
    fn torus_com(f: &ClassicLeniaField) -> (f32, f32) {
        let tau = std::f32::consts::TAU;
        let (mut sx, mut cx, mut sy, mut cy) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for y in 0..f.h {
            for x in 0..f.w {
                let v = f.cells[f.idx(x, y)];
                let ax = x as f32 / f.w as f32 * tau;
                let ay = y as f32 / f.h as f32 * tau;
                sx += v * ax.sin();
                cx += v * ax.cos();
                sy += v * ay.sin();
                cy += v * ay.cos();
            }
        }
        let wrap = |a: f32, n: usize| (a.rem_euclid(tau)) / tau * n as f32;
        (wrap(sx.atan2(cx), f.w), wrap(sy.atan2(cy), f.h))
    }

    fn torus_dist(a: (f32, f32), b: (f32, f32), w: usize, h: usize) -> f32 {
        let d = |p: f32, q: f32, n: f32| {
            let d = (p - q).abs() % n;
            d.min(n - d)
        };
        d(a.0, b.0, w as f32).hypot(d(a.1, b.1, h as f32))
    }

    fn run(
        mut f: ClassicLeniaField,
        k: &ClassicKernel,
        g: ClassicGrowth,
        steps: usize,
    ) -> ClassicLeniaField {
        for _ in 0..steps {
            f = step_classic_lenia(&f, k, g);
        }
        f
    }

    #[test]
    fn kernel_weights_sum_to_one_for_every_shell() {
        for shell in [
            ClassicKernelShell::Exponential,
            ClassicKernelShell::Polynomial,
            ClassicKernelShell::Step,
        ] {
            for (radius, peaks) in [
                (2, vec![1.0]),
                (5, vec![1.0, 0.5]),
                (13, vec![1.0]),
                (9, vec![0.5, 1.0, 0.25]),
            ] {
                let k = ClassicKernel::new(radius, peaks.clone(), shell);
                let sum: f32 = k.weights.iter().sum();
                assert!((sum - 1.0).abs() < 1e-4, "{shell:?} r={radius} sum={sum}");
                assert!(k.weights.iter().all(|w| w.is_finite() && *w >= 0.0));
                assert_eq!(k.weights.len(), k.size * k.size);
            }
        }
    }

    #[test]
    fn radius_one_smooth_kernels_are_empty() {
        // Known limitation: with R = 1 only the centre cell has r < 1, and the
        // smooth shells are 0 at r = 0, so the kernel is all zeros (U == 0).
        let k = ClassicKernel::new(1, vec![1.0], ClassicKernelShell::Exponential);
        assert_eq!(k.weights.iter().sum::<f32>(), 0.0);
    }

    #[test]
    fn kernel_is_radially_symmetric_and_zero_outside_radius() {
        let k = ClassicKernel::new(13, vec![1.0], ClassicKernelShell::Exponential);
        let r = k.radius as i32;
        let at = |dx: i32, dy: i32| k.weights[((dy + r) * k.size as i32 + dx + r) as usize];
        assert_eq!(at(0, 0), 0.0, "exponential shell is zero at the centre");
        assert_eq!(at(r, 0), 0.0, "zero at r = R");
        for (dx, dy) in [(3, 4), (7, 2), (10, 1)] {
            let v = at(dx, dy);
            for (a, b) in [(-dx, dy), (dx, -dy), (dy, dx), (-dy, -dx)] {
                assert!((at(a, b) - v).abs() < 1e-9);
            }
        }
        // Peak of the bump sits at half radius.
        let ring = (1..r)
            .max_by(|&a, &b| at(a, 0).partial_cmp(&at(b, 0)).unwrap())
            .unwrap();
        assert!((ring - r / 2).abs() <= 1, "peak at {ring}");
    }

    #[test]
    fn kernel_shell_shapes() {
        for shell in [
            ClassicKernelShell::Exponential,
            ClassicKernelShell::Polynomial,
        ] {
            assert_eq!(kernel_shell(shell, 0.0), 0.0);
            assert_eq!(kernel_shell(shell, 1.0), 0.0);
            assert!((kernel_shell(shell, 0.5) - 1.0).abs() < 1e-6);
            assert!((kernel_shell(shell, 0.3) - kernel_shell(shell, 0.7)).abs() < 1e-5);
        }
        assert_eq!(kernel_shell(ClassicKernelShell::Step, 0.1), 0.0);
        assert_eq!(kernel_shell(ClassicKernelShell::Step, 0.5), 1.0);
        // Out-of-range inputs are clamped, never NaN.
        assert!(kernel_shell(ClassicKernelShell::Exponential, -3.0).is_finite());
    }

    #[test]
    fn growth_function_shape() {
        let (mu, sigma) = (0.15, 0.015);
        assert!((growth_gaussian(mu, mu, sigma) - 1.0).abs() < 1e-6);
        assert!((growth_gaussian(0.0, mu, sigma) + 1.0).abs() < 1e-6);
        assert!((growth_gaussian(1.0, mu, sigma) + 1.0).abs() < 1e-6);
        // Symmetric about mu, crosses zero at mu +/- sigma*sqrt(2 ln 2).
        let half = sigma * (2.0f32 * 2.0f32.ln()).sqrt();
        assert!(growth_gaussian(mu + half, mu, sigma).abs() < 1e-5);
        assert!(
            (growth_gaussian(mu - 0.01, mu, sigma) - growth_gaussian(mu + 0.01, mu, sigma)).abs()
                < 1e-6
        );
        // Monotone on each side.
        assert!(growth_gaussian(0.14, mu, sigma) > growth_gaussian(0.13, mu, sigma));
        assert!(growth_gaussian(0.16, mu, sigma) > growth_gaussian(0.17, mu, sigma));
        // Degenerate sigma does not produce NaN.
        assert!(growth_gaussian(0.2, 0.2, 0.0).is_finite());
    }

    #[test]
    fn orbium_rle_decodes_to_published_shape() {
        let p = decode_lenia_rle(ORBIUM_RLE);
        assert_eq!(p.len(), 20);
        assert!(p.iter().all(|r| r.len() == 20));
        let total: f32 = p.iter().flatten().sum();
        assert!((total - 76.8627).abs() < 1e-2, "mass {total}");
        let max = p.iter().flatten().cloned().fold(0.0, f32::max);
        assert_eq!(max, 1.0);
        assert!(p.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
        // Spot-check the encoding: row 0 is "7.MD6.qL" -> 13/255 at col 7.
        assert!((p[0][7] - 13.0 / 255.0).abs() < 1e-6);
        assert!((p[0][8] - 4.0 / 255.0).abs() < 1e-6);
        assert!((p[0][15] - 60.0 / 255.0).abs() < 1e-6);
        assert_eq!(
            decode_lenia_rle("2A$o!"),
            vec![vec![1.0 / 255.0, 1.0 / 255.0], vec![1.0, 0.0]]
        );
    }

    /// Lenia science check: the canonical Orbium under its published
    /// parameters is a soliton. It must survive, keep a near-constant mass,
    /// stay compact, and glide.
    #[test]
    fn canonical_orbium_is_a_stable_glider() {
        let (kernel, growth) = orbium_like_kernel();
        let (w, h) = (48, 48);
        let mut field = ClassicLeniaField::new(w, h);
        stamp_orbium_like(&mut field, w / 2, h / 2, 1.0);
        let m0 = mass(&field);

        let field = run(field, &kernel, growth, 30);
        let m30 = mass(&field);
        let c30 = torus_com(&field);
        let field = run(field, &kernel, growth, 30);
        let m60 = mass(&field);
        let c60 = torus_com(&field);

        assert!(field
            .cells
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        for m in [m30, m60] {
            let ratio = m / m0;
            assert!(
                (0.85..1.05).contains(&ratio),
                "mass ratio {ratio} (m0={m0}, m={m})"
            );
        }
        assert!(
            (m60 - m30).abs() / m30 < 0.03,
            "mass drifts: {m30} -> {m60}"
        );
        let support = field.cells.iter().filter(|v| **v > 0.01).count();
        assert!(
            (150..300).contains(&support),
            "support {support} cells: not compact"
        );
        let moved = torus_dist(c30, c60, w, h);
        assert!(moved > 3.0, "Orbium should glide, moved only {moved}");
    }

    #[test]
    fn non_viable_patterns_die_and_empty_stays_empty() {
        let (kernel, growth) = orbium_like_kernel();
        // Empty field: U = 0 -> growth = -1 -> stays 0.
        let empty = run(ClassicLeniaField::new(32, 32), &kernel, growth, 3);
        assert_eq!(mass(&empty), 0.0);

        // Uniform field stays uniform (translation symmetry) and bounded.
        let mut full = ClassicLeniaField::new(32, 32);
        full.cells.fill(1.0);
        let full = run(full, &kernel, growth, 4);
        let first = full.cells[0];
        assert!((first - 0.6).abs() < 1e-4, "{first}");
        assert!(full.cells.iter().all(|v| (v - first).abs() < 1e-5));

        // A Gaussian blob under Orbium params does not blow up and does not
        // vanish instantly, but (unlike Orbium) is not a soliton.
        let mut blob = ClassicLeniaField::new(48, 48);
        for y in 0..48 {
            for x in 0..48 {
                let d2 = ((x as f32 - 24.0).powi(2) + (y as f32 - 24.0).powi(2)) / (2.0 * 16.0);
                blob.set(x, y, (-d2).exp());
            }
        }
        let b0 = mass(&blob);
        let b5 = run(blob, &kernel, growth, 5);
        assert!(b5
            .cells
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let b5m = mass(&b5);
        assert!(b5m > 0.3 * b0 && b5m < 1.5 * b0, "{b0} -> {b5m}");
    }

    #[test]
    fn field_wraps_and_clamps() {
        let mut f = ClassicLeniaField::new(5, 4);
        f.set(0, 0, 3.0);
        assert_eq!(f.cells[0], 1.0);
        f.set(4, 3, -2.0);
        assert_eq!(f.get_wrap(-1, -1), 0.0);
        f.set(4, 3, 0.5);
        assert_eq!(f.get_wrap(-1, -1), 0.5);
        assert_eq!(f.get_wrap(5, 4), 1.0);
    }
}
