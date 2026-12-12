# Manyfold: matched worlds, finite experiments

Manyfold runs a Tidal world and its diffusion control for each seed in a
specified consecutive range. Each pair shares geometry, initial field,
initial mass and step count, changing only the directed transport term.
Each worker runs its two worlds in succession and drops the first field
before allocating the second. Results are returned in seed order, regardless
of how workers finish.

```sh
primordia --headless --survey 12 --workers 4 --seed 1 --size 64x40 --ticks 1500 --json
```

- The seed defaults to 1, and `--workers` defaults to 2. The effective
  number of workers cannot exceed the number of pairs.
- The scheduler accepts at most 24 pairs, four workers and 200 million
  total cell-steps across both arms. Fields use the Tidal size limit.
  The work budget is verified before worker allocation.
- The report contains each model's final observations, final mass
  residual and final density variance. A variance ratio is null when the
  control variance is zero or the ratio cannot be represented. The median
  is computed over representable ratios only; coverage is not lineage count.
- Workers do not mutate saved worlds, share traits, or write to disk.
  This is a controlled comparison, not selecting successful organisms or
  simulating heredity. Save the optional JSON yourself for repeatability.
- Matching results across worker counts are verified on the same build;
  this is not an assertion of cross-platform floating-point identity.

## Results from the initial batch

Twelve seeds (1–12), 64×40 cells, 1,500 ticks per world: 92,160,000 cell
updates over both arms. All 12 Tidal runs retained more spatial variance
than the matched diffusion controls by the final tick. The median variance
ratio was 22.45×; the largest final absolute mass residual was
`7.10542736e-15`. This is a stronger control comparison than selecting one
attractive frame, not a test for reproduction or for ecological survival.

The isolated Linux cloud host (AMD EPYC 9V74 as reported by the host,
Rust 1.97.1 locked release build) ran three fresh-process trials at each
worker count, interleaved. Median end-to-end command times were **1.720 s**
for one worker and **0.524 s** for four (about **3.28×** on this host).
All result values matched exactly after removing the two worker-count
metadata fields. These timings do not measure graphics, interactive
responsiveness or physical desktop hardware.

- [All twelve paired results](manyfold-seeds-1-to-12.json)
- [Six raw time samples](manyfold-workers.csv)
