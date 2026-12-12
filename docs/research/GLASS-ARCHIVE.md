# Glass Archive: resume the same world

A **genome** describes a world or a specimen; a **checkpoint** can continue
one exact CPU run. Legacy genome, Chronicle and Bestiary files are not
rewritten or migrated by this feature.

```sh
primordia --headless --seed 7 --size 48x32 --ticks 120 --checkpoint-out a.world.json
primordia --headless --checkpoint-in a.world.json --ticks 60 --census --json --checkpoint-out b.world.json
```

The second command reports tick 180, not tick 60. The checkpoint supplies
the seed and dimensions; another seed or size is rejected. For multiple
reports, `--every` uses absolute world ticks. The first Census report after a
restart is a new observation baseline: the observer is not part of the world
state. In Darkfield, use the same flags with `--desktop` instead of
`--headless`; this opens the initial world without a time jump and writes
its final state on clean exit. A fatal render error does not publish a
checkpoint. GPU/detail continuation and an interactive save/open dialog
are not part of this workflow.

`primordia-cpu-world` version 1 stores the field and signed rules, seed,
absolute tick, motion/entropy and previous center, and all replayable
ChaCha12 stream coordinates. The initial seeded sequence matches the
locked rand 0.8 `StdRng`; the explicit algorithm is now part of the
schema. The scratch buffer is regenerated and overwritten by the next
tick, not persisted. There is no cross-platform/compiler bitwise promise.

### File behavior and constraints

- Writes complete and sync a temporary sibling file, then expose it
  atomically at a **new** destination using a hard link. No existing
  path is overwritten. Use a directory that already exists and a
  filesystem with hard-link support (for example NTFS or ext4, not exFAT).
- Read-only validation rejects malformed JSON, unsupported schemas,
  oversized data, invalid dimensions/channels, incompatible rule and
  tap ranges, and non-finite or out-of-range density before stepping.
  It never renames or deletes the user's input. The reader caps input at
  48 MiB and the CPU field at 147,456 reported cells.
- The path commit provides atomic visibility of complete bytes; no
  guarantee is made for sudden power loss before the filesystem commits
  directory metadata. Valid-looking accidental edits are not authenticated.
- Uninterrupted and reopened runs are tested across the 2400-tick reseed,
  including RNG position and per-cell values, and via independent CLI
  processes. This is not a claim of biological memory or per-track
  lineage persistence.

## Observed native resume

On the Linux X11 cloud host, software Vulkan displayed a seeded 132×72
world for 12 frames then closed and created a checkpoint at tick 5.
A second native process opened that same file and presented 12 additional
frames, reaching tick 10. The separate interaction check still passed
pause, exactly one manual step, cell inspection, zoom and Escape. These
tick/frame counts describe the observed run, not a performance rate or
a physical Windows/RTX test.

The pre-Apotheosis reference seed/grid matrix also remained unchanged:
all nine deterministic report records matched after dropping wall time.
