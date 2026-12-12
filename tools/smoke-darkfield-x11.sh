#!/usr/bin/env bash
# Called inside a disposable X11 session (e.g. xvfb-run) with a WGPU adapter.
set -euo pipefail
bin=${1:?supply the built primordia binary}
out=${2:?supply the output directory}
mkdir -p "$out"
timeout 45s "$bin" --desktop --seed 7 --size 132x72 --frames 12 --checkpoint-out "$out/opening.world.json" > "$out/presentation.txt" 2>&1 || {
    status=$?
    cat "$out/presentation.txt" >&2
    exit "$status"
}
grep -Eq 'Darkfield verified presentation: frames=12 ticks=[1-9][0-9]* seed=0x7 field=132x72' "$out/presentation.txt"
checkpoint_tick="$(sed -En 's/.*frames=12 ticks=([0-9]+).*/\1/p' "$out/presentation.txt")"
test -s "$out/opening.world.json"
timeout 45s "$bin" --desktop --checkpoint-in "$out/opening.world.json" --frames 12 > "$out/resumed-presentation.txt" 2>&1 || {
    status=$?
    cat "$out/resumed-presentation.txt" >&2
    exit "$status"
}
resumed_tick="$(sed -En 's/.*frames=12 ticks=([0-9]+).*/\1/p' "$out/resumed-presentation.txt")"
[[ "$resumed_tick" =~ ^[0-9]+$ && "$resumed_tick" -gt "$checkpoint_tick" ]]

timeout 45s "$bin" --desktop --tidal --seed 7 --size 132x72 --frames 12 > "$out/tidal-presentation.txt" 2>&1 || {
    status=$?
    cat "$out/tidal-presentation.txt" >&2
    exit "$status"
}
grep -Eq 'frames=12 ticks=[1-9][0-9]* seed=0x7 field=132x72 model=tidal-lens' "$out/tidal-presentation.txt"

timeout 45s "$bin" --desktop --resident --seed 7 --size 132x72 --frames 12 > "$out/marrowlight-presentation.txt" 2>&1 || {
    status=$?
    cat "$out/marrowlight-presentation.txt" >&2
    exit "$status"
}
cat "$out/marrowlight-presentation.txt"
grep -Eq 'frames=12 ticks=[1-9][0-9]* seed=0x7 field=132x72 model=marrowlight' "$out/marrowlight-presentation.txt"
grep -qx 'Marrowlight field transfers: uploads=1 readbacks=0' "$out/marrowlight-presentation.txt"


"$bin" --desktop --seed 7 --size 132x72 --atlas-out "$out/atlas-report.json" > "$out/interactive.txt" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
window=
for _ in {1..75}; do
    kill -0 "$pid"
    window="$(xdotool search --onlyvisible --name 'Primordia \| Darkfield' | head -1 || true)"
    if [[ -n "$window" ]] && xdotool getwindowname "$window" | grep -Eq 'tick [1-9]'; then break; fi
    sleep 0.2
done
test -n "$window"
test_title() {
    local pattern=$1
    for _ in {1..40}; do
        title="$(xdotool getwindowname "$window")"
        if grep -Eq "$pattern" <<<"$title"; then
            printf '%s\n' "$title"
            return
        fi
        sleep 0.1
    done
    echo "Unexpected title: $title; expected $pattern" >&2
    return 1
}
test_title 'live · 0x7 / tick [1-9]'
xdotool windowfocus --sync "$window"
[[ "$(xdotool getwindowfocus)" == "$window" ]]
sleep .15
# Hold keys over at least one display interval on slower X11 runners.
press() {
    xdotool keydown "$1"
    sleep .08
    xdotool keyup "$1"
}
press space
initial=$(test_title 'PAUSED')
tick=$(sed -E 's/.*\/ tick ([0-9]+).*/\1/' <<<"$initial")
press n
test_title "PAUSED.*tick $((tick + 1)) ·"
press l
test_title '× cells'
press equal
test_title '1\.2× cells'
xdotool mousemove --window "$window" 520 340 click 1
test_title 'cell [0-9]+,[0-9]+ · channel [0-9]+:'
press 0
test_title '1\.0× smooth'
test_title 'Atlas@[0-9]+: [1-9][0-9]* candidates'
press f
test_title 'candidate #[1-9][0-9]* · [1-9][0-9]* cells'
press e
test_title 'Atlas report saved'
python3 - "$out/atlas-report.json" <<'PY_ATLAS'
import json, sys
sample = json.load(open(sys.argv[1], encoding="utf-8"))
assert sample["schema"] == "primordia-specimen-atlas-v1"
assert sample["seed"] == 7 and sample["sampled_tick"] > 0
assert sample["candidate_count"] == len(sample["candidates"]) > 0
assert any(row["id"] == sample["selected_id"] for row in sample["candidates"])
PY_ATLAS
before=$(sha256sum "$out/atlas-report.json")
press e
test_title 'existing files are never overwritten'
test "$before" = "$(sha256sum "$out/atlas-report.json")"
import -window "$window" "$out/darkfield.png"
# Confirm capture includes actual colored pixels, not a blank compositor image.
colors=$(identify -format '%k' "$out/darkfield.png")
test "$colors" -gt 40
frozen=$(test_title 'PAUSED')
frozen_tick=$(sed -E 's/.*\/ tick ([0-9]+).*/\1/' <<<"$frozen")
press o
test_title "PAUSED.*tick $frozen_tick ·.*phase contrast"
import -window "$window" "$out/lumen-veil.png"
phase_pixels="$(compare -metric AE "$out/darkfield.png" "$out/lumen-veil.png" null: 2>&1 || test "$?" -eq 1)"
test "$phase_pixels" -gt 1000
press o
test_title "PAUSED.*tick $frozen_tick ·.*smooth"
import -window "$window" "$out/lumen-return.png"
compare -metric AE "$out/darkfield.png" "$out/lumen-return.png" null:
press Escape
for _ in {1..20}; do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 0.15
done
if kill -0 "$pid" 2>/dev/null; then echo "Darkfield did not exit on Escape" >&2; exit 1; fi
wait "$pid"
cat "$out/presentation.txt"
printf 'Darkfield X11 presentation and interaction verified; screenshot colors: %s\n' "$colors"

"$bin" --desktop --resident --seed 7 --size 132x72 > "$out/marrowlight-interactive.txt" 2>&1 &
pid=$!
window=
for _ in {1..75}; do
    kill -0 "$pid"
    window="$(xdotool search --onlyvisible --name 'Primordia \| Darkfield' | head -1 || true)"
    if [[ -n "$window" ]] && xdotool getwindowname "$window" | grep -Eq 'GPU-resident'; then break; fi
    sleep .2
done
test -n "$window"
test_title 'GPU-resident · field ↑1 ↓0'
xdotool windowfocus --sync "$window"
[[ "$(xdotool getwindowfocus)" == "$window" ]]
sleep .15
press space
initial=$(test_title 'PAUSED')
tick=$(sed -E 's/.*\/ tick ([0-9]+).*/\1/' <<<"$initial")
press n
test_title "PAUSED.*tick $((tick + 1)) ·.*field ↑1 ↓0"
xdotool mousemove --window "$window" 520 340 click 1
test_title 'coordinates only'
import -window "$window" "$out/marrowlight.png"
colors=$(identify -format '%k' "$out/marrowlight.png")
test "$colors" -gt 40
press Escape
for _ in {1..20}; do
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep .15
done
if kill -0 "$pid" 2>/dev/null; then echo "Marrowlight did not exit on Escape" >&2; exit 1; fi
wait "$pid"
printf 'Marrowlight X11 resident simulation verified; screenshot colors: %s\n' "$colors"
