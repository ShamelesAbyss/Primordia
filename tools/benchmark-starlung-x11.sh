#!/usr/bin/env bash
# Run inside an isolated X11 display with the intended software/hardware adapter.
# Supply a verified immutable executable; this command does not build it.
set -euo pipefail
bin=${1:?supply the built primordia binary}
frames=${2:-48}
seed=${3:-7}
affinity=${PRIMORDIA_BENCH_CPUS:-}
exec_on_cpu=()
if [[ -n $affinity ]]; then exec_on_cpu=(taskset -c "$affinity"); fi
before=$(sha256sum "$bin")
printf '# executable=%s\n' "$before"
printf '# frames=%s seed=%s affinity=%s rayon=%s llvmpipe=%s\n' \
  "$frames" "$seed" "${affinity:-unbound}" "${RAYON_NUM_THREADS:-default}" "${LP_NUM_THREADS:-default}"
for rep in 1 2 3; do
  for size in 132x72 384x216; do
    for backend in cpu resident; do
      candidates=(quiet balanced rapid)
      [[ $rep == 2 ]] && candidates=(rapid balanced quiet)
      for pace in "${candidates[@]}"; do
        extra=()
        [[ $backend == resident ]] && extra+=(--resident)
        printf 'rep=%s backend=%s size=%s pace=%s\n' "$rep" "$backend" "$size" "$pace"
        result=$(timeout 35s "${exec_on_cpu[@]}" "$bin" --desktop --seed "$seed" --size "$size" --frames "$frames" --pace "$pace" "${extra[@]}")
        printf '%s\n' "$result"
        if [[ $backend == resident ]]; then
          grep -q 'model=marrowlight$' <<<"$result"
          grep -qx 'Marrowlight field transfers: uploads=1 readbacks=0' <<<"$result"
        fi
      done
    done
  done
done
[[ $(sha256sum "$bin") == "$before" ]]
