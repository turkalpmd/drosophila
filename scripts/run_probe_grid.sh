#!/bin/bash
# Replicated topology test. Interleaved so that an early stop still leaves a
# balanced bio-vs-compartment comparison, which is the fair one (identical hop
# profile). Degree-preserving and Erdos-Renyi nulls follow; they reach the
# readout in 2 hops instead of 4, so they test something coarser.
set -u
cd "$(dirname "$0")/.."
run () {
  name=$1; shift
  [ -f "runs/$name/results.json" ] && { echo "SKIP $name"; return; }
  echo "=== $(date +%H:%M) START $name ==="
  python3 -u experiments/train_graph_probe.py --run-name "$name" "$@" > "runs/$name.log" 2>&1 \
    || { echo "FAILED $name"; tail -5 "runs/$name.log"; return; }
  grep -E "TEST" "runs/$name.log" | tail -1
}
E="--epochs 5"
run probe_none_s0       --graph none      --seed 0 $E
run probe_bio_s0        --graph bio       --seed 0 $E
run probe_comp_0        --graph comp_0    --seed 0 $E
run probe_bio_s1        --graph bio       --seed 1 $E
run probe_comp_1        --graph comp_1    --seed 0 $E
run probe_bio_s2        --graph bio       --seed 2 $E
run probe_comp_2        --graph comp_2    --seed 0 $E
run probe_degpres_0     --graph degpres_0 --seed 0 $E
run probe_er_0          --graph er_0      --seed 0 $E
run probe_degpres_1     --graph degpres_1 --seed 0 $E
run probe_er_1          --graph er_1      --seed 0 $E
run probe_bio_s0_rest   --graph bio       --seed 0 $E --resting
echo "=== $(date +%H:%M) GRID COMPLETE ==="
