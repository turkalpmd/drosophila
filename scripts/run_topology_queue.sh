#!/bin/bash
# Merged queue, in priority order:
#   1. the fair topology comparison  (bio x3 seeds vs compartment-preserving x3 draws)
#   2. the synapse-annotation model   (real annotations vs shuffled-sign vs shuffled-strength)
#   3. the coarser nulls              (degree-preserving, Erdos-Renyi)
#   4. the resting-state reference
# Finished runs are skipped, so this can be restarted at any time.
set -u
cd "$(dirname "$0")/.."
run () {
  name=$1; shift
  [ -f "runs/$name/results.json" ] && { echo "SKIP $name"; return; }
  while pgrep -f "experiments/train_graph_probe.py" > /dev/null; do sleep 30; done
  echo "=== $(date +%H:%M) START $name ==="
  python3 -u experiments/train_graph_probe.py --run-name "$name" "$@" > "runs/$name.log" 2>&1 \
    || { echo "FAILED $name"; tail -5 "runs/$name.log"; return; }
  grep -E "TEST|sign gates" "runs/$name.log" | tail -2
}
E="--epochs 5"
NT="--model nt --graph bio --batch-size 16 $E"
# 1. fair topology test
run probe_bio_s0        --graph bio    --seed 0 $E
run probe_comp_0        --graph comp_0 --seed 0 $E
run probe_bio_s1        --graph bio    --seed 1 $E
run probe_comp_1        --graph comp_1 --seed 0 $E
# 2. does the model that reads the synapse annotations do better, and is it the annotations?
run probe_nt_s0         $NT --seed 0
run probe_nt_shufsign_s0 $NT --seed 0 --shuffle-nt
run probe_nt_shufstr_s0  $NT --seed 0 --shuffle-strength
run probe_nt_s1         $NT --seed 1
run probe_nt_shufsign_s1 $NT --seed 1 --shuffle-nt
run probe_nt_shufstr_s1  $NT --seed 1 --shuffle-strength
# 3. remaining topology arms
run probe_bio_s2        --graph bio    --seed 2 $E
run probe_comp_2        --graph comp_2 --seed 0 $E
run probe_degpres_0     --graph degpres_0 --seed 0 $E
run probe_er_0          --graph er_0      --seed 0 $E
run probe_degpres_1     --graph degpres_1 --seed 0 $E
run probe_er_1          --graph er_1      --seed 0 $E
# 4. reference
run probe_bio_s0_rest   --graph bio --seed 0 $E --resting
echo "=== $(date +%H:%M) TOPOLOGY QUEUE COMPLETE ==="
