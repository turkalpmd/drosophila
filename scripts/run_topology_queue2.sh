#!/bin/bash
# Re-prioritised after the first results: on frozen features the fly graph, the
# compartment-shuffled graph and no graph are indistinguishable to +/-0.002, and
# transmitter sign carries no information. What is still open:
#   * strength (norm) information            -> nt_shufstr_s0 (running)
#   * does a learned resting state change it  -> bio_rest vs comp_rest
#   * the coarser nulls, one draw each        -> er_0, degpres_0
#   * the paused END-TO-END random control    -> v2_dn121_random (co-adaptation is the
#                                                one place a topology effect could hide)
# Extra seeds/draws come last; with CIs this tight they add little.
set -u
cd "$(dirname "$0")/.."
busy () { pgrep -f "experiments/train_(graph_probe|v2).py" > /dev/null; }
run () {
  name=$1; shift
  [ -f "runs/$name/results.json" ] && { echo "SKIP $name"; return; }
  while busy; do sleep 30; done
  echo "=== $(date +%H:%M) START $name ==="
  python3 -u experiments/train_graph_probe.py --run-name "$name" "$@" > "runs/$name.log" 2>&1 \
    || { echo "FAILED $name"; tail -5 "runs/$name.log"; return; }
  grep -E "TEST|sign gates" "runs/$name.log" | tail -2
}
E="--epochs 5"; NT="--model nt --graph bio --batch-size 16 $E"
run probe_nt_shufstr_s0  $NT --seed 0 --shuffle-strength
# THE decisive pair: the builder scrambles the retina (token (r,c) -> an arbitrary
# optic neuron). Retinotopic assignment by soma position vs the same neurons in
# random order. If wiring can matter at all, it must matter here.
run probe_bio_retino_s0   --graph bio    --seed 0 $E --inject retinotopic
run probe_bio_scram_s0    --graph bio    --seed 0 $E --inject scrambled
run probe_comp_0_retino   --graph comp_0 --seed 0 $E --inject retinotopic
run probe_bio_retino_s1   --graph bio    --seed 1 $E --inject retinotopic
run probe_bio_scram_s1    --graph bio    --seed 1 $E --inject scrambled
run probe_bio_s0_rest    --graph bio    --seed 0 $E --resting
run probe_comp_0_rest    --graph comp_0 --seed 0 $E --resting
# mechanism test: if the mean-pooled readout is what erases the wiring, an
# attention readout that can single out nodes should separate bio from comp
run probe_bio_s0_att     --graph bio    --seed 0 $E --readout attention
run probe_comp_0_att     --graph comp_0 --seed 0 $E --readout attention
run probe_er_0           --graph er_0      --seed 0 $E
run probe_degpres_0      --graph degpres_0 --seed 0 $E
# end-to-end random control, resumed from its epoch-6 checkpoint
if [ ! -f runs/v2_dn121_random/results.json ]; then
  while busy; do sleep 30; done
  echo "=== $(date +%H:%M) START v2_dn121_random (resume) ==="
  python3 -u experiments/train_v2.py --run-name v2_dn121_random --encoder densenet121 --hidden 128 \
    --layers 4 --seed 0 --workers 8 --patience 4 --batch-size 16 --epochs 14 --graph random80k \
    --inject idx_visual --resume >> runs/v2_dn121_random.log 2>&1
  grep -E "MEAN image" runs/v2_dn121_random.log | tail -1
fi
run probe_nt_s1          $NT --seed 1
run probe_nt_shufsign_s1 $NT --seed 1 --shuffle-nt
run probe_nt_shufstr_s1  $NT --seed 1 --shuffle-strength
run probe_bio_s2         --graph bio    --seed 2 $E
run probe_comp_2         --graph comp_2 --seed 0 $E
run probe_er_1           --graph er_1      --seed 0 $E
run probe_degpres_1      --graph degpres_1 --seed 0 $E
echo "=== $(date +%H:%M) QUEUE 2 COMPLETE ==="
