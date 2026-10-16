#!/bin/bash
# After the retinotopic result the frozen-feature question is settled. What is
# left: the end-to-end random control (the only place a co-adaptation effect can
# hide), then one degree-preserving draw for completeness. Extra seeds dropped.
set -u
cd "$(dirname "$0")/.."
busy () { pgrep -f "experiments/train_(graph_probe|v2).py" > /dev/null; }
while busy; do sleep 30; done
if [ ! -f runs/v2_dn121_random/results.json ]; then
  echo "=== $(date +%H:%M) START v2_dn121_random (resume from epoch 6) ==="
  python3 -u experiments/train_v2.py --run-name v2_dn121_random --encoder densenet121 --hidden 128 \
    --layers 4 --seed 0 --workers 8 --patience 4 --batch-size 16 --epochs 14 --graph random80k \
    --inject idx_visual --resume >> runs/v2_dn121_random.log 2>&1
  grep -E "MEAN image" runs/v2_dn121_random.log | tail -1
fi
while busy; do sleep 30; done
if [ ! -f runs/probe_degpres_0/results.json ]; then
  echo "=== $(date +%H:%M) START probe_degpres_0 ==="
  python3 -u experiments/train_graph_probe.py --run-name probe_degpres_0 --graph degpres_0 --seed 0 --epochs 5 > runs/probe_degpres_0.log 2>&1
  grep -E "TEST" runs/probe_degpres_0.log | tail -1
fi
echo "=== $(date +%H:%M) QUEUE 3 COMPLETE ==="
python3 scripts/analysis/compare_probes.py
python3 scripts/compare_v2_runs.py
