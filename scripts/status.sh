#!/bin/bash
# One-command overview of the training queue. Run from anywhere:
#     bash scripts/status.sh
cd "$(dirname "$0")/.."

echo "══ GPU ══"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu \
           --format=csv,noheader | sed 's/^/  /'

echo
echo "══ ŞU AN EĞİTİLEN ══"
CUR=$(pgrep -af "experiments/train_(v2|graph_probe).py" | grep -o -- "--run-name [^ ]*" | awk '{print $2}' | head -1)
if [ -z "$CUR" ]; then
  echo "  (yok)"
else
  LOG="runs/$CUR.log"
  STEP=$(grep -E '^  ep[0-9]+ \[' "$LOG" | tail -1)
  EP=$(grep -cE '^--- epoch|^  ep[0-9]+ [0-9.]+min' "$LOG")
  SEC=$(grep -E '^--- epoch|^  ep[0-9]+ [0-9.]+min' "$LOG" | tail -1 | grep -oE '\(?[0-9.]+ ?min' | grep -oE '[0-9.]+' | head -1)
  TOT=$(grep -o -- "--epochs [0-9]*" <<<"$(pgrep -af 'train_(v2|graph_probe).py' | head -1)" | awk '{print $2}')
  ELAPSED=$(ps -o etime= -p "$(pgrep -f "run-name $CUR" | head -1)" 2>/dev/null | tr -d ' ')
  echo "  koşu      : $CUR"
  echo "  geçen süre: $ELAPSED"
  echo "  epoch     : $EP / ${TOT:-?} tamamlandı"
  echo "  son adım  : ${STEP:-  (ilk epoch sürüyor)}"
  [ -n "$SEC" ] && [ -n "$TOT" ] && \
    echo "  kalan tah.: ~$(python3 -c "print(f'{($TOT-$EP)*$SEC/60:.1f}')") saat (epoch başına ${SEC} dk)"
  echo
  grep -E '^--- epoch|^  ep[0-9]+ [0-9.]+min' "$LOG" | tail -3 | sed 's/^/  /'
fi

echo
echo "══ KUYRUK ══"
grep -E "^ *run v2" scripts/run_revision_queue.sh | awk '{print $2}' | while read -r n; do
  if [ -f "runs/$n/results.json" ]; then st="bitti  "
  elif [ "$n" = "$CUR" ];            then st="ÇALIŞIYOR"
  else                                    st="sırada "; fi
  printf "  %-9s %s\n" "$st" "$n"
done

echo
echo "══ BİTEN KOŞULAR (test kümesi) ══"
python3 - <<'PY'
import json, glob, os
rows=[]
for f in sorted(glob.glob('runs/*/results.json')):
    r=json.load(open(f)); t=r['test']
    rows.append((os.path.basename(os.path.dirname(f)), t['slvh']['auroc_patient'],
                 t['dlv']['auroc_patient'], t['composite_slvh_dlv']['auroc_patient'],
                 t['mean_auroc_image'], t['mean_auroc_patient'], r['total_min']))
if not rows:
    print('  (henüz yok)')
else:
    print(f"  {'koşu':<24}{'SLVH':>7}{'DLV':>7}{'COMP':>7}{'img':>8}{'hasta':>8}{'dk':>7}   (SLVH/DLV/COMP hasta düzeyi)")
    for r in sorted(rows, key=lambda x:-x[4]):
        print(f"  {r[0]:<24}{r[1]:>7.4f}{r[2]:>7.4f}{r[3]:>7.4f}{r[4]:>8.4f}{r[5]:>8.4f}{r[6]:>7.0f}")
PY
