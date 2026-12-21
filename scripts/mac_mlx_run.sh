#!/bin/zsh
# Paper A, Mac: MLX KV-cache cross-check for Gemma-4, Gemma-3 and Qwen3.5 (8-bit MLX weights from mlx-community).
# Resumable: downloads resume, finished models are skipped, and mlx_kv_check.py skips finished (item, mode) rows.
# Run under launchd so it keeps running when the terminal closes, and under caffeinate so the Mac does not sleep:
#   launchctl submit -l papera.mlxkv -- /bin/zsh -c 'caffeinate -i /bin/zsh <repo>/scripts/mac_mlx_run.sh'
# launchd restarts a submitted job when it exits, so the script removes its own job at the end, and a DONE marker
# makes any restart a no-op.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
PY="$REPO/.venv-mlx/bin/python"
HF="$REPO/.venv-mlx/bin/hf"
LOG="$REPO/results/mlx_logs"
N="${SOL_MLX_PASSAGES:-5}"
mkdir -p "$LOG" "$HOME/models"
DONE="$LOG/DONE_n$N"
if [ -f "$DONE" ]; then
  echo "$(date) already done (n=$N)" >> "$LOG/run.log"
  launchctl remove papera.mlxkv 2>/dev/null
  exit 0
fi
touch "$LOG/run.log"
if [ "$(grep -c FAILED "$LOG/run.log")" -ge 3 ]; then
  echo "$(date) 3 failures: giving up, job removed" >> "$LOG/run.log"
  launchctl remove papera.mlxkv 2>/dev/null
  exit 0
fi
echo "$(date) start n=$N pid $$" >> "$LOG/run.log"
for spec in "gemma4:mlx-community/gemma-4-12B-it-8bit:gemma4-12b-mlx8" \
            "gemma3:mlx-community/gemma-3-12b-it-8bit:gemma3-12b-mlx8" \
            "qwen35:mlx-community/Qwen3.5-9B-8bit:qwen35-9b-mlx8"; do
  fam="${spec%%:*}"; rest="${spec#*:}"; repo="${rest%%:*}"; dir="$HOME/models/${rest#*:}"
  out="$REPO/results/mlx_kv_${fam}_n$N.json"
  if [ -f "$out" ]; then echo "$(date) $fam done already" >> "$LOG/run.log"; continue; fi
  echo "$(date) download $repo" >> "$LOG/run.log"
  "$HF" download "$repo" --local-dir "$dir" >> "$LOG/dl_$fam.log" 2>&1 || { echo "$(date) download FAILED $fam" >> "$LOG/run.log"; exit 1; }
  echo "$(date) run $fam" >> "$LOG/run.log"
  HF_HUB_OFFLINE=1 "$PY" -u scripts/mlx_kv_check.py --model "$dir" --family "$fam" --out "$out" --n-passages "$N" \
      >> "$LOG/run_$fam.log" 2>&1 || { echo "$(date) run FAILED $fam" >> "$LOG/run.log"; exit 1; }
  echo "$(date) $fam finished" >> "$LOG/run.log"
done
touch "$DONE"
echo "$(date) ALL DONE n=$N" >> "$LOG/run.log"
launchctl remove papera.mlxkv 2>/dev/null
exit 0
