#!/bin/bash
# tools_aimd/calibrate_unbound_profile.sh - GPU-window calibration runner for the
# nokeep Qwen4-35B-A3B-Unbound Q8_0 arm: --dump-routing traces over the standard
# 45-prompt corpus -> calibrated 40x256 expert profile -> coverage stats vs the
# neutral profile -> repoint strata-qwen4-unbound-q8.json at it.
#
# GATED: refuses to start while :9000 answers or the 3090 holds >200 MiB (binary
# rule - one engine at a time; the house serve owns the GPU). Stop the house first
# (serve-swap procedure), then launch detached:
#   systemd-run --user --unit=unbound-q8-calib --collect --property=MemoryMax=infinity \
#     bash /home/jacob/strata-aimd/tools_aimd/calibrate_unbound_profile.sh
# Resumable: the collector skips prompts whose trace file already exists, so a
# failed/aborted run continues where it stopped.
set -euo pipefail

TREE=/home/jacob/strata-aimd
PY="$TREE/.venv/bin/python"
CFG="$TREE/strata-qwen4-unbound-q8.json"
TRACES=/home/jacob/Strata-data/profiles/traces-unbound-q8
PROF=/home/jacob/Strata-data/profiles/expert-profile-qwen4-unbound.bin
NEUTRAL=/home/jacob/strata-0226-tq/terminal/data/expert-profile-qwen4.bin
RECEIPT="$TREE/docs/bench-results/2026-12-08-unbound-q8-profile-calibration"
SLOTS="${SLOTS:-4961}"   # measured Q8-arm VRAM fill on this rig (12/05 receipt)

# --- gate: the GPU must be free ---------------------------------------------
if curl -sm 2 http://127.0.0.1:9000/health >/dev/null 2>&1; then
    echo "GATE FAIL: :9000 answers - house serve is UP. Stop it first (graceful Ctrl-C in the strata screen; wait for GPU < 200 MiB), then re-launch." >&2
    exit 1
fi
USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
if [ "$USED" -gt 200 ]; then
    echo "GATE FAIL: GPU holds ${USED} MiB - CUDA teardown not finished; re-run when < 200 MiB." >&2
    exit 1
fi

mkdir -p "$TRACES" "$RECEIPT"
exec > >(tee -a "$RECEIPT/run.log") 2>&1
echo "=== calibrate start $(date -Is) | gate OK (GPU ${USED} MiB, slots=${SLOTS}) ==="

# --- 1. smoke: one prompt end-to-end before spending the window --------------
echo "--- smoke: corpus prompt 0 ---"
"$PY" "$TREE/terminal/tools/collect_profile_traces.py" "$CFG" "$TRACES" --mode routing --only 0 --max-new 250
test -s "$TRACES/c00.trace"

# --- 2. full collection (resumable; each prompt = one engine boot ~45 s) -----
echo "--- collect: full corpus ---"
"$PY" "$TREE/terminal/tools/collect_profile_traces.py" "$CFG" "$TRACES" --mode routing --max-new 250
NT="$(ls "$TRACES"/c*.trace 2>/dev/null | wc -l)"
echo "traces on disk: $NT"
if [ "$NT" -lt 45 ]; then echo "FAIL: expected 45 traces, got $NT"; exit 1; fi

# --- 3. calibrated profile: every prompt counts once -------------------------
echo "--- mix -> $PROF ---"
MIX_ARGS=""
for f in "$TRACES"/c*.trace; do MIX_ARGS="$MIX_ARGS $f:1"; done
# shellcheck disable=SC2086
"$PY" "$TREE/terminal/tools/make_profile_mix.py" $MIX_ARGS --n-layer 40 --n-expert 256 --out "$PROF"

# --- 4. coverage stats: what the calibration is worth ------------------------
echo "--- stats: neutral vs calibrated (routing mass kept in top-SLOTS ranks) ---"
"$PY" "$TREE/tools_aimd/profile_calibration_stats.py" --traces "$TRACES" \
    --n-layer 40 --n-expert 256 --slots "$SLOTS" \
    --profile "neutral=$NEUTRAL" --profile "calibrated=$PROF" \
    --json "$RECEIPT/coverage-stats.json" | tee "$RECEIPT/coverage-stats.txt"

# --- 5. repoint the arm config (neutral kept in .bak) ------------------------
if [ ! -f "$CFG.bak-neutral-profile" ]; then cp "$CFG" "$CFG.bak-neutral-profile"; fi
"$PY" - "$CFG" "$PROF" <<'EOF'
import json, sys
cfg_path, prof = sys.argv[1], sys.argv[2]
cfg = json.load(open(cfg_path, encoding="utf-8-sig"))
args = cfg["args"]
i = args.index("--expert-profile")
old = args[i + 1]
args[i + 1] = prof
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=1)
    f.write("\n")
print(f"--expert-profile: {old} -> {prof}")
EOF
echo "=== calibrate DONE $(date -Is) - arm boots with the calibrated profile on next start; house restore is a separate step ==="