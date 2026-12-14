#!/bin/sh
# gsq-iq3xxs-adopt.sh — one-command bring-up for the GSQ-RCO IQ3_XXS arm (HUIHUI-BAKED
# build), run by Jacob AFTER taking the strata house serve down (this box has no spare
# RAM/VRAM alongside it).
#
#   screen -S strata -p 0 -X stuff $'\003'
#   screen -dmS strata sh /home/jacob/strata-aimd/gsq-iq3xxs-adopt.sh
#
# Steps: gate on :9000 dead + GPU drained -> GPU parity gate on the trunk's expert
# kernels -> iq_pack the trunk40 (skips when already built) -> exec run-qwen4-gsq-iq3xxs.sh.
# Idempotent: a partial pack (killed mid-run) is detected by its marker and rebuilt; a
# completed pack is skipped.
set -u
AIMD=/home/jacob/strata-aimd
PACK=/home/jacob/Strata-data/packs/qwen4-gsq-iq3xxs
TRUNK=/home/jacob/models/qwen4-gsq/gsq-iq3xxs-hui-trunk40.gguf
V=/home/jacob/strata-aimd/.venv/bin/python
T=/home/jacob/strata-aimd/terminal/tools
# env -u PYTHONPATH: a Hermes-shell PYTHONPATH (3.14 site-packages) shadows the venv's
# numpy and breaks the tools (seen 12/13). Jacob's screen env is clean; belt-and-braces.
X="env -u PYTHONPATH"

echo "[adopt] gate: waiting for the house serve to stop"
i=0
while curl -s -m 2 localhost:9000/health >/dev/null 2>&1; do
  i=$((i+1)); [ $i -gt 60 ] && { echo "[adopt] FATAL: :9000 still answering after 5 min — stop the house serve first"; exit 1; }
  sleep 5
done
i=0
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo 99999)" -gt 200 ]; do
  i=$((i+1)); [ $i -gt 24 ] && { echo "[adopt] FATAL: GPU still holds >200 MiB after 2 min"; exit 1; }
  sleep 5
done
echo "[adopt] gate: port down, GPU drained"

if [ ! -f "$TRUNK" ]; then
  echo "[adopt] FATAL: trunk missing: $TRUNK — run qwen4_split_gguf.py on the huihui shard first"
  exit 1
fi

# Parity gate: GPU dequant bitwise == ggml for the pack's expert kernels. The huihui
# trunk has the SAME type layout as the 12/09 alesha/ISTA trunk (IQ1_M gu + IQ2_XXS/
# IQ2_XS down layers included — only weight VALUES changed: huihui's abliteration bake
# on layers 3-31 + the MTP block), and parity passed 0-failures on 12/09; re-run anyway
# because this is a new pack. Layers 0/1/2 cover the IQ1_M + IQ2_XXS/IQ2_XS down layers;
# 13/37 are mid/late reps.
if [ ! -f "$PACK/native_experts.txt" ]; then
  echo "[adopt] parity gate (native_expert_parity, layers 0 1 2 13 37)"
  Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512 $X "$AIMD/build-aimd/native_expert_parity" "$TRUNK" 0 1 2 13 37 \
    || { echo "[adopt] PARITY FAILED"; exit 1; }
fi

# GSQ-RCO note: gate/up share one type per layer (only down differs), so the v6
# per-role pack carries the allocation as-is — no promote step.
if [ -f "$PACK/.pack-incomplete" ]; then
  echo "[adopt] partial pack found — rebuilding"
  rm -rf "$PACK"
fi
if [ ! -d "$PACK" ]; then
  mkdir -p "$PACK"
  touch "$PACK/.pack-incomplete"
  echo "[adopt] iq_pack (a few minutes; RAM is free now)"
  $X $V $T/iq_pack.py --gguf "$TRUNK" --out "$PACK" --compat-bf16 || { echo "[adopt] PACK FAILED"; exit 1; }
  rm -f "$PACK/.pack-incomplete"
  echo "[adopt] pack done: $(ls "$PACK" | tr '\n' ' ')"
else
  echo "[adopt] pack present — skipping (FORCE: rm -rf $PACK and rerun)"
fi

echo "[adopt] exec run-qwen4-gsq-iq3xxs.sh"
exec sh "$AIMD/run-qwen4-gsq-iq3xxs.sh"