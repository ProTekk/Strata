#!/bin/sh
# ud-iq4xs-hui-adopt.sh — one-command bring-up for the UD-IQ4_XS (huihui-baked) arm,
# run by Jacob AFTER taking the strata house serve down (this box has no spare RAM/VRAM
# alongside it).
#
#   screen -S strata -p 0 -X stuff $'\003'
#   screen -dmS strata sh /home/jacob/strata-aimd/ud-iq4xs-hui-adopt.sh
#
# Steps: gate on :9000 dead + GPU drained -> GPU parity gate on the trunk's expert
# kernels -> iq_pack the trunk40 (skips when already built) -> exec run-qwen4-ud-iq4xs-hui.sh.
# Idempotent: a partial pack (killed mid-run) is detected by its marker and rebuilt; a
# completed pack is skipped.
set -u
AIMD=/home/jacob/strata-aimd
PACK=/home/jacob/Strata-data/packs/qwen4-ud-iq4xs-hui
TRUNK=/home/jacob/models/qwen4-ud-iq4xs-hui/ud-iq4xs-hui-trunk40.gguf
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

# Parity gate: GPU dequant bitwise == ggml for the pack's expert kernels. UD-IQ4_XS types
# are all standard (IQ4_XS gu / Q4_K down / Q5_K MTP) — long-supported, but this is a new
# pack, so gate anyway. Layers 0/13/37 mid/late reps (layer 0 carries the Q4_K down).
if [ ! -f "$PACK/native_experts.txt" ]; then
  echo "[adopt] parity gate (native_expert_parity, layers 0 13 37)"
  Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512 $X "$AIMD/build-aimd/native_expert_parity" "$TRUNK" 0 13 37 \
    || { echo "[adopt] PARITY FAILED"; exit 1; }
fi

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

echo "[adopt] exec run-qwen4-ud-iq4xs-hui.sh"
exec sh "$AIMD/run-qwen4-ud-iq4xs-hui.sh"