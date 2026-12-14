#!/bin/sh
# selfforge-q4-adopt.sh - one-command bring-up for the SelfForge Q4 arm, run by Jacob AFTER taking
# the strata house serve down (this box has no spare RAM/VRAM alongside it).
#
#   screen -S strata -p 0 -X stuff $'\003'
#   screen -dmS strata sh /home/jacob/strata-aimd/selfforge-q4-adopt.sh
#
# Steps: gate on :9000 dead + GPU drained -> iq_pack the trunk40 (skips when already built) ->
# exec run-qwen4-selfforge-q4.sh (the server). Idempotent: a partial pack (killed mid-run) is
# detected by its .pack-incomplete marker and rebuilt; a completed pack is skipped.
#
# NOTE: no expert-promote step. SelfForge's Q4_K_M has gate==up==Q4_K on every layer (the down
# type varies Q6_K/Q4_K but that is a separate d_type field), so iq_pack's "gate != up" refusal
# never trips. The trunk40 split (qwen4_split_gguf.py) is a separate pre-step run while the serve
# is still UP (it is memmap-streaming and tolerates that); this script only packs + boots.
set -u
AIMD=/home/jacob/strata-aimd
PACK=/home/jacob/Strata-data/packs/qwen4-selfforge-q4
TRUNK=/home/jacob/models/qwen4-selfforge-q4/Q4_K_M/selfforge-q4-trunk40.gguf
V=/home/jacob/strata-aimd/.venv/bin/python
T=/home/jacob/strata-aimd/terminal/tools

echo "[adopt] gate: waiting for the house serve to stop"
i=0
while curl -s -m 2 localhost:9000/health >/dev/null 2>&1; do
  i=$((i+1)); [ $i -gt 60 ] && { echo "[adopt] FATAL: :9000 still answering after 5 min - stop the house serve first"; exit 1; }
  sleep 5
done
i=0
while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo 99999)" -gt 200 ]; do
  i=$((i+1)); [ $i -gt 24 ] && { echo "[adopt] FATAL: GPU still holds >200 MiB after 2 min"; exit 1; }
  sleep 5
done
echo "[adopt] gate: port down, GPU drained"

if [ ! -f "$TRUNK" ]; then
  echo "[adopt] FATAL: trunk40 not found at $TRUNK - run qwen4_split_gguf.py on the source GGUF first"; exit 1
fi

if [ -f "$PACK/.pack-incomplete" ]; then
  echo "[adopt] partial pack found - rebuilding"
  rm -rf "$PACK"
fi
if [ ! -d "$PACK" ]; then
  mkdir -p "$PACK"
  touch "$PACK/.pack-incomplete"
  echo "[adopt] iq_pack (a few minutes; RAM is free now)"
  "$V" "$T/iq_pack.py" --gguf "$TRUNK" --out "$PACK" --compat-bf16 || { echo "[adopt] PACK FAILED"; exit 1; }
  rm -f "$PACK/.pack-incomplete"
  echo "[adopt] pack done: $(ls "$PACK" | tr '\n' ' ')"
else
  echo "[adopt] pack present - skipping (FORCE: rm -rf $PACK and rerun)"
fi

echo "[adopt] exec run-qwen4-selfforge-q4.sh"
exec sh "$AIMD/run-qwen4-selfforge-q4.sh"