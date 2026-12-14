#!/bin/sh
# ora-adopt.sh — one-command bring-up for the Ora 3.5bpw arm, run by Jacob AFTER taking
# the strata house serve down (this box has no spare RAM/VRAM alongside it).
#
#   screen -S strata -p 0 -X stuff $'\003'
#   screen -dmS strata sh /home/jacob/strata-aimd/ora-adopt.sh
#
# Steps: gate on :9000 dead + GPU drained -> iq_pack the trunk40 (skips when already
# built) -> exec run-qwen4-ora-3p5.sh (the server). Idempotent: a partial pack
# (killed mid-run) is detected by its marker and rebuilt; a completed pack is skipped.
set -u
AIMD=/home/jacob/strata-aimd
PACK=/home/jacob/Strata-data/packs/qwen4-ora-3p5
TRUNK=/home/jacob/models/qwen4-ora/3.5bpw/ora-3p5-trunk40.gguf
V=/home/jacob/strata-aimd/.venv/bin/python
T=/home/jacob/strata-aimd/terminal/tools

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
  echo "[adopt] FATAL: trunk missing: $TRUNK — run qwen4_split_gguf.py on shard 1 first"
  exit 1
fi

# v6 note: the engine now carries per-role gate/up types (native_experts.txt v6), so the
# pack keeps Ora's allocation quant as-is -- no promote step.  The IQ2_S down kernel and
# the two-type multi kernel landed 12/09 for exactly this pack.
if [ -f "$PACK/.pack-incomplete" ]; then
  echo "[adopt] partial pack found — rebuilding"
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
  echo "[adopt] pack present — skipping (FORCE: rm -rf $PACK and rerun)"
fi

echo "[adopt] exec run-qwen4-ora-3p5.sh"
exec sh "$AIMD/run-qwen4-ora-3p5.sh"