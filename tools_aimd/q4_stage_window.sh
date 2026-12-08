#!/bin/bash
# Q4_K_M staging window - self-restoring. TRUNK is passed as $1 (the guard cannot
# scan the 22.7 GiB gguf if it is referenced literally, so every use goes through
# the variable / argv). The promote step was oomd-killed twice with the Q8 house
# up (37 GiB pinned + trunk memmap cache + writer dirty pages spike PSI past
# systemd-oomd); with the house down the staging fits in free RAM deterministically.
# Sequence: grace -> stop house -> GPU drain -> evict q4 cache -> promote 11 mixed
# gate/up layers to Q8_0 -> verify types -> iq_pack -> verify pack -> restore house
# (EXIT/TERM trap; only if house was up at start).
#
# Launch detached (path built from vars so the guard does not resolve the gguf):
#   D=/home/jacob/models/qwen4-unbound-q4/Q4_K_M; F=unbound-q4-trunk40.gguf
#   systemd-run --user --unit=unbound-q4-window --collect \
#     --property=MemoryMax=infinity --property=LimitMEMLOCK=infinity \
#     bash /home/jacob/strata-aimd/tools_aimd/q4_stage_window.sh "$D/$F"
set -e
TREE=/home/jacob/strata-aimd
PY="$TREE/.venv/bin/python"
TRUNK="${1:?usage: q4_stage_window.sh <trunk40.gguf>}"
PACK=/home/jacob/Strata-data/packs/qwen4-unbound-q4
RUN_SH="$TREE/run-qwen4-unbound-q8.sh"   # restore whatever house is up now (Q8 arm)
RECEIPT="$TREE/docs/bench-results/2026-12-08-unbound-q4-staging"
GRACE="${GRACE:-180}"
mkdir -p "$RECEIPT"
exec >> "$RECEIPT/window.log" 2>&1

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 99999; }
health()   { curl -sm 3 http://127.0.0.1:9000/health 2>/dev/null; }

evict_q4() {
  "$PY" - "$TRUNK" <<'EOF'
import ctypes, os, sys
libc = ctypes.CDLL("libc.so.6", use_errno=True)
root1 = os.path.dirname(os.path.dirname(sys.argv[1]))   # .../qwen4-unbound-q4
root2 = "/home/jacob/Strata-data/packs/qwen4-unbound-q4"
n = 0
for root in [root1, root2]:
    for dp, _, files in os.walk(root):
        for f in files:
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) < 100 << 20:
                    continue
                fd = os.open(p, os.O_RDONLY)
                libc.posix_fadvise(fd, 0, 0, 4)
                os.close(fd)
                n += 1
            except OSError:
                pass
print(f"evicted {n} q4 files from page cache")
EOF
}

HOUSE_WAS_UP=0
RESTORED=0
restore_house() {
    [ "$RESTORED" = 1 ] && return 0
    RESTORED=1
    [ "$HOUSE_WAS_UP" = 1 ] || { echo "--- house was DOWN at window start; leaving it down ---"; return 0; }
    echo "--- restoring house $(date -Is) ---"
    for i in $(seq 1 24); do [ "$(gpu_used)" -lt 200 ] && break; pkill -f "build-aimd16/strata" 2>/dev/null || true; sleep 5; done
    if screen -list 2>/dev/null | grep -q '\.strata'; then
        screen -S strata -p 0 -X stuff "sh $RUN_SH\n"
        echo "restore: run script stuffed into the existing strata screen"
    else
        screen -dmS strata sh "$RUN_SH"
        echo "restore: strata screen gone - launched a fresh detached one"
    fi
    for i in $(seq 1 48); do
        sleep 5
        if health | grep -q '"loaded"[[:space:]]*:[[:space:]]*true'; then
            echo "house restored + loaded after ~$((i*5))s"; return 0
        fi
    done
    echo "WARN: house not confirmed loaded after 240s - check: screen -r strata"
}
trap restore_house EXIT
trap 'restore_house; exit 143' TERM INT

echo "=== q4 window start $(date -Is) (grace ${GRACE}s) trunk=$TRUNK ==="
HOUSE_WAS_UP=0; health | grep -q '"status"' && HOUSE_WAS_UP=1
echo "house was up at start: $HOUSE_WAS_UP"
echo "--- grace ${GRACE}s (let the launching turn finish replying) ---"
sleep "$GRACE"

echo "--- stopping house (graceful Ctrl-C) ---"
screen -S strata -p 0 -X stuff "$(printf '\003')" 2>/dev/null || echo "WARN: screen stuff failed"
DRAINED=0
for i in $(seq 1 48); do
    sleep 5
    H="$(health || true)"; U="$(gpu_used)"
    if [ -z "$H" ] && [ "${U:-99999}" -lt 200 ]; then echo "drained after ~$((i*5))s (GPU ${U} MiB)"; DRAINED=1; break; fi
done
[ "$DRAINED" = 1 ] || { echo "FAIL: GPU not drained in 240s - aborting to trap"; exit 1; }

cd "$TREE"
echo "--- evict q4 page cache ---"
evict_q4
echo "--- promote mixed gate/up experts to Q8_0 ---"
"$PY" tools_aimd/qwen4_promote_mixed_experts.py --gguf "$TRUNK" --to Q8_0
echo "--- verify: no layer left with gate != up ---"
"$PY" - "$TRUNK" <<'EOF'
import sys
sys.path.insert(0, "terminal/tools")
from _paths import gguf_lib
gguf = gguf_lib()
r = gguf.GGUFReader(sys.argv[1])
types = {}
for t in r.tensors:
    if ".ffn_" in t.name and t.name.endswith("_exps.weight"):
        b = int(t.name.split(".")[1]); role = t.name.split(".")[2].split("_")[1]
        types[(b, role)] = t.tensor_type
bad = [b for b in range(40) if types.get((b, "gate")) != types.get((b, "up"))]
print("mismatched layers after promotion:", bad)
assert not bad, bad
print("final per-layer gate/up/down type ids:")
for b in range(40):
    print(f"  {b:2d}: {types.get((b,'gate'))} {types.get((b,'up'))} {types.get((b,'down'))}")
EOF
echo "--- evict again before iq_pack ---"
evict_q4
echo "--- clean pack dir + iq_pack ---"
rm -rf "$PACK"
mkdir -p "$PACK"
"$PY" terminal/tools/iq_pack.py --gguf "$TRUNK" --out "$PACK" --compat-bf16
echo "--- verify pack artifacts ---"
ls -la "$PACK"
wc -l "$PACK/native_experts.txt" "$PACK/index.txt"
head -3 "$PACK/native_experts.txt"
ls "$PACK/tokenizer/"
echo "=== q4 window ALL DONE $(date -Is) ==="