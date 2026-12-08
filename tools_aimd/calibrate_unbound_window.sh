#!/bin/bash
# tools_aimd/calibrate_unbound_window.sh - the FULL unattended GPU window for
# calibrating the Unbound Q8_0 arm's expert profile. One detached unit does:
#   grace sleep -> stop house serve -> wait GPU drain -> collect 45 routing
#   traces -> mix calibrated 40x256 profile -> coverage stats -> repoint arm
#   config -> verification boot on 8091 (fill/hit-rate receipt) -> restore house.
# The house is restored by an EXIT trap even on any failure path; it is only
# restarted if it was answering when the window started (state preserved).
#
# Launch (from a turn that has already replied - the grace sleep is the buffer):
#   systemd-run --user --unit=unbound-q8-window --collect \
#     --property=MemoryMax=infinity --property=LimitMEMLOCK=infinity \
#     bash /home/jacob/strata-aimd/tools_aimd/calibrate_unbound_window.sh
set -uo pipefail

TREE=/home/jacob/strata-aimd
PY="$TREE/.venv/bin/python"
CFG="$TREE/strata-qwen4-unbound-q8.json"
ARM_LOG="$TREE/strata-qwen4-unbound-q8.log"
RUN_SH="$TREE/run-qwen4-orca-1m-int8.sh"
RECEIPT="$TREE/docs/bench-results/2026-12-08-unbound-q8-profile-calibration"
GRACE="${GRACE:-90}"
mkdir -p "$RECEIPT"
exec >> "$RECEIPT/window.log" 2>&1

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 99999; }
health()   { curl -sm 3 http://127.0.0.1:9000/health 2>/dev/null; }

HOUSE_WAS_UP=0
wait_drain() { # port silent AND GPU < 200 MiB (the port frees before CUDA teardown)
    for i in $(seq 1 48); do
        sleep 5
        H="$(health)"; U="$(gpu_used)"
        if [ -z "$H" ] && [ "${U:-99999}" -lt 200 ]; then echo "drained after ~$((i*5))s (GPU ${U} MiB)"; return 0; fi
    done
    echo "WARN: not drained after 240s (health='$(health)' GPU=$(gpu_used) MiB)"; return 1
}

RESTORED=0
restore_house() {
    [ "$RESTORED" = 1 ] && return 0
    RESTORED=1
    [ "$HOUSE_WAS_UP" = 1 ] || { echo "--- house was DOWN at window start; leaving it down ---"; return 0; }
    echo "--- restoring house $(date -Is) ---"
    # let any window-spawned engine tear down before house boots (OOM-storm rule);
    # at this point in the window the only strata engines are leftovers, so a
    # bare pattern is safe - kill them rather than boot house onto a held GPU.
    for i in $(seq 1 24); do
        [ "$(gpu_used)" -lt 200 ] && break
        pkill -f "build-aimd16/strata" 2>/dev/null || true
        sleep 5
    done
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
# a stopped unit (systemctl --user stop) must not leave the house down: the EXIT
# trap alone does not fire on SIGTERM/SIGINT without an explicit handler.
trap 'restore_house; exit 143' TERM INT

echo "=== window start $(date -Is) (grace ${GRACE}s) ==="
HOUSE_WAS_UP=0; health | grep -q '"status"' && HOUSE_WAS_UP=1
echo "house was up at start: $HOUSE_WAS_UP"
echo "--- grace ${GRACE}s (let the launching turn finish replying) ---"
sleep "$GRACE"

echo "--- stopping house (graceful Ctrl-C) ---"
screen -S strata -p 0 -X stuff $'\003' 2>/dev/null || echo "WARN: screen stuff failed (session gone?)"
wait_drain || { echo "FAIL: GPU not drained - aborting to trap"; exit 1; }

echo "--- calibration workhorse ---"
bash "$TREE/tools_aimd/calibrate_unbound_profile.sh"
RC=$?
echo "workhorse rc=$RC"

if [ "$RC" = 0 ]; then
    echo "--- verification boot: arm on 8091 with the calibrated profile ---"
    "$PY" "$TREE/tools_aimd/evict_cache.py" || true
    ( cd "$TREE" && "$PY" "$TREE/terminal/serve/server.py" --engine strata --config "$CFG" \
        --port 8091 --host 127.0.0.1 --api-key test >> "$RECEIPT/verify-server.log" 2>&1 & echo $! > "$RECEIPT/verify-server.pid" )
    SRV="$(cat "$RECEIPT/verify-server.pid" 2>/dev/null || echo)"
    LOADED=0
    for i in $(seq 1 48); do
        sleep 5
        if curl -sm 3 http://127.0.0.1:8091/health 2>/dev/null | grep -q '"loaded"[[:space:]]*:[[:space:]]*true'; then LOADED=1; echo "arm loaded after ~$((i*5))s"; break; fi
    done
    if [ "$LOADED" = 1 ]; then
        curl -sm 300 http://127.0.0.1:8091/v1/chat/completions -H 'Content-Type: application/json' \
            -H 'Authorization: Bearer test' -d '{"model":"qwen4-unbound-q8","messages":[{"role":"user","content":"Reply with exactly one sentence: what does an expert-cache profile decide?"}],"max_tokens":16384,"temperature":0}' \
            | head -c 800 > "$RECEIPT/verify-probe.txt" 2>&1
        echo "--- probe reply recorded; receipt lines: ---"
        grep -aE "expert cache|slots|hit|drafts accepted|fill" "$ARM_LOG" 2>/dev/null | tail -25 > "$RECEIPT/verify-boot.txt" || true
        cat "$RECEIPT/verify-boot.txt"
    else
        echo "WARN: arm did not load on 8091 in 240s - skipping probe (server log: $RECEIPT/verify-server.log)"
    fi
    [ -n "$SRV" ] && kill "$SRV" 2>/dev/null
    for i in $(seq 1 24); do
        sleep 5
        # only the verification engine exists during the window - a bare pattern is safe here
        [ "$(gpu_used)" -lt 200 ] && break
        pkill -f "build-aimd16/strata" 2>/dev/null || true
    done
    pkill -f "server.py.*strata-qwen4-unbound-q8" 2>/dev/null || true
    echo "--- verification engine stopped (GPU $(gpu_used) MiB) ---"
fi

echo "=== window end $(date -Is) rc=$RC (trap restores house) ==="
exit "$RC"