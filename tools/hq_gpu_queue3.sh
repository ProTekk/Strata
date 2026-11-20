#!/bin/sh
# GPU queue 3: final correctness gates after queue 2 (parity test fixed: compress is device-src only).
cd /home/jacob/strata-clean-rebase || exit 1
O=docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs
st() { echo "$1: exit $2" >> "$O/queue3-status.txt"; }
ctest --test-dir build-tests -R 'gdn_state16_parity|kv_turbo_parity|qsa_prompt_attn_parity|qsa_merge_daily_parity|rope_parity' --output-on-failure > "$O/ctest3.log" 2>&1
st ctest3 $?
.venv/bin/python tools/hq_fp16_real.py > "$O/fp16-real.log" 2>&1
st fp16-real $?
echo QUEUE3_DONE >> "$O/queue3-status.txt"
