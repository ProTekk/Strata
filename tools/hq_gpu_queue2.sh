#!/bin/sh
# GPU queue 2: fp16-state stages rerun with the CORRECT binary (build-tests/strata on both arms),
# plus the parity + conversation test gates. Runs after hq-gpu (queue 1) completes.
cd /home/jacob/strata-clean-rebase || exit 1
O=docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs
PY=.venv/bin/python
st() { echo "$1: exit $2" >> "$O/queue2-status.txt"; }

ctest --test-dir build-tests -R 'gdn_state16_parity|conversation_snapshot_test|conversation_validation_test|conversation_ckpt_race_test|conversation_copy_streams_test' --output-on-failure > "$O/ctest2.log" 2>&1
st ctest2 $?

"$PY" tools/hq_bench.py --out "$O/ab-fp16b.jsonl" --rounds 2 \
  --arm base="$O/cfg-base-tests.json" --arm fp16="$O/cfg-fp16.json" > "$O/ab-fp16b.log" 2>&1
st ab-fp16 $?

"$PY" tools/hq_fp16_deep.py > "$O/deep.log" 2>&1
st deep $?

"$PY" tools/hq_kl_state.py run >> "$O/kl.log" 2>&1 && "$PY" tools/hq_kl_state.py compare >> "$O/kl.log" 2>&1
st kl $?

"$PY" tools/hq_chunk_needle.py > "$O/chunk-needle.log" 2>&1
st chunk-needle $?

"$PY" tools/hq_kl_chunk.py make > "$O/kl-chunk.log" 2>&1 && "$PY" tools/hq_kl_chunk.py run >> "$O/kl-chunk.log" 2>&1 && "$PY" tools/hq_kl_chunk.py compare >> "$O/kl-chunk.log" 2>&1
st kl-chunk $?

"$PY" tools/hq_chunk_invariance.py > "$O/chunk.log" 2>&1
st chunk $?

echo QUEUE2_DONE >> "$O/queue2-status.txt"
