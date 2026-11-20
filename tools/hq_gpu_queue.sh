#!/bin/sh
# GPU queue for the HyperQwen ports (IQ4_XS rig). Sequential stages, each logged, continue on failure.
cd /home/jacob/strata-clean-rebase || exit 1
O=docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs
PY=.venv/bin/python
NINJA=/home/jacob/strata-tq-port/.venv/bin/ninja
st() { echo "$1: exit $2" >> "$O/queue-status.txt"; }

"$NINJA" -C build-tests -j32 > "$O/build-final.log" 2>&1
st build $?

ctest --test-dir build-tests -R 'gdn_state16_parity|kv_turbo_parity|qsa_prompt_attn_parity|qsa_merge_daily_parity|rope_parity|conversation_snapshot_test|conversation_validation_test|conversation_ckpt_race_test' --output-on-failure > "$O/ctest.log" 2>&1
st ctest $?

"$PY" tools/hq_bench.py --out "$O/ab-fp16.jsonl" --rounds 2 \
  --arm base=strata-ud-iq4_xs-abliterated-turbo4.json --arm fp16="$O/cfg-fp16.json" > "$O/ab-fp16.log" 2>&1
st ab-fp16 $?

"$PY" tools/hq_fp16_deep.py > "$O/deep.log" 2>&1
st deep $?

"$PY" tools/hq_kl_state.py make > "$O/kl.log" 2>&1 && "$PY" tools/hq_kl_state.py run >> "$O/kl.log" 2>&1 && "$PY" tools/hq_kl_state.py compare >> "$O/kl.log" 2>&1
st kl $?

"$PY" tools/hq_chunk_invariance.py > "$O/chunk.log" 2>&1
st chunk $?

"$PY" tools/hq_bench.py --out "$O/ab-vocab.jsonl" --rounds 2 \
  --arm base=strata-ud-iq4_xs-abliterated-turbo4.json --arm hq995="$O/cfg-hq995.json" --arm hq995cjk="$O/cfg-hq995cjk.json" > "$O/ab-vocab.log" 2>&1
st ab-vocab $?

echo QUEUE_DONE >> "$O/queue-status.txt"
