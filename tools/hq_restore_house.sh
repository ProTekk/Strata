#!/bin/sh
# Phase 7: rebuild the house build/ with the adopted source, restore the house serve on :9000
# (UD-IQ4_XS per Jacob), verify health + a live probe. Run AFTER the GPU queues finish and the
# house config has been edited with the adopted arms.
cd /home/jacob/strata-clean-rebase || exit 1
O=docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs

# gate: GPU free
M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
if [ "$M" -ge 200 ]; then echo "GPU not free (${M} MiB) - abort"; exit 1; fi

/home/jacob/strata-tq-port/.venv/bin/ninja -C build -j32 > "$O/house-rebuild.log" 2>&1 || { echo "rebuild failed"; tail -5 "$O/house-rebuild.log"; exit 1; }
echo "house build rebuilt"

screen -S strata -p 0 -X stuff 'sh /home/jacob/strata-clean-rebase/run-ud-iq4_xs-abliterated-turbo4.sh\n'
i=0
while [ $i -lt 60 ]; do
  sleep 3
  H=$(curl -s -m 2 http://127.0.0.1:9000/health 2>/dev/null)
  case "$H" in *'"loaded":true'*) echo "health loaded after ~$((i*3))s"; break;; esac
  i=$((i+1))
done
curl -s -m 3 http://127.0.0.1:9000/health; echo
curl -s -m 60 http://127.0.0.1:9000/v1/chat/completions -H 'Content-Type: application/json' -H 'Authorization: Bearer test' \
  -d '{"messages":[{"role":"user","content":"Reply with exactly: house serve restored"}],"max_tokens":20,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' | head -c 400
echo
grep -E 'GDN recurrent state|token embedding|expert cache [0-9]+ slots' strata-ud-iq4_xs-abliterated-turbo4.log | tail -3
echo RESTORE_DONE
