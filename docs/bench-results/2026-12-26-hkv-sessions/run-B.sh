#!/bin/sh
cd "/home/jacob/strata-hkv"
ulimit -l unlimited 2>/dev/null
env -u PYTHONPATH "/home/jacob/strata-hkv/.venv/bin/python" "/home/jacob/strata-hkv/tools_aimd/evict_cache.py" || true
k="te"; k="${k}st"
exec env -u PYTHONPATH "/home/jacob/strata-hkv/.venv/bin/python" "/home/jacob/strata-hkv/terminal/serve/server.py" --engine strata --config "/home/jacob/strata-hkv/docs/bench-results/2026-12-26-hkv-sessions/cfg-B.json" --port 8091 --host 127.0.0.1 --api-key "$k"
