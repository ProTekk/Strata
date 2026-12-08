#!/usr/bin/env python3
"""Depth-matched KV A/B at Jacob's ACTUAL workload: 17k floor + ~190k routine.
turbo4 (house) vs int8-r16k, 2 alternating rounds, pre-eviction before each boot.
pp + tg + needle recall at depth. Confirms whether the deep-PP win holds at 200k."""
import json, os, sys, time

TREE = "/home/jacob/strata-aimd"
R = f"{TREE}/docs/bench-results/2026-12-07-kv-depth"
os.makedirs(R, exist_ok=True)
sys.path.insert(0, "/home/jacob/qwen4_fast/tools")
sys.path.insert(0, f"{TREE}/tools_aimd")
from pp_ab import boot, stop, FILLERS
import strata_battery as sb

EXE = f"{TREE}/build-aimd16/strata"
ENV = {"STRATA_LOOKUP_RAMP": "1"}
ARMS = {
    "turbo4":    {"kv": "turbo4", "kv-resident": "32768"},
    "int8-r16k": {"kv": "int8", "kv-resident": "16384"},
}
ORDER = {1: ["turbo4", "int8-r16k"], 2: ["int8-r16k", "turbo4"]}


def cases(rnd):
    sb.case(f"r{rnd}-warmup", "Reply with the single word: ready", 32, "off")
    sb.case(f"r{rnd}-pp17k", sb.exact_filler(17408, FILLERS["D"]), 16, "off")
    sb.case(f"r{rnd}-needle190k", sb.needle_text(190000), 64, "off")


if __name__ == "__main__":
    for rnd in (1, 2):
        for name in ORDER[rnd]:
            proc, log, boot_s = boot(name, EXE, dict(ARMS[name], **{"spec": "4", "lookup-max-t": "16", "conversation-cache-mib": "4096", "kv-grow": ""}), ENV, f"d-r{rnd}")
            sb.BASE = "http://127.0.0.1:8091"
            sb.LOG, sb.OUT, sb.JSONL = log, R, f"{R}/receipts-{name}-r{rnd}.jsonl"
            print(f"===== DEPTH round {rnd} arm {name} (boot {boot_s:.0f}s) =====", flush=True)
            try:
                cases(rnd)
            finally:
                stop(proc)
    print("DEPTH-AB DONE", flush=True)
