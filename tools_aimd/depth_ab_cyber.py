#!/usr/bin/env python3
"""Depth-matched KV A/B on the CURRENT cyber head: int8-r16k vs int8-r32k.

Same workload as depth_ab.py (Jacob's real regime: 17k floor + ~190k routine), but based on
the cyber config (strata-qwen4-cyber-q4.json) so it inherits the updated Q8_0 MTP head
(unbound-rt-q8) + cyber trunk, instead of last night's orca/Q4_0 base. The single variable
is --kv-resident (16384 vs 32768): does the wider drafter window recover deep tg at 190k?

House must be DOWN (a second 1M engine won't share the 24 GiB card). Boots on :8091.
Receipts -> docs/bench-results/2026-12-08-kv-depth-cyber/.
"""
import json, os, sys
TREE = "/home/jacob/strata-aimd"
R = f"{TREE}/docs/bench-results/2026-12-08-kv-depth-cyber"
os.makedirs(R, exist_ok=True)
sys.path.insert(0, "/home/jacob/qwen4_fast/tools")
sys.path.insert(0, f"{TREE}/tools_aimd")
import pp_ab
from pp_ab import boot, stop, FILLERS
import strata_battery as sb

# Repoint the bench base at the cyber house config (updated Q8_0 head + cyber trunk).
pp_ab.HOUSE_CFG = f"{TREE}/strata-qwen4-cyber-q4.json"
pp_ab.R = R

EXE = f"{TREE}/build-aimd16/strata"
ENV = {"STRATA_LOOKUP_RAMP": "1"}
# The ONLY difference between arms is the resident KV window.
ARMS = {
    "int8-r16k": {"kv": "int8", "kv-resident": "16384"},
    "int8-r32k": {"kv": "int8", "kv-resident": "32768"},
}
ORDER = {1: ["int8-r16k", "int8-r32k"], 2: ["int8-r32k", "int8-r16k"]}


def cases(rnd):
    sb.case(f"r{rnd}-warmup", "Reply with the single word: ready", 32, "off")
    sb.case(f"r{rnd}-pp17k", sb.exact_filler(17408, FILLERS["D"]), 16, "off")
    sb.case(f"r{rnd}-needle190k", sb.needle_text(190000), 64, "off")


if __name__ == "__main__":
    for rnd in (1, 2):
        for name in ORDER[rnd]:
            proc, log, boot_s = boot(name, EXE, dict(ARMS[name], **{
                "spec": "4", "lookup-max-t": "16",
                "conversation-cache-mib": "4096", "kv-grow": ""}), ENV, f"c-r{rnd}")
            sb.BASE = "http://127.0.0.1:8091"
            sb.LOG, sb.OUT, sb.JSONL = log, R, f"{R}/receipts-{name}-r{rnd}.jsonl"
            print(f"===== CYBER-DEPTH round {rnd} arm {name} (boot {boot_s:.0f}s) =====", flush=True)
            try:
                cases(rnd)
            finally:
                stop(proc)
    print("CYBER-DEPTH-AB DONE", flush=True)
