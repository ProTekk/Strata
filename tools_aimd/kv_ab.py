#!/usr/bin/env python3
"""Three-way KV A/B on the aimd port: turbo4 (house) vs int8 vs q4_0 (+ int8 r16k window).
2 alternating rounds, matched battery: shallow/deep PP, 60K needle recall+tg, edits tg.
All arms: build-aimd16/strata, spec4 lookup16 ramp=1 (house port), 1M max-context (boot
allocates the full KV arena -> int8@1M feasibility verified empirically by the boot itself)."""
import json, os, sys, time

TREE = "/home/jacob/strata-aimd"
R = f"{TREE}/docs/bench-results/2026-12-07-kv-three-way"
os.makedirs(R, exist_ok=True)
sys.path.insert(0, "/home/jacob/qwen4_fast/tools")
sys.path.insert(0, f"{TREE}/tools_aimd")
from pp_ab import boot, stop, FILLERS
import strata_battery as sb

EXE = f"{TREE}/build-aimd16/strata"
ENV = {"STRATA_LOOKUP_RAMP": "1"}
ARMS = {
    "turbo4":    {"kv": "turbo4", "kv-resident": "32768"},
    "int8":      {"kv": "int8", "kv-resident": "32768"},
    "q4_0":      {"kv": "q4_0", "kv-resident": "32768"},
    "int8-r16k": {"kv": "int8", "kv-resident": "16384"},
}
ORDER = {1: ["turbo4", "int8", "q4_0", "int8-r16k"],
         2: ["int8-r16k", "q4_0", "int8", "turbo4"]}


def cases(rnd):
    sb.case(f"r{rnd}-warmup", "Reply with the single word: ready", 32, "off")
    sb.case(f"r{rnd}-pp2048", sb.exact_filler(2048, FILLERS["A"]), 16, "off")
    sb.case(f"r{rnd}-pp8192", sb.exact_filler(8192, FILLERS["B"]), 16, "off")
    sb.case(f"r{rnd}-pp32768", sb.exact_filler(32768, FILLERS["D"]), 16, "off")
    sb.case(f"r{rnd}-needle60k", sb.needle_text(60000), 64, "off")
    sb.case(f"r{rnd}-large-edit", sb.LARGE_EDIT_TASK, 1536, "off")
    sb.case(f"r{rnd}-board-edit", sb.PROMPTS_BOARD[3][1], 256, "off")


if __name__ == "__main__":
    for rnd in (1, 2):
        for name in ORDER[rnd]:
            proc, log, boot_s = boot(name, EXE, dict(ARMS[name], **{"spec": "4", "lookup-max-t": "16", "conversation-cache-mib": "4096", "kv-grow": ""}), ENV, f"kv-r{rnd}")
            sb.BASE = f"http://127.0.0.1:8091"
            sb.LOG, sb.OUT, sb.JSONL = log, R, f"{R}/receipts-{name}-r{rnd}.jsonl"
            print(f"===== KV round {rnd} arm {name} {ARMS[name]} (boot {boot_s:.0f}s) =====", flush=True)
            try:
                cases(rnd)
                meta = {}
                for ln in open(log, errors="replace"):
                    if "KV streaming:" in ln and "pinned RAM" in ln:
                        meta["arena"] = ln.strip()
                    if "expert cache" in ln and "slots" in ln and "of VRAM" in ln:
                        meta["fill"] = ln.strip()
                json.dump(meta, open(f"{R}/meta-{name}-r{rnd}.json", "w"), indent=1)
                print("META:", json.dumps(meta), flush=True)
            finally:
                stop(proc)
    print("KV-AB DONE", flush=True)
