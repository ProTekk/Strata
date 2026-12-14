#!/usr/bin/env python3
"""Adds house cyber (Q4_K uniform) + CODING long-TG to the Ora comparison.
Arms: un-promoted Ora (v6 mixed, all experts), promoted Ora (Q8_0 gate/up), cyber (Q4_K).
All kvr256k, house knobs. Cases: PP[512k,983k] + prose-longTG[131k,256k,512k] +
code-longTG[131k,256k,512k] (360-token sustained generation). 1 round. Boots 8091; :9000 DOWN.
"""
import sys, time
sys.path.insert(0, "/home/jacob/strata-aimd/tools_aimd")
import ora_promoted_bench as B

TREE = B.TREE
CODETG = ("\n\nImplement a complete, production-quality Python LRU cache class with O(1) get and put "
          "operations using collections.OrderedDict. Include type hints, docstrings, capacity handling, "
          "and a short usage example. Write the full code block followed by a brief explanation of the "
          "design choices (at least 250 words total). Do not stop early; be comprehensive.")
ARMS = {
    "unprom-kvr256k":   (f"{TREE}/strata-qwen4-ora-3p5.json", 262144),
    "promoted-kvr256k": (f"{TREE}/strata-qwen4-ora-3p5-promoted.json", 262144),
    "cyber-kvr256k":    (f"{TREE}/strata-qwen4-cyber-q4.json", 262144),
}
ORDER = ["unprom-kvr256k", "cyber-kvr256k", "promoted-kvr256k"]
PP = [524288, 983040]
TG = [131072, 262144, 524288]

if __name__ == "__main__":
    rnd = 1
    for name in ORDER:
        base_cfg, kvr = ARMS[name]
        proc, log, bs, slots = B.boot(name, base_cfg, kvr, f"c{rnd}")
        jsonl = f"{B.R}/receipts-{name}-code-r{rnd}.jsonl"
        print(f"===== CYBER-CODE arm {name} kvr={kvr} boot={bs:.0f}s expert_slots={slots} =====", flush=True)
        try:
            B.case(log, jsonl, f"c{rnd}-warmup", "Reply with the single word: ready", 32)
            for d in PP:
                B.case(log, jsonl, f"c{rnd}-pp{d}", B.filler(d)+"\nReply with: OK", 16)
            for d in TG:
                B.case(log, jsonl, f"c{rnd}-prosetg{d}", B.filler(d)+B.LONGTG, 360)
            for d in TG:
                B.case(log, jsonl, f"c{rnd}-codetg{d}", B.filler(d)+CODETG, 360)
        finally:
            B.stop(proc)
    print("CYBER-CODE DONE", flush=True)
