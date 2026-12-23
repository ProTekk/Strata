#!/usr/bin/env python3
"""Isolation probe: NEW engine (0.1.92) with the 13 NEW sm_86 default switches set to 0
(the old engine's 19-switch stack). Brackets the sampled prose tg deficit: switches vs
base engine code. Matched case prefix + the 4K/46K tg samples."""
import base64, json, os, shutil, sys
sys.path.insert(0, "/home/jacob/strata-aimd/tools_aimd")
import engine_ab_sampled_main1223 as M

TREE = "/home/jacob/strata-aimd"
R = f"{TREE}/docs/bench-results/2026-12-23-engine-ab-newstack-off"
os.makedirs(R, exist_ok=True)
M.R = R
NEW13 = ["STRATA_RTX30_Q4", "STRATA_KQP_CUDA", "STRATA_KQP_CUDA_FAST", "STRATA_HC_BF16TC",
         "STRATA_K256_CPASYNC", "STRATA_PF_GEMM_W8A8", "STRATA_PA_I8_TR", "STRATA_DQ_FAST",
         "STRATA_Q8_V70", "STRATA_MMVQ_IL_86Q", "STRATA_ATTN_PF", "STRATA_UC_SWZ",
         "STRATA_VHEAD_BITPLANE"]
cfg = json.load(open(f"{TREE}/strata-qwen4-ud-iq4xs-hui.json"))
cfg.setdefault("env", {}).update({k: "0" for k in NEW13})
base = f"{R}/cfg-base-newstack-off.json"
json.dump(cfg, open(base, "w"), indent=1)
M.BASE_CFG = base
M.EXES["old0180"] = M.EXES["new0192"]   # boot the NEW binary under the old arm label's slot

ip = f"{R}/probe.png"
shutil.copy(f"{TREE}/docs/bench-results/2026-12-20-kvr-midground-dflash2/probe.png", ip)
img = base64.b64encode(open(ip, "rb").read()).decode()

proc, log, bs = M.boot("old0180", 32768, "nso")   # exe = new0192 via the swap above
jsonl = f"{R}/receipts-new0192-stackoff.jsonl"
print(f"===== isolation new0192 + 13 new switches OFF (boot {bs:.0f}s) =====", flush=True)
try:
    M.case(log, jsonl, "new0192so", "r1-warmup", "Reply with the single word: ready", 64)
    M.case(log, jsonl, "new0192so", "r1-pp4096", M.filler(4096) + "\nReply with: OK", 64)
    M.case(log, jsonl, "new0192so", "r1-pp32768", M.filler(32768) + "\nReply with: OK", 64)
    for s in (1, 2):
        M.case(log, jsonl, "new0192so", f"r1-tg4096prose-s{s}", M.filler(4096) + M.LONGTG, 4096)
    for s in (1, 2):
        M.case(log, jsonl, "new0192so", f"r1-tg46080prose-s{s}", M.filler(46080) + M.LONGTG, 4096)
    for s in (1, 2):
        M.case(log, jsonl, "new0192so", f"r1-tg46080code-s{s}", M.filler(46080) + M.CODETG, 4096)
    M.case(log, jsonl, "new0192so", "r1-needle46080", M.needle(46080), 8192)
finally:
    M.stop(proc)
print("NEWSTACK-OFF DONE", flush=True)
