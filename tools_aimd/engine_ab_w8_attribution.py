#!/usr/bin/env python3
"""Attribution probe: OLD engine (0.1.80) at --lookup-max-t 8 — the new engine's clamped
window size. If old-at-8 lands at new-at-8's sampled tg, the dflash2 window clamp explains
the sampled prose deficit. Same case sequence as the sampled battery's round 1."""
import base64, json, os, sys
sys.path.insert(0, "/home/jacob/strata-aimd/tools_aimd")
import engine_ab_sampled_main1223 as M

TREE = "/home/jacob/strata-aimd"
R = f"{TREE}/docs/bench-results/2026-12-23-engine-ab-w8-attribution"
os.makedirs(R, exist_ok=True)
M.R = R
# pre-baked base cfg: house knobs with lookup-max-t 8 (boot overrides exe/kvr/cache/name/log)
cfg = json.load(open(f"{TREE}/strata-qwen4-ud-iq4xs-hui.json"))
a = cfg["args"]
a[a.index("--lookup-max-t") + 1] = "8"
base = f"{R}/cfg-base-w8.json"
json.dump(cfg, open(base, "w"), indent=1)
M.BASE_CFG = base

import shutil
ip = f"{R}/probe.png"
shutil.copy(f"{TREE}/docs/bench-results/2026-12-20-kvr-midground-dflash2/probe.png", ip)
img = base64.b64encode(open(ip, "rb").read()).decode()

proc, log, bs = M.boot("old0180", 32768, "w8")
jsonl = f"{R}/receipts-old0180-w8.jsonl"
print(f"===== attribution arm old0180 lookup-max-t=8 (boot {bs:.0f}s) =====", flush=True)
try:
    M.cases(log, jsonl, "old0180", 1, img)
finally:
    M.stop(proc)
print("W8-ATTRIBUTION DONE", flush=True)
