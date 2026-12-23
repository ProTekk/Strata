#!/usr/bin/env python3
"""Confirmation window: (1) fp16tc root-cause live probe on vanilla (STRATA_QSA_DEC_FP16TC=0
+ STRATA_ATTN_V3=0 -> int8 should go bit-identical), (2) VHEAD_BITPLANE=0 confirmation
round on the new 16-build (the pure-win adoption config). House restored in finally."""
import json, os, subprocess, sys, time
sys.path.insert(0, "/home/jacob/strata-aimd/tools_aimd")
import bisect_w32_driver as D
M = D.M
R = D.R
VAN = D.VAN

def probe(tag, test, env_over):
    env = dict(os.environ); env.pop("PYTHONPATH", None); env.update(env_over)
    r = subprocess.run([f"{VAN}/{test}"], capture_output=True, text=True, env=env, timeout=600)
    open(f"{R}/probe-{tag}.log", "w").write(r.stdout + r.stderr)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if "cases," in l or "FAILED" in l or "ok" in l.lower()]
    print(f"[{tag}] rc={r.returncode}", flush=True)
    for l in lines[-8:]: print("   " + l[:150], flush=True)
    return r.returncode

if __name__ == "__main__":
    t0 = time.time()
    try:
        D.house("stop")
        print("===== fp16tc confirmation =====", flush=True)
        probe("merge-fp16tc-off", "qsa_merge_daily_parity", {"STRATA_QSA_DEC_FP16TC": "0", "STRATA_ATTN_V3": "0"})
        probe("merge-fp16tc-off-v3only", "qsa_merge_daily_parity", {"STRATA_QSA_DEC_FP16TC": "0"})
        probe("cvec-fp16tc-off", "cvec_parity", {"STRATA_QSA_DEC_FP16TC": "0", "STRATA_ATTN_V3": "0"})
        print("===== VHEAD_BITPLANE=0 confirmation round =====", flush=True)
        proc, log, bs = D.boot_arm("vhead-off-confirm", D.NEW_EXE, {"STRATA_VHEAD_BITPLANE": "0"})
        try:
            jsonl = f"{R}/receipts-vhead-off-confirm.jsonl"
            M.case(log, jsonl, "vhead-off-confirm", "warmup", "Reply with the single word: ready", 64)
            M.case(log, jsonl, "vhead-off-confirm", "pp4096", M.filler(4096) + "\nReply with: OK", 64)
            for s in (1, 2):
                M.case(log, jsonl, "vhead-off-confirm", f"tg4096prose-s{s}", M.filler(4096) + M.LONGTG, 4096)
            for s in (1, 2):
                M.case(log, jsonl, "vhead-off-confirm", f"tg46080prose-s{s}", M.filler(46080) + M.LONGTG, 4096)
            for s in (1, 2):
                M.case(log, jsonl, "vhead-off-confirm", f"tg46080code-s{s}", M.filler(46080) + M.CODETG, 4096)
            M.case(log, jsonl, "vhead-off-confirm", "needle46080", M.needle(46080), 8192)
            print(f"[confirm means] {D.means(jsonl)}", flush=True)
        finally:
            M.stop(proc)
    finally:
        D.house("up")
        h = D.sh(["curl", "-s", "-m", "5", "http://127.0.0.1:9000/health"])
        print(f"[final health] {h.stdout[:200]}", flush=True)
        print(f"CONFIRM DONE in {(time.time()-t0)/60:.1f} min", flush=True)
