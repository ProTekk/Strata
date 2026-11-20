#!/usr/bin/env python3
"""Phase 3: GDN state chunk-boundary invariance (the mamba-align bug classes, ported as tests).

HyperQwen's mamba-chunked-prefill-align fixed (a) copying the wrong state column when a chunk
crosses a mamba block boundary and (b) unmasked partial-chunk garbage -> exp(NaN). Strata keeps
ONE live state row per layer in the session arena (no state columns/snapshots), so class (a) is
absent by construction; class (b) and the carry itself are tested end-to-end here:

The SAME deterministic ~100K-token prompt is prefilled at --prefill 4096 and --prefill 16384
(7 vs 25 chunk boundaries) with STRATA_STATE_HASH_GDN=1, gen 1. The per-layer GDN state hashes
the prompt path leaves must be IDENTICAL for the fp32 arm (exact carry, no partial-chunk
garbage). The fp16 arm rounds at each chunk boundary, so its hashes may differ between chunk
sizes - reported, not failed (the fp16 quality gate is the KL panel + needle, not this).
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hq_bench as H

R = Path("/home/jacob/strata-clean-rebase")
OUT = R / "docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs"
BASE = R / "strata-ud-iq4_xs-abliterated-turbo4.json"


def arm_cfg(name, prefill, fp16):
    cfg = json.loads(BASE.read_text())
    cfg["exe"] = str(R / "build-tests" / "strata")
    args = list(cfg["args"])
    i = args.index("--prefill")
    args[i + 1] = str(prefill)
    if fp16:
        args.append("--gdn-state-fp16")
    cfg["args"] = args
    env = dict(cfg.get("env") or {})
    env["STRATA_STATE_HASH_GDN"] = "1"
    cfg["env"] = env
    p = OUT / f"cfg-chunk-{name}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def hashes(log):
    txt = Path(log).read_text(errors="replace")
    m = re.findall(r"GDN_HASH ([0-9a-f ]+)", txt)
    return m[-1].split() if m else []


def run_arm(name, prefill, fp16):
    cfg = arm_cfg(name, prefill, fp16)
    proc, bt, log = H.boot(name, cfg, OUT)
    try:
        content = H.prompt("station", 100000)
        rec, ttft, text, wall = H.stream(H.req(content, 1))
        hs = hashes(log)
        print(f"{name}: boot {bt:.0f}s, prompt_n {rec.get('prompt_n')}, {len(hs)} layer hashes", flush=True)
        return hs
    finally:
        H.stop(proc)


def main():
    results = {}
    for fp16 in (False, True):
        tag = "fp16" if fp16 else "fp32"
        a = run_arm(f"{tag}-4096", 4096, fp16)
        b = run_arm(f"{tag}-16384", 16384, fp16)
        if not a or not b or len(a) != len(b):
            print(f"{tag}: MISSING HASHES ({len(a)} vs {len(b)})", flush=True)
            results[tag] = "missing"
            continue
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        print(f"{tag}: {len(diff)}/{len(a)} layers differ between chunk 4096 and 16384: {diff}", flush=True)
        results[tag] = {"layers": len(a), "differ": diff}
    (OUT / "chunk_invariance.json").write_text(json.dumps(results, indent=1))
    ok = results.get("fp32", {}).get("differ") == []
    print("CHUNK_INVARIANCE:", "PASS (fp32 exact)" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
