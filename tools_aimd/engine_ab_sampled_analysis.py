#!/usr/bin/env python3
"""Analysis for the SAMPLED engine A/B (house sampling 1.0/0.95/20/0, thinking ON).
4 samples per tg case per arm (2 rounds x s1/s2). Sampled paths are noisy: report
mean + min/max spread, and read deltas against the spread. PP reuse-gated as before."""
import json, os, statistics as st

R = "/home/jacob/strata-aimd/docs/bench-results/2026-12-23-engine-ab-sampled-main-1223"

def load(arm, rnd):
    p = f"{R}/receipts-{arm}-r{rnd}.jsonl"
    out = {}
    if not os.path.exists(p): return out
    for line in open(p):
        line = line.strip()
        if line:
            rec = json.loads(line)
            out[rec["tag"].split("-", 1)[1]] = rec
    return out

def samples(arm, base):
    """all samples of a tg case across rounds"""
    out = []
    for rnd in (1, 2):
        for s in (1, 2):
            r = load(arm, rnd).get(f"{base}-s{s}")
            if r and r.get("tg"): out.append(r)
    return out

def mean(xs): return sum(xs) / len(xs) if xs else None

print("=== BOOT ===")
for rnd in (1, 2):
    for arm in ("old0180", "new0192"):
        p = f"{R}/boot-{arm}-r{rnd}.json"
        if os.path.exists(p):
            b = json.load(open(p))
            print(f"r{rnd} {arm}: boot={b.get('boot_s')}s slots={b.get('expert_slots')} free={b.get('free_mib')}MiB")

print("\n=== TG CASES (4 samples/arm; mean [min-max]) ===")
print(f"{'case':18s} {'old tg':>22s} {'new tg':>22s} {'Δmean%':>8s} {'old acc':>14s} {'new acc':>14s} {'old gen_n':>10s} {'new gen_n':>10s}")
for base in ("tg4096prose", "tg46080prose", "tg46080code", "tg131072prose"):
    o, n = samples("old0180", base), samples("new0192", base)
    if not o or not n:
        print(f"{base:18s} missing samples old={len(o)} new={len(n)}"); continue
    ot = [r["tg"] for r in o]; nt = [r["tg"] for r in n]
    oa = [r["draft_acc"]/r["draft_n"] for r in o if r.get("draft_n")]
    na = [r["draft_acc"]/r["draft_n"] for r in n if r.get("draft_n")]
    og = [r["gen_n"] for r in o]; ng = [r["gen_n"] for r in n]
    d = (mean(nt)/mean(ot)-1)*100
    print(f"{base:18s} {mean(ot):8.1f} [{min(ot):.0f}-{max(ot):.0f}] {mean(nt):8.1f} [{min(nt):.0f}-{max(nt):.0f}] {d:+7.1f}% "
          f"{mean(oa)*100:6.1f}% {mean(na)*100:6.1f}% {mean(og):9.0f} {mean(ng):9.0f}")
    # per-sample detail
    for r in o: print(f"   old {r['tag']:26s} tg={r['tg']:6.1f} acc={r['draft_acc']}/{r['draft_n']} gen={r['gen_n']} reason={r.get('reasoning_n')} finish={r.get('finish')}")
    for r in n: print(f"   new {r['tag']:26s} tg={r['tg']:6.1f} acc={r['draft_acc']}/{r['draft_n']} gen={r['gen_n']} reason={r.get('reasoning_n')} finish={r.get('finish')}")

print("\n=== PP CASES (reuse-gated) ===")
for c in ("pp4096", "pp32768", "pp131072"):
    for rnd in (1, 2):
        o, n = load("old0180", rnd).get(c), load("new0192", rnd).get(c)
        if not o or not n: continue
        ok = (o.get("reused") == n.get("reused") and o.get("read") == n.get("read")
              and o.get("prompt_n") == n.get("prompt_n"))
        op, np_ = o.get("pp"), n.get("pp")
        d = f"{(np_/op-1)*100:+.1f}%" if ok and op and np_ else "n/m"
        print(f"r{rnd} {c:10s} old={op} new={np_} Δ={d} (reuse match={ok})")

print("\n=== NEEDLES / ERRORS / KV ===")
for c in ("needle46080", "needle131072"):
    for rnd in (1, 2):
        o, n = load("old0180", rnd).get(c), load("new0192", rnd).get(c)
        if o and n:
            print(f"r{rnd} {c}: old ok={o.get('needle_ok')} tg={o.get('tg')} acc={o.get('draft_acc')}/{o.get('draft_n')} | "
                  f"new ok={n.get('needle_ok')} tg={n.get('tg')} acc={n.get('draft_acc')}/{n.get('draft_n')}")
errs = []
for rnd in (1, 2):
    for arm in ("old0180", "new0192"):
        for tag, r in load(arm, rnd).items():
            if r.get("error"): errs.append(f"r{rnd} {arm} {tag}: {r['error'][:80]}")
print("errors:", errs if errs else "none")
print("SAMPLED ANALYSIS DONE")
