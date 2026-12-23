#!/usr/bin/env python3
"""Analysis for the engine A/B (old0180 vs new0192, main-1223 rebase).
Receipt-JSONL vs receipt-JSONL only. PP compared only at matched reused/read."""
import json, os, sys, difflib

R = "/home/jacob/strata-aimd/docs/bench-results/2026-12-23-engine-ab-main-1223"

def load(arm, rnd):
    p = f"{R}/receipts-{arm}-r{rnd}.jsonl"
    out = {}
    if not os.path.exists(p): return out
    for line in open(p):
        line = line.strip()
        if not line: continue
        rec = json.loads(line)
        out[rec["tag"].split("-", 1)[1]] = rec
    return out

def boot(arm, rnd):
    p = f"{R}/boot-{arm}-r{rnd}.json"
    return json.load(open(p)) if os.path.exists(p) else {}

def acc(rec):
    n, a = rec.get("draft_n", 0), rec.get("draft_acc", 0)
    return a / n if n else None

def corr_tg(rec):
    # skill's acceptance correction: tg * (predicted - accepted) / predicted
    n, a = rec.get("draft_n", 0), rec.get("draft_acc", 0)
    return rec.get("tg") * (n - a) / n if n and rec.get("tg") else None

print("=== BOOT ===")
for rnd in (1, 2):
    for arm in ("old0180", "new0192"):
        b = boot(arm, rnd)
        if b: print(f"r{rnd} {arm}: boot={b.get('boot_s')}s slots={b.get('expert_slots')} gib={b.get('expert_gib')} free={b.get('free_mib')}MiB")

print("\n=== PER-CASE (r1 / r2) ===")
hdr = f"{'case':18s} {'old tg':>14s} {'new tg':>14s} {'tg Δ%':>12s} {'old acc':>12s} {'new acc':>12s} {'old pp':>14s} {'new pp':>14s} {'pp Δ%':>12s}"
print(hdr)
cases = ["warmup", "pp4096", "pp32768", "tg4096prose", "tg46080prose", "tg46080code",
         "needle46080", "pp131072", "tg131072prose", "needle131072", "image"]
summary = {}
for c in cases:
    row = []
    for rnd in (1, 2):
        o, n = load("old0180", rnd).get(c), load("new0192", rnd).get(c)
        if not o or not n:
            row.append(None); continue
        ot, nt = o.get("tg"), n.get("tg")
        dt = f"{(nt/ot-1)*100:+.1f}" if ot and nt else "-"
        oa, na = acc(o), acc(n)
        # PP comparable only at matched reuse
        pp_ok = (o.get("reused") == n.get("reused") and o.get("read") == n.get("read")
                 and o.get("prompt_n") == n.get("prompt_n"))
        op, np_ = o.get("pp"), n.get("pp")
        dp = f"{(np_/op-1)*100:+.1f}" if pp_ok and op and np_ else ("n/m" if op and np_ else "-")
        row.append(dict(ot=ot, nt=nt, dt=dt, oa=oa, na=na, op=op, np=np_, dp=dp, pp_ok=pp_ok,
                        on=o.get("needle_ok"), nn=n.get("needle_ok"),
                        okv=o.get("kv_hit_pct"), nkv=n.get("kv_hit_pct"),
                        oerr=o.get("error",""), nerr=n.get("error","")))
    summary[c] = row
    def fmt(v, key, pct=False):
        if v is None: return "-"
        x = v.get(key)
        if x is None: return "-"
        return f"{x*100:.0f}%" if pct else f"{x:.1f}"
    r1, r2 = row
    def pair(key, pct=False):
        a = fmt(r1, key, pct) if r1 else "-"; b = fmt(r2, key, pct) if r2 else "-"
        return f"{a}/{b}"
    dt = f"{r1['dt']}/{r2['dt']}" if r1 and r2 else "-"
    dp = f"{r1['dp']}/{r2['dp']}" if r1 and r2 else "-"
    print(f"{c:18s} {pair('ot'):>14s} {pair('nt'):>14s} {dt:>12s} {pair('oa',True):>12s} {pair('na',True):>12s} {pair('op'):>14s} {pair('np'):>14s} {dp:>12s}")

print("\n=== ACCEPTANCE-CORRECTED TG (tg * (n-acc)/n) ===")
for c in ["tg4096prose", "tg46080prose", "tg46080code", "tg131072prose"]:
    vals = []
    for rnd in (1, 2):
        o, n = load("old0180", rnd).get(c), load("new0192", rnd).get(c)
        if o and n:
            oc, nc = corr_tg(o), corr_tg(n)
            d = f"{(nc/oc-1)*100:+.1f}%" if oc and nc else "-"
            vals.append(f"r{rnd}: {oc:.1f}->{nc:.1f} ({d})")
    print(f"{c:18s} " + "  ".join(vals))

print("\n=== KV HIT / NEEDLES / ERRORS ===")
for c in cases:
    for rnd in (1, 2):
        o, n = load("old0180", rnd).get(c), load("new0192", rnd).get(c)
        if not o or not n: continue
        notes = []
        if o.get("kv_hit_pct") is not None and n.get("kv_hit_pct") is not None:
            if abs(o["kv_hit_pct"] - n["kv_hit_pct"]) > 1.0:
                notes.append(f"kv {o['kv_hit_pct']}->{n['kv_hit_pct']}")
        if "needle" in c and (o.get("needle_ok") is not True or n.get("needle_ok") is not True):
            notes.append(f"NEEDLE old={o.get('needle_ok')} new={n.get('needle_ok')}")
        if o.get("error") or n.get("error"):
            notes.append(f"ERR old={o.get('error','')[:40]} new={n.get('error','')[:40]}")
        if notes: print(f"r{rnd} {c}: " + "; ".join(notes))

print("\n=== GREEDY TEXT DIVERGENCE (temp 0, same prompts) ===")
for c in ["tg4096prose", "tg46080prose", "tg46080code", "needle46080", "needle131072"]:
    for rnd in (1, 2):
        fo, fn = f"{R}/content-old0180-r{rnd}-{c}.txt", f"{R}/content-new0192-r{rnd}-{c}.txt"
        if not (os.path.exists(fo) and os.path.exists(fn)): continue
        a, b = open(fo).read(), open(fn).read()
        if a == b:
            print(f"r{rnd} {c}: IDENTICAL ({len(a)} chars)")
        else:
            sm = difflib.SequenceMatcher(None, a, b)
            first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            print(f"r{rnd} {c}: DIVERGE ratio={sm.ratio():.3f} lens {len(a)}/{len(b)} first_diff@{first}")
            print(f"   old: ...{a[max(0,first-40):first+60]!r}")
            print(f"   new: ...{b[max(0,first-40):first+60]!r}")

print("\n=== ROUND MEANS (tg cases, both rounds) ===")
for c in ["tg4096prose", "tg46080prose", "tg46080code"]:
    om, nm = [], []
    for rnd in (1, 2):
        o, n = load("old0180", rnd).get(c), load("new0192", rnd).get(c)
        if o and o.get("tg"): om.append(o["tg"])
        if n and n.get("tg"): nm.append(n["tg"])
    if om and nm:
        omean, nmean = sum(om)/len(om), sum(nm)/len(nm)
        print(f"{c:18s} old={omean:.1f} new={nmean:.1f} Δ={(nmean/omean-1)*100:+.1f}%")
print("ANALYSIS DONE")
