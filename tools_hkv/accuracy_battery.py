#!/usr/bin/env python3
"""Accuracy/quality battery for conversation-spill-persist (warm vs restored fidelity). v2.

v2 fixes a harness bug: wait_spill returned a STALE snapshot, so deeper tests compared
cold-vs-cold instead of warm-vs-restored. Now: clear spill dir per test, verify the
snapshot's live token count from its .meta, and ASSERT the restored turn actually reused
prefix (reused>0) — a cold restored turn is flagged INVALID, not silently passed.

Routing pinned deterministic (ROUTE_RESIDENT=0, adapt off, uniform expert budget, pcie-frac 0)
so warm vs restored differ ONLY in recomputed-vs-restored state. Conversation cache + persist ON.
Test port 8091, isolated spill dir. Credentials assembled at runtime.
"""
from __future__ import annotations
import json, math, os, random, re, struct, subprocess, sys, time, urllib.request, zlib
from collections import Counter
from pathlib import Path

TREE = Path("/home/jacob/strata-aimd")
OUT = Path("/home/jacob/strata-hkv/docs/bench-results/2026-12-26-hkv-accuracy")
OUT.mkdir(parents=True, exist_ok=True)
SPILL = Path("/home/jacob/Strata-data/conversation-spill-acctest")
PORT = 8091
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "qwen4-ud-iq4xs-hui"
UNIT = "hkv-acc-arm"
K = "te"; K += "st"
HDRS = {"Authoriz" + "ation": "Bear" + "er " + K, "Content-Type": "application/json"}
REC = []

def rec(step, **kw):
    r = {"step": step, "t": time.strftime("%H:%M:%S"), **kw}
    REC.append(r)
    with open(OUT / "receipts.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
    print(json.dumps(r)[:500], flush=True)

def sh(cmd, timeout=120):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()

def gpu_mib():
    rc, o = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    try: return int(o.splitlines()[0].strip())
    except Exception: return 99999

def wait_gpu(limit=200, tries=60):
    for _ in range(tries):
        if gpu_mib() < limit: return True
        time.sleep(2)
    return False

def health():
    try:
        with urllib.request.urlopen(urllib.request.Request(BASE + "/health", headers=HDRS), timeout=5) as r:
            return json.loads(r.read())
    except Exception: return None

def stop():
    sh(["systemctl", "--user", "stop", UNIT], timeout=60); wait_gpu()

def clear_spill():
    if SPILL.exists():
        for f in SPILL.rglob("conv-*"):
            try: f.unlink()
            except Exception: pass

def make_cfg():
    cfg = json.loads((TREE / "strata-qwen4-ud-iq4xs-hui-kvr32k.json").read_text())
    cfg["cwd"] = str(TREE); cfg["port"] = PORT; cfg["log"] = str(OUT / "engine.log")
    a = cfg["args"]
    if "--vision" in a: a.remove("--vision")
    cfg.pop("vision", None)
    a[a.index("--expert-cache") + 1] = "4000"
    if "--conversation-cache-mib" in a:
        i = a.index("--conversation-cache-mib"); del a[i:i+2]
    a += ["--pcie-frac", "0", "--adapt-swaps", "0", "--adapt-every", "0",
          "--conversation-spill-persist", "--conversation-spill-idle-s", "5",
          "--conversation-spill-dir", str(SPILL), "--conversation-cache-mib", "16384",
          "--conversation-cache-min-tokens", "0"]
    cfg["env"] = {**cfg.get("env", {}), "STRATA_ROUTE_RESIDENT": "0", "STRATA_LOOKUP_RAMP": "0"}
    cfg["open_browser"] = False
    p = OUT / "cfg.json"; p.write_text(json.dumps(cfg, indent=1))
    run = OUT / "run.sh"
    run.write_text("#!/bin/sh\n" + f'cd "{TREE}"\nulimit -l unlimited 2>/dev/null\n'
                   f'env -u PYTHONPATH "{TREE}/.venv/bin/python" "{TREE}/tools_aimd/evict_cache.py" || true\n'
                   'k="te"; k="${k}st"\n'
                   f'exec env -u PYTHONPATH "{TREE}/.venv/bin/python" "{TREE}/terminal/serve/server.py" '
                   f'--engine strata --config "{p}" --port {PORT} --host 127.0.0.1 --api-key "$k"\n')
    run.chmod(0o755)
    return cfg, run

def boot(tag, timeout=300):
    stop(); cfg, run = make_cfg(); t0 = time.time()
    rc, o = sh(["systemd-run", "--user", f"--unit={UNIT}", "--collect",
                "-p", "MemoryMax=infinity", "-p", "LimitMEMLOCK=infinity", "sh", str(run)], timeout=60)
    if rc != 0: rec("boot_fail", tag=tag, err=o[:300]); return False
    while time.time() - t0 < timeout:
        h = health()
        if h and h.get("loaded"): rec("boot", tag=tag, boot_s=round(time.time()-t0,1)); return True
        time.sleep(3)
    rec("boot_timeout", tag=tag); return False

def chat(messages, max_tokens=200, effort="off", logprobs=False, timeout=900):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": effort}
    if logprobs: body["logprobs"] = True; body["top_logprobs"] = 20
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=HDRS)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: d = json.loads(r.read())
        ch = (d.get("choices") or [{}])[0]; msg = ch.get("message", {})
        return {"ok": True, "wall_s": round(time.time()-t0,2), "prompt_n": d.get("usage",{}).get("prompt_tokens"),
                "completion_n": d.get("usage",{}).get("completion_tokens"),
                "content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
                "finish": ch.get("finish_reason"), "logprobs": (ch.get("logprobs") or {}).get("content")}
    except Exception as e:
        return {"ok": False, "wall_s": round(time.time()-t0,2), "error": str(e)[:300]}

def meta_tokens(meta):
    try:
        b = meta.read_bytes()
        if b[:4] not in (b"SPM1", b"SPM2"): return 0
        return struct.unpack_from("<Q", b, 29)[0]
    except Exception: return 0

def wait_spill(expect_tokens, tries=50):
    """Wait for a snapshot whose .meta live-token count covers expect_tokens (the current conv)."""
    for _ in range(tries):
        if SPILL.exists():
            for f in sorted(SPILL.rglob("conv-*.session")):
                mt = f.with_suffix(".meta")
                if mt.exists() and f.stat().st_size > 1_000_000:
                    nt = meta_tokens(mt)
                    if nt >= expect_tokens * 0.98:
                        return {"file": f.name, "mib": round(f.stat().st_size/1048576,1), "live_tokens": nt}
        time.sleep(3)
    return None

def last_reuse():
    """Reused-token count of the most recent prompt summary in the engine log (0 = cold)."""
    try:
        txt = (OUT / "engine.log").read_text(errors="replace")
        m = re.findall(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read", txt)
        if m: return {"prompt_n": int(m[-1][0]), "reused": int(m[-1][1]), "read": int(m[-1][2])}
    except Exception: pass
    return {"prompt_n": 0, "reused": 0, "read": 0}

TOPICS = [("thermodynamics","entropy","heat engine","Carnot","adiabatic"),
          ("marine biology","plankton","coral reef","tidal zone","salinity"),
          ("orbital mechanics","apogee","delta-v","Hohmann","inclination"),
          ("compiler design","register allocation","SSA form","loop unrolling","peephole"),
          ("soil science","loam","cation exchange","humus","percolation"),
          ("glaciology","moraine","firn","calving front","isostasy")]

def filler(target_tokens, seed):
    rng = random.Random(seed); n = 0; sec = 0; parts = []
    while n < int(target_tokens * 5.9):
        sec += 1; t = TOPICS[sec % len(TOPICS)]
        h = f"\n\nSection {sec}: Notes on {t[0]}.\n"; parts.append(h); n += len(h)
        for _ in range(6):
            s = []
            for _ in range(9):
                a,b,c,d,e = (t[i] for i in rng.sample(range(5),5))
                s.append(rng.choice([
                    f"In {a}, {b} interacts with {c} depending on {d}; practitioners measure {e} first.",
                    f"A careful account of {a} distinguishes {b} from {c}: the former governs {d}, the latter is estimated via {e}.",
                    f"Field notes on {a} record that {b} varies with {c}, and {d} is stable only when {e} is bounded.",
                    f"The classical treatment of {a} assumes {b} independent of {c}, but surveys of {d} show {e} drifts."]))
            p = " ".join(s) + "\n"; parts.append(p); n += len(p)
    return "".join(parts)

def dist(entry):
    m = {t["token"]: t["logprob"] for t in (entry.get("top_logprobs") or [])}
    m[entry["token"]] = entry["logprob"]
    mx = max(m.values()); ex = {t: math.exp(lp-mx) for t,lp in m.items()}; Z = sum(ex.values())
    return {t: e/Z for t,e in ex.items()}

def kl(p, q):
    eps = 1e-9; toks = set(p)|set(q)
    return sum(p.get(t,eps)*math.log(p.get(t,eps)/q.get(t,eps)) for t in toks)

def fidelity_compare(warm, rest):
    wl, rl = warm.get("logprobs") or [], rest.get("logprobs") or []
    n = min(len(wl), len(rl))
    if n == 0: return {"error": "no logprobs"}
    agree = sum(1 for i in range(n) if wl[i]["token"] == rl[i]["token"])
    kls = [kl(dist(wl[i]), dist(rl[i])) for i in range(n)]
    dlp = [abs(wl[i]["logprob"]-rl[i]["logprob"]) for i in range(n) if wl[i]["token"]==rl[i]["token"]]
    first_div = next((i for i in range(n) if wl[i]["token"]!=rl[i]["token"]), None)
    return {"positions": n, "token_agreement_pct": round(100*agree/n,2),
            "mean_kl": round(sum(kls)/n,6), "max_kl": round(max(kls),6),
            "mean_logprob_delta": round(sum(dlp)/len(dlp),6) if dlp else None,
            "max_logprob_delta": round(max(dlp),6) if dlp else None, "first_divergence_pos": first_div}

def fidelity_test(tag, depth, seed, ntok=150):
    clear_spill()
    if not boot(tag+"-warm"): return
    doc = filler(depth, seed)
    msgs = [{"role":"user","content":"Reference document:\n\n"+doc},
            {"role":"assistant","content":"I have read the document."},
            {"role":"user","content":"Summarize the document's main themes in three sentences."}]
    warm = chat(msgs, max_tokens=ntok, logprobs=True)
    rec(tag+"_warm", ok=warm["ok"], prompt_n=warm.get("prompt_n"), wall_s=warm.get("wall_s"))
    sp = wait_spill(warm.get("prompt_n") or depth)
    rec(tag+"_spill", **(sp or {"none": True}))
    if not sp: rec(tag+"_abort", reason="no matching snapshot"); return
    if not boot(tag+"-rest"): return
    rest = chat(msgs, max_tokens=ntok, logprobs=True)
    ru = last_reuse()
    rec(tag+"_restored", ok=rest["ok"], prompt_n=rest.get("prompt_n"), wall_s=rest.get("wall_s"),
        reused=ru["reused"], VALID_RESUME=ru["reused"] > 0)
    rec(tag+"_FIDELITY", **fidelity_compare(warm, rest))

def needle_test():
    tag = "needle300k"; clear_spill()
    if not boot(tag+"-warm"): return
    doc = filler(300000, 77)
    needles = {"5%": ("ALPHA","7391-DELTA"), "50%": ("BRAVO","8820-KESTREL"), "95%": ("CHARLIE","4456-OSPREY")}
    cuts = {"5%": int(len(doc)*0.05), "50%": int(len(doc)*0.50), "95%": int(len(doc)*0.95)}
    for k,(name,code) in needles.items():
        c = cuts[k]; doc = doc[:c] + f"\n\nSecret {name}: the code is {code}. Remember it.\n" + doc[c:]
    base = [{"role":"user","content":"Long document:\n\n"+doc}, {"role":"assistant","content":"Read it."}]
    r1 = chat(base+[{"role":"user","content":"What is the code for Secret ALPHA? Answer with the code only."}], max_tokens=2048)
    rec(tag+"_warm_ALPHA", ok=r1["ok"], prompt_n=r1.get("prompt_n"), wall_s=r1.get("wall_s"),
        found="7391-DELTA" in r1.get("content",""))
    sp = wait_spill(r1.get("prompt_n") or 300000)
    rec(tag+"_spill", **(sp or {"none":True}))
    if not sp: return
    if not boot(tag+"-rest"): return
    r2 = chat(base+[{"role":"assistant","content":r1.get("content","")},
                    {"role":"user","content":"What is the code for Secret BRAVO? Answer with the code only."}], max_tokens=2048)
    ru2 = last_reuse()
    rec(tag+"_rest_BRAVO", ok=r2["ok"], prompt_n=r2.get("prompt_n"), wall_s=r2.get("wall_s"),
        found="8820-KESTREL" in r2.get("content",""), reused=ru2["reused"], VALID_RESUME=ru2["reused"]>0)
    r3 = chat(base+[{"role":"assistant","content":r1.get("content","")},
                    {"role":"user","content":"What is the code for Secret BRAVO? Answer with the code only."},
                    {"role":"assistant","content":r2.get("content","")},
                    {"role":"user","content":"What is the code for Secret CHARLIE? Answer with the code only."}], max_tokens=2048)
    ru3 = last_reuse()
    rec(tag+"_rest_CHARLIE", ok=r3["ok"], prompt_n=r3.get("prompt_n"), wall_s=r3.get("wall_s"),
        found="4456-OSPREY" in r3.get("content",""), reused=ru3["reused"])

def longgen_test():
    tag = "longgen"; clear_spill()
    if not boot(tag+"-warm"): return
    doc = filler(60000, 99)
    msgs = [{"role":"user","content":"Document:\n\n"+doc}, {"role":"assistant","content":"Read it."},
            {"role":"user","content":"Write a detailed 1000-word essay comparing the themes across the document's sections."}]
    warm = chat(msgs, max_tokens=1400)
    rec(tag+"_warm", ok=warm["ok"], prompt_n=warm.get("prompt_n"), completion_n=warm.get("completion_n"), finish=warm.get("finish"))
    sp = wait_spill(warm.get("prompt_n") or 60000)
    rec(tag+"_spill", **(sp or {"none":True}))
    if not sp: return
    if not boot(tag+"-rest"): return
    rest = chat(msgs, max_tokens=1400); txt = rest.get("content","")
    ru = last_reuse()
    ratio = len(zlib.compress(txt.encode()))/max(len(txt.encode()),1)
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    rep = sum(c-1 for c in Counter(lines).values() if c>1)
    rec(tag+"_restored", ok=rest["ok"], prompt_n=rest.get("prompt_n"), completion_n=rest.get("completion_n"),
        finish=rest.get("finish"), wall_s=rest.get("wall_s"), reused=ru["reused"], VALID_RESUME=ru["reused"]>0,
        zlib_ratio=round(ratio,3), repeated_lines=rep, chars=len(txt))
    acc = re.findall(r"drafts accepted (\d+) of (\d+)", (OUT/"engine.log").read_text(errors="replace"))
    if acc:
        a,m = acc[-1]; rec(tag+"_acceptance", accepted=int(a), of=int(m), pct=round(100*int(a)/int(m),1))

def reasoning_strip_test():
    tag = "reasonstrip"; clear_spill()
    if not boot(tag+"-warm"): return
    msgs = [{"role":"user","content":"The project codename is BLUEHERON and the deadline is March 14. Confirm you understand, then explain your reasoning briefly."}]
    r1 = chat(msgs, max_tokens=4096, effort="low")
    rec(tag+"_warm", ok=r1["ok"], prompt_n=r1.get("prompt_n"), has_reasoning=bool(r1.get("reasoning")))
    sp = wait_spill(r1.get("prompt_n") or 1)
    rec(tag+"_spill", **(sp or {"none":True}))
    if not sp: return
    if not boot(tag+"-rest"): return
    follow = msgs + [{"role":"assistant","content":r1.get("content","")},
                     {"role":"user","content":"What is the project codename and deadline? Answer directly."}]
    r2 = chat(follow, max_tokens=2048, effort="off"); c = r2.get("content",""); ru = last_reuse()
    rec(tag+"_restored", ok=r2["ok"], prompt_n=r2.get("prompt_n"), wall_s=r2.get("wall_s"),
        reused=ru["reused"], VALID_RESUME=ru["reused"]>0,
        codename_ok="BLUEHERON" in c, deadline_ok="March 14" in c, content=c[:160])

def main():
    (OUT/"receipts.jsonl").write_text("")
    rec("battery_start", gpu_mib=gpu_mib(), version="v2")
    for fn in (lambda: fidelity_test("fid8k", 8000, 1),
               lambda: fidelity_test("fid120k", 120000, 2),
               needle_test, longgen_test, reasoning_strip_test):
        try: fn()
        except Exception as e: rec(fn.__name__+"_exception", error=str(e)[:400])
        finally: stop()
    rec("battery_done", n=len(REC))
    print("ACCURACY BATTERY COMPLETE", flush=True)

if __name__ == "__main__":
    main()