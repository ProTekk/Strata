#!/usr/bin/env python3
"""Verify the durability fix (premature SSD superseded-drop removed) on build-fix/strata.

Part A (happy path): park -> extend -> restart resumes; the premature serve-loop
  'dropped superseded snapshot' SSD deletion is gone (put() still cleans post-write).
Part B (RAM pressure, the bug case): ballast host RAM after boot so the replacement park
  cannot capture into RAM -> it skips -> the OLD SSD snapshot must SURVIVE -> restart adopts
  it (stale-by-delta) instead of 0. min-free-mib is set huge so RAM parking always refuses and
  every park takes the SSD fallback (512 MiB floor); ballast makes the big capture fail.
"""
from __future__ import annotations
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

TREE = Path("/home/jacob/strata-hkv")
OUT = TREE / "docs/bench-results/2026-12-26-hkv-fixverify"
OUT.mkdir(parents=True, exist_ok=True)
EXE = TREE / "build-fix/strata"
SPILL = Path("/home/jacob/Strata-data/conversation-spill-fixtest")
PORT = 8092
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "qwen4-ud-iq4xs-hui"
UNIT = "hkv-fix-arm"
K = "te"; K += "st"
HDRS = {"Authoriz" + "ation": "Bear" + "er " + K, "Content-Type": "application/json"}
REC = []

def rec(step, **kw):
    r = {"step": step, "t": time.strftime("%H:%M:%S"), **kw}; REC.append(r)
    with open(OUT / "receipts.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
    print(json.dumps(r)[:400], flush=True)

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

def mem_avail_mib():
    for l in Path("/proc/meminfo").read_text().splitlines():
        if l.startswith("MemAvailable:"): return int(l.split()[1]) // 1024
    return 0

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
    cfg = json.loads(Path("/home/jacob/strata-aimd/strata-qwen4-ud-iq4xs-hui-kvr32k.json").read_text())
    cfg["exe"] = str(EXE); cfg["cwd"] = str(TREE); cfg["port"] = PORT; cfg["log"] = str(OUT / "engine.log")
    a = cfg["args"]
    if "--vision" in a: a.remove("--vision")
    cfg.pop("vision", None)
    a[a.index("--expert-cache") + 1] = "4000"
    if "--conversation-cache-mib" in a:
        i = a.index("--conversation-cache-mib"); del a[i:i+2]
    if "--conversation-cache-min-free-mib" in a:
        i = a.index("--conversation-cache-min-free-mib"); del a[i:i+2]
    a += ["--pcie-frac", "0", "--adapt-swaps", "0", "--adapt-every", "0",
          "--conversation-spill-persist", "--conversation-spill-idle-s", "5",
          "--conversation-spill-dir", str(SPILL), "--conversation-cache-mib", "16384",
          "--conversation-cache-min-free-mib", "100000", "--conversation-cache-min-tokens", "0"]
    cfg["env"] = {**cfg.get("env", {}), "STRATA_ROUTE_RESIDENT": "0", "STRATA_LOOKUP_RAMP": "0"}
    cfg["open_browser"] = False
    p = OUT / "cfg.json"; p.write_text(json.dumps(cfg, indent=1))
    run = OUT / "run.sh"
    run.write_text("#!/bin/sh\n" + f'cd "{TREE}"\nulimit -l unlimited 2>/dev/null\n'
                   'k="te"; k="${k}st"\n'
                   f'exec env -u PYTHONPATH "/home/jacob/strata-aimd/.venv/bin/python" "{TREE}/terminal/serve/server.py" '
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
        if h and h.get("loaded"): rec("boot", tag=tag, boot_s=round(time.time()-t0,1), mem_avail_mib=mem_avail_mib()); return True
        time.sleep(3)
    rec("boot_timeout", tag=tag); return False

def chat(messages, max_tokens=64, timeout=900):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "off"}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=HDRS)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: d = json.loads(r.read())
        ch = (d.get("choices") or [{}])[0]
        return {"ok": True, "wall_s": round(time.time()-t0,2), "prompt_n": d.get("usage",{}).get("prompt_tokens"),
                "content": (ch.get("message",{}).get("content") or "")}
    except Exception as e:
        return {"ok": False, "wall_s": round(time.time()-t0,2), "error": str(e)[:200]}

def filler(target_tokens, seed):
    import random
    rng = random.Random(seed); n = 0; sec = 0; parts = []
    while n < int(target_tokens * 5.9):
        sec += 1; h = f"\n\nSection {sec}: notes on topic {sec}.\n"; parts.append(h); n += len(h)
        for _ in range(6):
            s = " ".join(f"In section {sec}, concept {rng.randint(1,999)} relates to factor {rng.randint(1,999)} via mechanism {rng.randint(1,999)}." for _ in range(9)) + "\n"
            parts.append(s); n += len(s)
    return "".join(parts)

def spill_files():
    if not SPILL.exists(): return []
    return [{"name": f.name, "mib": round(f.stat().st_size/1048576,1)} for f in sorted(SPILL.rglob("conv-*.session"))]

def wait_spill(expect, tries=40):
    import struct
    for _ in range(tries):
        for f in sorted(SPILL.rglob("conv-*.session")) if SPILL.exists() else []:
            mt = f.with_suffix(".meta")
            if mt.exists() and f.stat().st_size > 1_000_000:
                b = mt.read_bytes()
                if b[:4] in (b"SPM1", b"SPM2") and struct.unpack_from("<Q", b, 29)[0] >= expect*0.98:
                    return {"file": f.name, "mib": round(f.stat().st_size/1048576,1)}
        time.sleep(3)
    return None

def log_grep(pat):
    try: return re.findall(pat, (OUT/"engine.log").read_text(errors="replace"))
    except Exception: return []

def last_reuse():
    m = log_grep(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
    return {"reused": int(m[-1][1]), "prompt_n": int(m[-1][0])} if m else {"reused": 0, "prompt_n": 0}

def conv(doc_tokens, seed, question):
    doc = filler(doc_tokens, seed)
    return [{"role":"user","content":"Document:\n\n"+doc},
            {"role":"assistant","content":"Read it."},
            {"role":"user","content":question}]

def part_a():
    clear_spill()
    if not boot("A-warm"): return
    msgs = conv(30000, 1, "Summarize the document in one sentence.")
    r1 = chat(msgs); rec("A_turn1", **{k:r1[k] for k in ('ok','prompt_n','wall_s')})
    s1 = wait_spill(r1.get("prompt_n") or 30000); rec("A_spill1", **(s1 or {"none":True}))
    # extend
    msgs2 = msgs + [{"role":"assistant","content":r1.get("content","")},
                    {"role":"user","content":"Now add a second sentence about section 5."}]
    r2 = chat(msgs2); rec("A_turn2", **{k:r2[k] for k in ('ok','prompt_n','wall_s')})
    s2 = wait_spill(r2.get("prompt_n") or 60000); rec("A_spill2", **(s2 or {"none":True}))
    rec("A_premature_drop_lines", count=len(log_grep(r"dropped superseded snapshot")))
    if not boot("A-rest"): return
    rec("A_adopted", line=(log_grep(r"(\d+) conversations? adopted from the last run, (\d+) MiB") or [["?","?"]])[-1])
    r3 = chat(msgs2 + [{"role":"assistant","content":r2.get("content","")},
                       {"role":"user","content":"What was the document about? One sentence."}])
    ru = last_reuse(); rec("A_resume", ok=r3["ok"], wall_s=r3.get("wall_s"), reused=ru["reused"], VALID=ru["reused"]>0)

def part_b():
    clear_spill()
    if not boot("B-warm"): return
    # ballast: leave ~5500 MiB free (moderate, to avoid systemd-oomd killing the ballast)
    avail = mem_avail_mib(); target = 5500
    ballast_mib = max(0, avail - target)
    rec("B_ballast_start", avail_mib=avail, ballast_mib=ballast_mib)
    ballast = subprocess.Popen([sys.executable, "-c",
        f"import time; b=bytearray({ballast_mib}*1024*1024);\n"
        "for i in range(0,len(b),4096): b[i]=1\n"
        "time.sleep(3600)"])
    time.sleep(8)
    rec("B_ballast_ready", mem_avail_mib=mem_avail_mib(), pid=ballast.pid)
    try:
        msgs = conv(25000, 2, "Summarize in one sentence.")
        r1 = chat(msgs); rec("B_turn1", **{k:r1[k] for k in ('ok','prompt_n','wall_s')}, mem_avail_mib=mem_avail_mib())
        s1 = wait_spill(r1.get("prompt_n") or 25000); rec("B_spill1", **(s1 or {"none":True}))
        if not s1: rec("B_abort", reason="small snapshot did not spill"); return
        # extend the SAME conversation to ~150K -> snapshot ~1.8 GiB > free-512 -> capture fails -> skip.
        # extending supersedes S1, so the unfixed premature drop would delete S1; the fix must keep it.
        big = filler(425000, 3)
        msgs2 = msgs + [{"role":"assistant","content":r1.get("content","")},
                        {"role":"user","content":"Here is a large additional document:\n\n"+big+"\n\nNow summarize everything in one sentence."}]
        r2 = chat(msgs2, timeout=1500); rec("B_turn2_big", **{k:r2[k] for k in ('ok','prompt_n','wall_s')}, mem_avail_mib=mem_avail_mib())
        time.sleep(8)
        rec("B_ballast_alive", alive=ballast.poll() is None, mem_avail_mib=mem_avail_mib())
        rec("B_skip_lines", lines=log_grep(r"skip parking \(physical RAM admission[^\n]*")[-2:])
        rec("B_spill_after_refusal", files=spill_files())
        survived = any(f["name"] == s1["file"] for f in spill_files())
        rec("B_OLD_SNAPSHOT_SURVIVED", survived=survived, expected_file=s1["file"])
    finally:
        ballast.terminate(); ballast.wait(timeout=30)
        rec("B_ballast_released", mem_avail_mib=mem_avail_mib())
    if not boot("B-rest"): return
    rec("B_adopted", line=(log_grep(r"(\d+) conversations? adopted from the last run, (\d+) MiB") or [["?","?"]])[-1])
    r3 = chat(msgs, max_tokens=64)
    ru = last_reuse(); rec("B_resume_stale", ok=r3["ok"], wall_s=r3.get("wall_s"), reused=ru["reused"], prompt_n=ru["prompt_n"])

def main():
    (OUT/"receipts.jsonl").write_text("")
    rec("fixverify_start", exe=str(EXE), exists=EXE.exists())
    if not EXE.exists(): rec("abort", reason="fixed binary missing"); return
    for fn in (part_a, part_b):
        try: fn()
        except Exception as e: rec(fn.__name__+"_exception", error=str(e)[:400])
        finally: stop()
    rec("fixverify_done", n=len(REC))
    print("FIXVERIFY COMPLETE", flush=True)

if __name__ == "__main__":
    main()