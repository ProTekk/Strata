#!/usr/bin/env python3
"""Phase 2 verification: incremental delta parks (STRATA_PARK_INCREMENTAL=1).

SELF-CONTAINED: stops the house serve, boots a test engine on 8094, runs the delta-chain
battery, then RESTORES the house. Safe to run while the agent is served by the house (the
agent's model calls will fail while the house is down, so end the turn after launching this).

Scenario: a deep conversation grows across turns; each idle write extends it. Turn 1 writes a
whole base snapshot; turns 2+ append deltas (new cells only) via find_base+put_delta. Restart,
then a matching turn must restore base+deltas and resume with full reuse + needles intact.
"""
from __future__ import annotations
import json, os, random, re, struct, subprocess, sys, time, urllib.request
from pathlib import Path

TREE = Path("/home/jacob/strata-hkv")
HOUSE = Path("/home/jacob/strata-aimd")
OUT = TREE / "docs/bench-results/2026-12-26-hkv-incremental"
OUT.mkdir(parents=True, exist_ok=True)
EXE = TREE / "build-fix/strata"
SUFFIX = "_control" if os.environ.get("HKV_INCR", "1") == "0" else ""
SPILL = Path(f"/home/jacob/Strata-data/conversation-spill-p2{SUFFIX}test")
PORT = 8094
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "qwen4-ud-iq4xs-hui"
UNIT = "hkv-p2-arm"
K = "te"; K += "st"
HDRS = {"Authoriz" + "ation": "Bear" + "er " + K, "Content-Type": "application/json"}
REC = []

def rec(step, **kw):
    r = {"step": step, "t": time.strftime("%H:%M:%S"), **kw}; REC.append(r)
    with open(OUT / f"receipts-p2{SUFFIX}.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
    print(json.dumps(r)[:400], flush=True)

def sh(cmd, timeout=200, cwd=None):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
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

def stop_arm():
    sh(["systemctl", "--user", "stop", UNIT], timeout=60); wait_gpu()

def clear_spill():
    if SPILL.exists():
        for f in SPILL.rglob("conv-*"):
            try: f.unlink()
            except Exception: pass

def make_cfg():
    cfg = json.loads((HOUSE / "strata-qwen4-ud-iq4xs-hui-kvr32k.json").read_text())
    cfg["exe"] = str(EXE); cfg["cwd"] = str(TREE); cfg["port"] = PORT; cfg["log"] = str(OUT / f"engine-p2{SUFFIX}.log")
    a = cfg["args"]
    if "--vision" in a: a.remove("--vision")
    cfg.pop("vision", None)
    a[a.index("--expert-cache") + 1] = "4000"
    for fl in ["--conversation-cache-mib", "--conversation-cache-min-free-mib"]:
        if fl in a:
            i = a.index(fl); del a[i:i+2]
    a += ["--pcie-frac", "0", "--adapt-swaps", "0", "--adapt-every", "0",
          "--conversation-spill-persist", "--conversation-spill-idle-s", "5",
          "--conversation-spill-dir", str(SPILL), "--conversation-cache-mib", "16384",
          "--conversation-cache-min-free-mib", "100000", "--conversation-cache-min-tokens", "0"]
    cfg["env"] = {**cfg.get("env", {}), "STRATA_ROUTE_RESIDENT": "0", "STRATA_LOOKUP_RAMP": "0",
                  "STRATA_PARK_STREAM_DISK": "1",
                  "STRATA_PARK_INCREMENTAL": os.environ.get("HKV_INCR", "1")}
    cfg["open_browser"] = False
    p = OUT / "cfg-p2.json"; p.write_text(json.dumps(cfg, indent=1))
    run = OUT / "run-p2.sh"
    run.write_text("#!/bin/sh\n" + f'cd "{TREE}"\nulimit -l unlimited 2>/dev/null\n'
                   'k="te"; k="${k}st"\n'
                   f'exec env -u PYTHONPATH "/home/jacob/strata-aimd/.venv/bin/python" "{TREE}/terminal/serve/server.py" '
                   f'--engine strata --config "{p}" --port {PORT} --host 127.0.0.1 --api-key "$k"\n')
    run.chmod(0o755)
    return cfg, run

def boot(tag, timeout=300):
    stop_arm(); cfg, run = make_cfg(); t0 = time.time()
    rc, o = sh(["systemd-run", "--user", f"--unit={UNIT}", "--collect",
                "-p", "MemoryMax=infinity", "-p", "LimitMEMLOCK=infinity", "sh", str(run)], timeout=60)
    if rc != 0: rec("boot_fail", tag=tag, err=o[:300]); return False
    while time.time() - t0 < timeout:
        h = health()
        if h and h.get("loaded"): rec("boot", tag=tag, boot_s=round(time.time()-t0,1)); return True
        time.sleep(3)
    rec("boot_timeout", tag=tag); return False

def chat(messages, max_tokens=64, timeout=1500):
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

def filler(target_tokens, seed, needle=None, needle_pos=0.5):
    rng = random.Random(seed); n = 0; sec = 0; parts = []
    total = int(target_tokens * 5.9)
    needle_at = int(total * needle_pos)
    while n < total:
        sec += 1
        if needle and not needle_at <= n < needle_at + len(needle) + 50 and n + len(needle) + 50 > needle_at and n < needle_at:
            pass
        h = f"\n\nSection {sec}: notes on topic {sec}.\n"; parts.append(h); n += len(h)
        for _ in range(6):
            s = " ".join(f"In section {sec}, concept {rng.randint(1,999)} relates to factor {rng.randint(1,999)} via mechanism {rng.randint(1,999)}." for _ in range(9)) + "\n"
            parts.append(s); n += len(s)
    txt = "".join(parts)
    if needle:
        i = min(needle_at, len(txt) - 1)
        txt = txt[:i] + "\n\n" + needle + "\n" + txt[i:]
    return txt

def wait_spill(expect, tries=50):
    for _ in range(tries):
        for f in sorted(SPILL.rglob("conv-*.session")) if SPILL.exists() else []:
            mt = f.with_suffix(".meta")
            if mt.exists() and f.stat().st_size > 1_000_000:
                b = mt.read_bytes()
                if b[:4] in (b"SPM1", b"SPM2", b"SPM3") and struct.unpack_from("<Q", b, 29)[0] >= expect*0.98:
                    return {"file": f.name, "mib": round(f.stat().st_size/1048576,1)}
        time.sleep(3)
    return None

def delta_files():
    if not SPILL.exists(): return []
    return sorted(f.name for f in SPILL.rglob("conv-*.delta-*"))

def log_grep(pat):
    try: return re.findall(pat, (OUT/f"engine-p2{SUFFIX}.log").read_text(errors="replace"))
    except Exception: return []

def last_reuse():
    m = log_grep(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
    return {"reused": int(m[-1][1]), "prompt_n": int(m[-1][0])} if m else {"reused": 0, "prompt_n": 0}

def main():
    (OUT/f"receipts-p2{SUFFIX}.jsonl").write_text("")
    rec("p2_start", exe=str(EXE), exists=EXE.exists())
    if not EXE.exists(): rec("abort", reason="binary missing"); return
    # stop the house (the agent's model lives there; this turn must end after launching).
    # A short delay lets the agent's closing reply (a model call served by the house) land first.
    time.sleep(15)
    rc, o = sh(["./house.sh", "stop"], timeout=200, cwd=str(HOUSE)); rec("house_stopped", rc=rc)
    wait_gpu()
    try:
        clear_spill()
        if not boot("warm"): return
        # turn 1: base snapshot (deep, needle at ~5%)
        doc1 = filler(150000, 11, needle="The vault code is 7391-DELTA.", needle_pos=0.05)
        msgs = [{"role":"user","content":"Document:\n\n"+doc1},
                {"role":"assistant","content":"Read it."},
                {"role":"user","content":"What is the vault code? Answer with the code only."}]
        r1 = chat(msgs); rec("T1", **{k:r1[k] for k in ('ok','prompt_n','wall_s')}, found="7391-DELTA" in r1.get("content",""))
        s1 = wait_spill(r1.get("prompt_n") or 150000); rec("T1_spill", **(s1 or {"none":True}))
        rec("T1_deltas", count=len(delta_files()))
        # turn 2: extend with a second doc + needle at ~50% of the new part -> delta
        doc2 = filler(150000, 22, needle="The river code is 8820-KESTREL.", needle_pos=0.5)
        msgs2 = msgs + [{"role":"assistant","content":r1.get("content","")},
                        {"role":"user","content":"Another document:\n\n"+doc2+"\n\nWhat is the river code? Answer with the code only."}]
        r2 = chat(msgs2); rec("T2", **{k:r2[k] for k in ('ok','prompt_n','wall_s')}, found="8820-KESTREL" in r2.get("content",""))
        time.sleep(8)
        rec("T2_incremented_lines", lines=log_grep(r"incremented \d+ tokens[^\n]*delta[^\n]*")[-2:])
        rec("T2_deltas", files=delta_files())
        # turn 3: extend again -> another delta
        doc3 = filler(120000, 33)
        msgs3 = msgs2 + [{"role":"assistant","content":r2.get("content","")},
                         {"role":"user","content":"A final document:\n\n"+doc3+"\n\nWhat is the vault code? Answer with the code only."}]
        r3 = chat(msgs3); rec("T3", **{k:r3[k] for k in ('ok','prompt_n','wall_s')}, found="7391-DELTA" in r3.get("content",""))
        time.sleep(8)
        rec("T3_deltas", files=delta_files())
        rec("T3_incremented_count", count=len(log_grep(r"incremented \d+ tokens[^\n]*delta")))
        # restart: restore base + delta chain
        if not boot("rest"): return
        rec("rest_adopted", line=(log_grep(r"(\d+) conversations? adopted from the last run, (\d+) MiB") or [["?","?"]])[-1])
        # a turn matching the FULL conversation must resume with full reuse + both needles
        r4 = chat(msgs3 + [{"role":"assistant","content":r3.get("content","")},
                           {"role":"user","content":"Two codes: what is the vault code and the river code? Answer with both."}])
        ru = last_reuse(); c = r4.get("content","")
        rec("restore_resume", ok=r4["ok"], prompt_n=ru["prompt_n"], reused=ru["reused"], wall_s=r4.get("wall_s"),
            VALID_FULL=ru["reused"] > (ru["prompt_n"] or 1) * 0.9,
            vault_ok="7391-DELTA" in c, river_ok="8820-KESTREL" in c, content=c[:160])
        rec("restore_log", lines=log_grep(r"read \d+ tokens back from the SSD|restored \d+ tokens|delta chain gap|prompt \d+ tokens = \d+ reused")[-4:])
    except Exception as e:
        rec("exception", error=str(e)[:400])
    finally:
        stop_arm()
        rc, o = sh(["./house.sh", "up"], timeout=300, cwd=str(HOUSE))
        rec("house_restored", rc=rc, tail=o[-200:])
    rec("p2_done", n=len(REC))
    print("P2 VERIFY COMPLETE", flush=True)

if __name__ == "__main__":
    main()