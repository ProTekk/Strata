#!/usr/bin/env python3
"""Phase 2 compaction verification (STRATA_PARK_INCREMENTAL=1, threshold 8 deltas).

SELF-CONTAINED: stops the house, boots a test engine on 8095, grows a conversation across many
small turns so the delta chain passes kCompactDeltas (8) and compact_locked merges it into a fresh
base, then restarts and verifies the restored conversation is still correct (both needles).
Restores the house at the end.
"""
from __future__ import annotations
import json, os, random, re, struct, subprocess, sys, time, urllib.request
from pathlib import Path

TREE = Path("/home/jacob/strata-hkv")
HOUSE = Path("/home/jacob/strata-aimd")
OUT = TREE / "docs/bench-results/2026-12-26-hkv-incremental"
SUFFIX = "_compact"
OUT.mkdir(parents=True, exist_ok=True)
EXE = TREE / "build-fix/strata"
SPILL = Path(f"/home/jacob/Strata-data/conversation-spill-p2{SUFFIX}test")
PORT = 8095
BASE = f"http://127.0.0.1:{PORT}"
MODEL = "qwen4-ud-iq4xs-hui"
UNIT = "hkv-p2c-arm"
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
                  "STRATA_PARK_STREAM_DISK": "1", "STRATA_PARK_INCREMENTAL": "1"}
    cfg["open_browser"] = False
    p = OUT / f"cfg-p2{SUFFIX}.json"; p.write_text(json.dumps(cfg, indent=1))
    run = OUT / f"run-p2{SUFFIX}.sh"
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

def chat(messages, max_tokens=48, timeout=1500):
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
    rng = random.Random(seed); n = 0; sec = 0; parts = []
    while n < int(target_tokens * 5.9):
        sec += 1; h = f"\n\nSection {sec}: notes on topic {sec}.\n"; parts.append(h); n += len(h)
        for _ in range(6):
            s = " ".join(f"In section {sec}, concept {rng.randint(1,999)} relates to factor {rng.randint(1,999)} via mechanism {rng.randint(1,999)}." for _ in range(9)) + "\n"
            parts.append(s); n += len(s)
    return "".join(parts)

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
    rec("p2c_start", exe=str(EXE), exists=EXE.exists())
    if not EXE.exists(): rec("abort", reason="binary missing"); return
    time.sleep(15)
    rc, o = sh(["./house.sh", "stop"], timeout=200, cwd=str(HOUSE)); rec("house_stopped", rc=rc)
    wait_gpu()
    try:
        clear_spill()
        if not boot("warm"): return
        # base + needle A
        msgs = [{"role":"user","content":"Document:\n\n" + filler(30000, 101) +
                 "\n\nThe vault code is 7391-DELTA.\n\nWhat is the vault code? Answer with the code only."},
                {"role":"assistant","content":"7391-DELTA"}]
        r0 = chat(msgs); rec("base", **{k:r0[k] for k in ('ok','prompt_n','wall_s')})
        time.sleep(8)
        rec("base_deltas", count=len(delta_files()))
        # 10 extension turns; needle B (river) planted at turn 5
        compacted_seen = False
        for t in range(1, 11):
            seed = 200 + t
            doc = filler(30000, seed)
            if t == 5:
                doc += "\n\nThe river code is 8820-KESTREL.\n"
            msgs = msgs + [{"role":"user","content":"Another document:\n\n" + doc +
                            "\n\nAcknowledge in one word."},
                           {"role":"assistant","content":"ok"}]
            r = chat(msgs)
            time.sleep(8)
            nd = len(delta_files())
            comp = log_grep(r"compacted a (\d+)-delta chain[^\n]*")
            if comp: compacted_seen = True
            rec(f"turn{t}", ok=r["ok"], prompt_n=r.get("prompt_n"), deltas=nd, compacted_lines=len(comp))
            if not r["ok"]: rec(f"turn{t}_abort", error=r.get("error","")); break
        rec("compacted_observed", seen=compacted_seen,
            lines=log_grep(r"compacted a \d+-delta chain[^\n]*")[-3:])
        rec("final_deltas", files=delta_files())
        # restart: restore (base, possibly compacted) and verify both needles
        if not boot("rest"): return
        rec("rest_adopted", line=(log_grep(r"(\d+) conversations? adopted from the last run, (\d+) MiB") or [["?","?"]])[-1])
        r = chat(msgs + [{"role":"user","content":"Two codes: the vault code and the river code? Answer with both."}], max_tokens=64)
        c = r.get("content",""); ru = last_reuse()
        rec("restore_resume", ok=r["ok"], prompt_n=ru["prompt_n"], reused=ru["reused"], wall_s=r.get("wall_s"),
            vault_ok="7391-DELTA" in c, river_ok="8820-KESTREL" in c, content=c[:160])
    except Exception as e:
        rec("exception", error=str(e)[:400])
    finally:
        stop_arm()
        rc, o = sh(["./house.sh", "up"], timeout=300, cwd=str(HOUSE))
        rec("house_restored", rc=rc, tail=o[-160:])
    rec("p2c_done", n=len(REC))
    print("P2C VERIFY COMPLETE", flush=True)

if __name__ == "__main__":
    main()