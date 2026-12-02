#!/usr/bin/env python3
"""v0.2.24 deep-tg regression isolation. Boots ONE probe engine at a time on :8091
(house serve must be DOWN; never two engines). House config + env overrides.
Deep tg@46080 cold, reads hit rate from the probe log. Records to isolation.jsonl."""
import json, sys, time, urllib.request, re, subprocess, os, signal
from pathlib import Path

ROOT = Path("/home/jacob/strata-clean-rebase")
HOUSE = ROOT / "strata-ud-iq4_xs-abliterated-turbo4.json"
HERE = Path(__file__).parent
OUT = HERE / "isolation.jsonl"
PORT = 8091
PY = str(ROOT / ".venv/bin/python")

def wait_gpu_free():
    for _ in range(120):
        try:
            u = urllib.request.urlopen("http://127.0.0.1:9000/health", timeout=2)
            time.sleep(2); continue   # house serve still up
        except Exception:
            pass
        smi = subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        if smi and int(smi.split("\n")[0]) < 200:
            return True
        time.sleep(2)
    return False

def stream(payload, log):
    payload = dict(payload, stream=True)
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type":"application/json"})
    started=time.monotonic(); ttft=None; rec={}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: "): continue
            b=line[6:].strip()
            if b==b"[DONE]": break
            d=json.loads(b)
            if d.get("timings"): rec=d
            if ttft is None:
                ch=(d.get("choices") or [{}])[0]; dl=ch.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content"): ttft=time.monotonic()-started
    return rec, ttft

def build_prompt(n):
    sys.path.insert(0, str(ROOT/"docs/bench-results/2026-11-22-v0219-rebase"))
    import engine_ab as ab
    return ab.build_prompt(n)

def run(name, env_over):
    cfg = json.loads(HOUSE.read_text())
    cfg["exe"]=str(ROOT/"build/strata"); cfg["cwd"]=str(ROOT)
    cfg["log"]=str(HERE/f"server-{name}.log"); cfg["port"]=PORT
    cfg["model_name"]=f"probe-{name}"
    cfg.setdefault("env",{}).update(env_over)
    v=cfg.get("vision")
    if isinstance(v,dict): v["exe"]=str(ROOT/"build-vision-0224/bin/strata-vision")
    p=HERE/f"cfg-{name}.json"; p.write_text(json.dumps(cfg,indent=1))
    if not wait_gpu_free(): raise RuntimeError("GPU not free (house serve up?)")
    log=Path(cfg["log"])
    if log.exists(): log.unlink()
    t0=time.monotonic()
    proc=subprocess.Popen([PY, str(ROOT/"terminal/serve/server.py"), "--engine","strata",
                           "--config",str(p),"--port",str(PORT)], cwd=str(ROOT),
                          stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        up=False
        while time.monotonic()-t0 < 300:
            if proc.poll() is not None: raise RuntimeError(f"{name} exited {proc.returncode}; see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                    if r.status==200: up=True; break
            except Exception: time.sleep(2)
        if not up: raise TimeoutError(name)
        boot_s=round(time.monotonic()-t0,1)
        stream({"messages":[{"role":"user","content":"Say hi."}],"max_tokens":8,"temperature":0,
                "chat_template_kwargs":{"enable_thinking":False}}, log)
        # warm the lighthouse routing at 4096 FIRST (matches the 0.2.19 harness order),
        # so the 46080 decode hits a warmed route-resident cache, not a cold one.
        stream({"messages":[{"role":"user","content":build_prompt(4096)}],
                "max_tokens":128,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}, log)
        off=log.stat().st_size
        rec,ttft=stream({"messages":[{"role":"user","content":build_prompt(46080)}],
                         "max_tokens":128,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}, log)
        with log.open() as f: f.seek(off); tail=f.read()
        t=rec.get("timings",{})
        gn=t.get("predicted_n"); gms=t.get("predicted_ms"); pn=t.get("prompt_n"); pnms=t.get("prompt_ms")
        hit=re.search(r"hit rate: ([0-9.]+)% \((\d+) hits / (\d+) lookups\)",tail)
        draft=re.search(r"drafts accepted (\d+) of (\d+)",tail)
        slots=re.search(r"expert cache (\d+) slots",log.read_text())
        r={"probe":name,"env_over":env_over,"boot_s":boot_s,"slots":int(slots.group(1)) if slots else None,
           "prompt_n":pn,"tg":round(gn/(gms/1000),1) if gn and gms else None,
           "pp":round(pn/(pnms/1000),1) if pn and pnms else None,
           "ttft_s":round(ttft,3) if ttft else None,
           "gen_n":gn,"hit_rate":float(hit.group(1)) if hit else None,
           "hits":int(hit.group(2)) if hit else None,"lookups":int(hit.group(3)) if hit else None,
           "draft_n":int(draft.group(2)) if draft else None,"draft_n_accepted":int(draft.group(1)) if draft else None}
        with OUT.open("a") as f: f.write(json.dumps(r)+"\n")
        print(json.dumps(r), flush=True)
        return r
    finally:
        proc.send_signal(signal.SIGINT)
        try: proc.wait(timeout=30)
        except Exception: proc.kill()
        time.sleep(6)

if __name__=="__main__":
    probes=json.loads(sys.argv[1])   # [[name, {env}], ...]
    for name,env in probes:
        run(name,env)
    print("ISOLATION_DONE")
