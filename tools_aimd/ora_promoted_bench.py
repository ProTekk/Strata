#!/usr/bin/env python3
"""Ora un-promoted (v6 mixed, all experts on-card) vs promoted (Q8_0 gate/up, partial residency).
PP sweep + SUSTAINED long-generation TG (300+ tokens) at depth — the long gen is what exercises
decode KV residency (short probes don't). Also a kvr16k arm to isolate the kv-resident effect on
long TG. House knobs (kv int8). 1 round, 3 arms. Boots on 8091; :9000 must be DOWN.
"""
import json, os, re, signal, subprocess, sys, time, urllib.request, ctypes

TREE = "/home/jacob/strata-aimd"
R = f"{TREE}/docs/bench-results/2026-12-09-ora-1m-kvr"
os.makedirs(R, exist_ok=True)
VENV = f"{TREE}/.venv/bin/python"
PORT = 8091
BASE = f"http://127.0.0.1:{PORT}"
KEY = "test"
LINE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
KVLINE = re.compile(r"KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, ([\d.]+) MiB read from RAM")
SLOTS = re.compile(r"expert cache (\d+) slots, ([\d.]+) GiB of VRAM")
UNIT = ("The telemetry pipeline aggregates per-host latency samples into rolling windows. "
        "Each batch is normalized against the trailing p99 before anomaly scoring. "
        "Downstream consumers subscribe to the compressed delta stream and rebuild state lazily. ")
CPT = 5.9

def filler(t):
    chars = int(t * CPT); k = chars // len(UNIT) + 1
    return (UNIT * k)[:chars]

def evict():
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    for root in ["/home/jacob/models/qwen4-ora", "/home/jacob/Strata-data/packs/qwen4-ora-3p5",
                 "/home/jacob/Strata-data/packs/qwen4-ora-3p5-promoted", "/home/jacob/Strata-data/mtp/unbound-rt-q8"]:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                p = os.path.join(dp, fn)
                try:
                    if os.path.getsize(p) < (64 << 20): continue
                    fd = os.open(p, os.O_RDONLY); libc.posix_fadvise(fd, 0, 0, 3); os.close(fd)
                except OSError: pass

def boot(name, base_cfg, kvr, tag):
    evict()
    cfg = json.load(open(base_cfg))
    cfg["exe"] = f"{TREE}/build-aimd16/strata"; cfg["cwd"] = TREE; cfg["port"] = PORT
    cfg["model_name"] = f"ora-{name}-{tag}"; cfg["log"] = f"{R}/server-{name}-{tag}.log"
    cfg["open_browser"] = False
    cfg.setdefault("env", {})["STRATA_LOOKUP_RAMP"] = "1"
    a = cfg["args"]; a[a.index("--kv-resident")+1] = str(kvr)
    if "--conversation-cache-mib" in a: a[a.index("--conversation-cache-mib")+1] = "2048"
    p = f"{R}/cfg-{name}-{tag}.json"; json.dump(cfg, open(p, "w"), indent=1)
    proc = subprocess.Popen([VENV, "terminal/serve/server.py", "--engine", "strata", "--config", p,
                             "--port", str(PORT), "--host", "127.0.0.1", "--api-key", KEY], cwd=TREE,
                            stdout=open(f"{R}/console-{name}-{tag}.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                if json.loads(r.read()).get("loaded"): break
        except Exception: pass
        time.sleep(2)
    else: raise RuntimeError("never loaded")
    time.sleep(1)
    slots = None
    try:
        m = SLOTS.search(open(cfg["log"]).read())
        if m: slots = (int(m.group(1)), float(m.group(2)))
    except OSError: pass
    return proc, cfg["log"], time.time() - t0, slots

def stop(proc):
    proc.send_signal(signal.SIGINT)
    try: proc.wait(timeout=60)
    except subprocess.TimeoutExpired: proc.kill()
    for _ in range(30):
        try:
            if int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"]).strip()) < 300: break
        except Exception: pass
        time.sleep(2)

def case(log, jsonl, tag, text, mt):
    off = os.path.getsize(log) if os.path.exists(log) else 0
    body = {"model":"ora","messages":[{"role":"user","content":text}],"temperature":0,
            "max_tokens":mt,"reasoning_effort":"off","stream":False}
    req = urllib.request.Request(BASE+"/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type":"application/json","Authorization":"Bearer "+KEY})
    t0=time.time(); err=""; r={}
    try:
        with urllib.request.urlopen(req, timeout=2400) as resp: r=json.loads(resp.read().decode())
    except Exception as e: err=str(e)
    wall=time.time()-t0; time.sleep(0.6)
    with open(log,"rb") as f: f.seek(off); lg=f.read().decode("utf-8","replace")
    m=LINE.search(lg); kv=KVLINE.findall(lg)
    content=((r.get("choices") or [{}])[0].get("message",{}).get("content") or "")
    rec={"tag":tag,"wall_s":round(wall,2),"error":err,"gen_chars":len(content)}
    if m:
        g=m.groups(); rec.update(prompt_n=int(g[0]),reused=int(g[1]),pp=float(g[4]),gen_n=int(g[5]),
                                 gen_ms=int(g[6]),tg=float(g[7]),draft_acc=int(g[8]),draft_n=int(g[9]))
    if kv: rec["kv_hit_pct"]=float(kv[-1][0]); rec["kv_ram_mib"]=float(kv[-1][2])
    with open(jsonl,"a") as f: f.write(json.dumps(rec)+"\n")
    print(f"== {tag} wall={wall:.1f}s prompt_n={rec.get('prompt_n')} pp={rec.get('pp')} "
          f"gen_n={rec.get('gen_n')} tg={rec.get('tg')} kv_hit={rec.get('kv_hit_pct')} err={err[:50]}", flush=True)
    return rec

LONGTG = ("\n\nWrite a detailed, thorough technical explanation (at least 250 words) of how a Raft "
          "consensus leader replicates log entries to followers, including conflict resolution and "
          "snapshotting. Do not stop early; be comprehensive.")
ARMS = {
    "unprom-kvr16k":  (f"{TREE}/strata-qwen4-ora-3p5.json", 16384),
    "unprom-kvr256k": (f"{TREE}/strata-qwen4-ora-3p5.json", 262144),
    "promoted-kvr256k": (f"{TREE}/strata-qwen4-ora-3p5-promoted.json", 262144),
}
ORDER = ["unprom-kvr256k", "promoted-kvr256k", "unprom-kvr16k"]
PP_DEPTHS = [131072, 524288, 983040]
TG_DEPTHS = [131072, 262144, 524288]

if __name__ == "__main__":
    rnd = 1
    for name in ORDER:
        base_cfg, kvr = ARMS[name]
        proc, log, bs, slots = boot(name, base_cfg, kvr, f"r{rnd}")
        jsonl = f"{R}/receipts-{name}-r{rnd}.jsonl"
        print(f"===== PROMOTED-AB arm {name} kvr={kvr} boot={bs:.0f}s expert_slots={slots} =====", flush=True)
        try:
            case(log, jsonl, f"r{rnd}-warmup", "Reply with the single word: ready", 32)
            for d in PP_DEPTHS:
                case(log, jsonl, f"r{rnd}-pp{d}", filler(d)+"\nReply with: OK", 16)
            for d in TG_DEPTHS:
                case(log, jsonl, f"r{rnd}-longtg{d}", filler(d)+LONGTG, 360)
        finally:
            stop(proc)
    print("PROMOTED-AB DONE", flush=True)
