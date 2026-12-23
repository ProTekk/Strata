#!/usr/bin/env python3
"""Engine A/B: archived 0.1.80 house engine vs the main-1223 rebase 0.1.92 engine.
Same serve layer (post-rebase server.py), same kvr32k knobs, same case sequence as the
12/20 kvr-midground battery (verbatim filler/cases/order), 2 alternating rounds.
Boots each arm on 8091 (house :9000 must be DOWN). Receipts JSONL per arm/round +
full content of tg/needle cases for greedy-divergence checks."""
import base64, json, os, re, signal, subprocess, sys, time, urllib.request, ctypes

TREE = "/home/jacob/strata-aimd"
R = f"{TREE}/docs/bench-results/2026-12-23-engine-ab-sampled-main-1223"
os.makedirs(R, exist_ok=True)
BASE_CFG = f"{TREE}/strata-qwen4-ud-iq4xs-hui.json"
VENV = f"{TREE}/.venv/bin/python"
EXES = {"old0180": "/home/jacob/Strata-data/binaries/strata-0180-mmproj-gpu-swap-872838881/strata",
        "new0192": "/home/jacob/Strata-data/binaries/strata-0192-main-1223-37f8d24b9/strata"}
PORT = 8091
BASE = f"http://127.0.0.1:{PORT}"
k = "te"; k = k + "st"

LINE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
KVLINE = re.compile(r"KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, ([\d.]+) MiB read from RAM")
FILL = re.compile(r"expert cache (\d+) slots, ([\d.]+) GiB")
FREE = re.compile(r"(\d+) MiB of VRAM free with everything loaded")

UNIT = ("The telemetry pipeline aggregates per-host latency samples into rolling windows. "
        "Each batch is normalized against the trailing p99 before anomaly scoring. "
        "Downstream consumers subscribe to the compressed delta stream and rebuild state lazily. ")
CPT = 5.9
LONGTG = ("\n\nWrite a detailed, thorough technical explanation (at least 250 words) of how a Raft "
          "consensus leader replicates log entries to followers, including conflict resolution and "
          "snapshotting. Do not stop early; be comprehensive.")
CODETG = ("\n\nImplement a complete, production-quality Python LRU cache class with O(1) get and put "
          "operations using collections.OrderedDict. Include type hints, docstrings, capacity handling, "
          "and a short usage example. Write the full code block followed by a brief explanation of the "
          "design choices (at least 250 words total). Do not stop early; be comprehensive.")

def filler(t):
    chars = int(t * CPT); kk = chars // len(UNIT) + 1
    return (UNIT * kk)[:chars]

def needle(t):
    pk = "7492813"; half = filler(t // 2)
    return (half + f"\n\n# BENCHMARK LOG ENTRY: The verification reference number for Project Atlas is {pk}. "
            f"Please record reference number {pk}.\n\n" + half +
            "\nQuestion: Based on the benchmark log entry above, what is the exact 7-digit verification "
            "reference number for Project Atlas? Reply with the number and a brief confirmation.")

def evict():
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    roots = ["/home/jacob/models/qwen4-ud-iq4xs-hui", "/home/jacob/Strata-data/packs/qwen4-ud-iq4xs-hui",
             "/home/jacob/models/qwen4-unbound-q8", "/home/jacob/Strata-data/dflash2"]
    n = 0
    for root in roots:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                p = os.path.join(dp, fn)
                try:
                    if os.path.getsize(p) < (64 << 20): continue
                    fd = os.open(p, os.O_RDONLY); libc.posix_fadvise(fd, 0, 0, 3); os.close(fd); n += 1
                except OSError: pass
    return n

def vram_mib():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits"]).strip())
    except Exception: return -1

def boot(name, kvr, tag):
    evict()
    cfg = json.load(open(BASE_CFG))
    cfg["exe"] = EXES[name]; cfg["cwd"] = TREE; cfg["port"] = PORT
    cfg["model_name"] = f"hui-{name}-{tag}"
    cfg["log"] = f"{R}/server-{name}-{tag}.log"
    cfg["open_browser"] = False
    cfg.setdefault("env", {})["STRATA_LOOKUP_RAMP"] = "1"
    cfg.setdefault("vision", {})["gpu_swap"] = True
    args = cfg["args"]
    args[args.index("--kv-resident") + 1] = str(kvr)
    if "--conversation-cache-mib" in args:
        args[args.index("--conversation-cache-mib") + 1] = "2048"
    p = f"{R}/cfg-{name}-{tag}.json"
    json.dump(cfg, open(p, "w"), indent=1)
    proc = subprocess.Popen([VENV, "terminal/serve/server.py", "--engine", "strata",
                             "--config", p, "--port", str(PORT), "--host", "127.0.0.1",
                             "--api-key", k], cwd=TREE,
                            stdout=open(f"{R}/console-{name}-{tag}.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                if json.loads(r.read()).get("loaded"): break
        except Exception: pass
        time.sleep(2)
    else:
        raise RuntimeError("never loaded")
    bs = time.time() - t0; time.sleep(3)
    lg = open(cfg["log"], encoding="utf-8", errors="replace").read()
    f = FILL.findall(lg); fr = FREE.findall(lg)
    slots, gib = (int(f[-1][0]), float(f[-1][1])) if f else (None, None)
    free = int(fr[-1]) if fr else None
    vm = vram_mib()
    print(f"[boot {name}-{tag}] {bs:.0f}s slots={slots} gib={gib} free_mib={free} vram_used={vm}", flush=True)
    json.dump({"boot_s": round(bs, 1), "expert_slots": slots, "expert_gib": gib,
               "free_mib": free, "vram_used_mib": vm, "kv_resident": kvr, "exe": EXES[name]},
              open(f"{R}/boot-{name}-{tag}.json", "w"))
    return proc, cfg["log"], bs

def stop(proc):
    proc.send_signal(signal.SIGINT)
    try: proc.wait(timeout=60)
    except subprocess.TimeoutExpired: proc.kill()
    for _ in range(40):
        if vram_mib() < 300: break
        time.sleep(2)

def log_off(log):
    try: return os.path.getsize(log)
    except OSError: return 0

def log_since(log, off):
    with open(log, "rb") as f:
        f.seek(off); return f.read().decode("utf-8", "replace")

def post(body):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + k})
    with urllib.request.urlopen(req, timeout=2400) as resp:
        return json.loads(resp.read().decode())

def case(log, jsonl, arm, tag, text, max_tokens):
    off = log_off(log)
    body = {"model": "hui", "messages": [{"role": "user", "content": text}],
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0,
            "max_tokens": max_tokens, "stream": False}
    t0 = time.time(); err = ""; r = {}
    try: r = post(body)
    except Exception as e: err = str(e)
    wall = time.time() - t0; time.sleep(0.6)
    lg = log_since(log, off)
    m = LINE.search(lg); kv = KVLINE.findall(lg)
    content = ((r.get("choices") or [{}])[0].get("message", {}).get("content") or "")
    rec = {"tag": tag, "wall_s": round(wall, 2), "error": err, "usage": r.get("usage", {}), "content_head": content[:160],
           "reasoning_n": (r.get("usage", {}).get("completion_tokens_details", {}) or {}).get("reasoning_tokens"),
           "finish": ((r.get("choices") or [{}])[0].get("finish_reason"))}
    if m:
        g = m.groups()
        rec.update(prompt_n=int(g[0]), reused=int(g[1]), read=int(g[2]), pp_ms=int(g[3]), pp=float(g[4]),
                   gen_n=int(g[5]), gen_ms=int(g[6]), tg=float(g[7]), draft_acc=int(g[8]), draft_n=int(g[9]),
                   ttft_s=round(int(g[3]) / 1000, 3))
    if kv:
        rec["kv_hit_pct"] = float(kv[-1][0]); rec["kv_ram_mib"] = float(kv[-1][2])
    rec["needle_ok"] = ("7492813" in content) if "needle" in tag else None
    if ("tg" in tag or "needle" in tag) and content:
        cp = f"{R}/content-{arm}-{tag}.txt"
        open(cp, "w").write(content)
        rec["content_file"] = os.path.basename(cp)
    with open(jsonl, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"== {arm} {tag} wall={wall:.1f}s pn={rec.get('prompt_n')} pp={rec.get('pp')} tg={rec.get('tg')} "
          f"acc={rec.get('draft_acc')}/{rec.get('draft_n')} kv={rec.get('kv_hit_pct')} needle={rec.get('needle_ok')} err={err[:50]}", flush=True)
    return rec

def image_case(log, jsonl, arm, tag, img_b64):
    off = log_off(log)
    body = {"model": "hui", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What text is written in this image? Answer briefly."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img_b64}}]}],
        "temperature": 0, "max_tokens": 256, "reasoning_effort": "off", "stream": False}
    t0 = time.time(); err = ""; r = {}
    try: r = post(body)
    except Exception as e: err = str(e)
    wall = time.time() - t0; time.sleep(0.8)
    lg = log_since(log, off)
    content = ((r.get("choices") or [{}])[0].get("message", {}).get("content") or "")
    rec = {"tag": tag, "wall_s": round(wall, 2), "error": err, "content_head": content[:120],
           "swap_gpu": "on the GPU" in lg, "swap_cpu": "on the CPU" in lg,
           "image_ok": "STRATA" in content.upper()}
    with open(jsonl, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"== {arm} {tag} wall={wall:.1f}s swap_gpu={rec['swap_gpu']} swap_cpu={rec['swap_cpu']} "
          f"image_ok={rec['image_ok']} err={err[:50]}", flush=True)
    return rec

ARMS = {"old0180": 32768, "new0192": 32768}
ORDER = {1: ["old0180", "new0192"], 2: ["new0192", "old0180"]}

def cases(log, jsonl, arm, rnd, img_b64):
    case(log, jsonl, arm, f"r{rnd}-warmup", "Reply with the single word: ready", 64)
    case(log, jsonl, arm, f"r{rnd}-pp4096", filler(4096) + "\nReply with: OK", 64)
    case(log, jsonl, arm, f"r{rnd}-pp32768", filler(32768) + "\nReply with: OK", 64)
    for s in (1, 2):
        case(log, jsonl, arm, f"r{rnd}-tg4096prose-s{s}", filler(4096) + LONGTG, 4096)
    for s in (1, 2):
        case(log, jsonl, arm, f"r{rnd}-tg46080prose-s{s}", filler(46080) + LONGTG, 4096)
    for s in (1, 2):
        case(log, jsonl, arm, f"r{rnd}-tg46080code-s{s}", filler(46080) + CODETG, 4096)
    case(log, jsonl, arm, f"r{rnd}-needle46080", needle(46080), 8192)
    if rnd == 1:
        case(log, jsonl, arm, f"r{rnd}-pp131072", filler(131072) + "\nReply with: OK", 64)
        for s in (1, 2):
            case(log, jsonl, arm, f"r{rnd}-tg131072prose-s{s}", filler(131072) + LONGTG, 4096)
        case(log, jsonl, arm, f"r{rnd}-needle131072", needle(131072), 8192)
    image_case(log, jsonl, arm, f"r{rnd}-image", img_b64)

if __name__ == "__main__":
    ip = f"{R}/probe.png"
    if not os.path.exists(ip):
        import shutil
        shutil.copy(f"{TREE}/docs/bench-results/2026-12-20-kvr-midground-dflash2/probe.png", ip)
    img_b64 = base64.b64encode(open(ip, "rb").read()).decode()
    for rnd in (1, 2):
        for name in ORDER[rnd]:
            proc, log, bs = boot(name, ARMS[name], f"r{rnd}")
            jsonl = f"{R}/receipts-{name}-r{rnd}.jsonl"
            print(f"===== round {rnd} arm {name} kv-resident={ARMS[name]} (boot {bs:.0f}s) =====", flush=True)
            try:
                cases(log, jsonl, name, rnd, img_b64)
            finally:
                stop(proc)
    print("ENGINE-AB-SAMPLED-MAIN-1223 DONE", flush=True)
