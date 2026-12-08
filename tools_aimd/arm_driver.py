#!/usr/bin/env python3
"""AIMD-lookup port Phase 1: config arms on the house binary, port 8091, matched battery.
Arms: baseline(spec4,lookup12) / lookup16 / spec8+lookup16 / spec16+lookup16.
Boot each via server.py, run cases, graceful stop, GPU gate, next. Receipts JSONL per arm."""
import json, os, signal, subprocess, sys, time, urllib.request

TREE = "/home/jacob/strata-aimd"
HOUSE_CFG = "/home/jacob/strata-0226-tq/strata-qwen4-orca-1m-gpu.json"
RECEIPTS = f"{TREE}/docs/bench-results/2026-12-07-aimd-lookup"
os.makedirs(RECEIPTS, exist_ok=True)
sys.path.insert(0, "/home/jacob/qwen4_fast/tools")
sys.path.insert(0, f"{TREE}/terminal")
VENV = f"{TREE}/.venv/bin/python"
PORT = 8091
BASE = f"http://127.0.0.1:{PORT}"

ARMS = [
    ("base-s4-l12", "/home/jacob/strata-0226-tq/build/strata", {"spec": "4", "lookup-max-t": "12"}, {}),
    ("s4-l16",      "/home/jacob/strata-0226-tq/build/strata", {"spec": "4", "lookup-max-t": "16"}, {}),
    ("s8-l16",      "/home/jacob/strata-0226-tq/build/strata", {"spec": "8", "lookup-max-t": "16"}, {}),
    ("s16-l16",     "/home/jacob/strata-0226-tq/build/strata", {"spec": "16", "lookup-max-t": "16"}, {}),
]
ARMS2 = [
    ("ctrl-s4-l16", "/home/jacob/strata-aimd/build-aimd/strata", {"spec": "4", "lookup-max-t": "16"}, {}),
    ("ramp-s4-l16", "/home/jacob/strata-aimd/build-aimd/strata", {"spec": "4", "lookup-max-t": "16"}, {"STRATA_LOOKUP_RAMP": "1"}),
]
ARMS3 = [
    ("ctrl8-l16",  "/home/jacob/strata-0226-tq/build/strata", {"spec": "4", "lookup-max-t": "16"}, {}),
    ("w16-l16",    "/home/jacob/strata-aimd/build-aimd16/strata", {"spec": "4", "lookup-max-t": "16"}, {}),
    ("w16-l16-ramp", "/home/jacob/strata-aimd/build-aimd16/strata", {"spec": "4", "lookup-max-t": "16"}, {"STRATA_LOOKUP_RAMP": "1"}),
    ("costs8",     "/home/jacob/strata-0226-tq/build/strata", {"spec": "4", "lookup-max-t": "16"}, {"STRATA_SPEC_COST": "1"}),
    ("prof16",     "/home/jacob/strata-aimd/build-aimd16/strata", {"spec": "4", "lookup-max-t": "16"}, {"STRATA_LOOKUP_RAMP": "1", "STRATA_VERIFY_PROFILE": "1"}),
]


def make_cfg(name, exe, over, env=None):
    cfg = json.load(open(HOUSE_CFG))
    cfg["exe"] = exe
    cfg["cwd"] = TREE
    cfg["port"] = PORT
    cfg["model_name"] = f"aimd-{name}"
    cfg["log"] = f"{RECEIPTS}/server-{name}.log"
    cfg.setdefault("env", {}).update(env or {})
    args = cfg["args"]
    for flag, val in over.items():
        key = f"--{flag}"
        if key in args:
            args[args.index(key) + 1] = val
        else:
            args += [key, val]
    p = f"{RECEIPTS}/cfg-{name}.json"
    json.dump(cfg, open(p, "w"), indent=1)
    return p


def gpu_free():
    for _ in range(120):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        try:
            if int(out.splitlines()[0]) < 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def wait_loaded(timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                h = json.loads(r.read())
            if h.get("loaded"):
                return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("never loaded")


def run_arm(name, exe, over, env=None, needle=False):
    import strata_battery as sb
    cfg = make_cfg(name, exe, over, env)
    log = f"{RECEIPTS}/server-{name}.log"
    print(f"\n===== ARM {name} {over} =====", flush=True)
    assert gpu_free(), "GPU not free before boot"
    proc = subprocess.Popen([VENV, "terminal/serve/server.py", "--engine", "strata",
                             "--config", cfg, "--port", str(PORT), "--host", "127.0.0.1",
                             "--api-key", "test"], cwd=TREE,
                            stdout=open(f"{RECEIPTS}/console-{name}.log", "w"),
                            stderr=subprocess.STDOUT)
    try:
        boot = wait_loaded()
        sb.BASE, sb.LOG, sb.OUT, sb.JSONL = BASE, log, RECEIPTS, f"{RECEIPTS}/receipts-{name}.jsonl"
        print(f"boot {boot:.0f}s", flush=True)
        sb.case("warmup", "Reply with the single word: ready", 32, "off")
        for nm, txt in sb.PROMPTS_BOARD:
            sb.case(f"board-off-{nm}", txt, 256, "off")
        for nm, txt in sb.PROMPTS_BOARD:
            sb.case(f"board-on-{nm}", txt, 256, "high")
        sb.case("large-edit", sb.LARGE_EDIT_TASK, 1536, "off")
        if needle:
            sb.case("needle-64k", sb.needle_text(60000), 64, "off")
        # boot metadata from the log
        meta = {}
        for ln in open(log, errors="replace"):
            if "expert cache" in ln and "slots" in ln:
                meta["fill"] = ln.strip()
            if "lookup-max-t" in ln or "window sizes" in ln:
                meta["windows"] = ln.strip()
        json.dump(meta, open(f"{RECEIPTS}/meta-{name}.json", "w"), indent=1)
        print("META:", json.dumps(meta), flush=True)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            proc.kill()
        gpu_free()


if __name__ == "__main__":
    args = sys.argv[1:]
    phase = "phase3" if "phase3" in args else ("phase2" if "phase2" in args else "phase1")
    only = [a for a in args if not a.startswith("phase")] or None
    arms = {"phase1": ARMS, "phase2": ARMS2, "phase3": ARMS3}[phase]
    for name, exe, over, env in arms:
        if only and name not in only:
            continue
        run_arm(name, exe, over, env, needle=(phase != "phase1"))
    print(f"{phase.upper()} DONE", flush=True)
