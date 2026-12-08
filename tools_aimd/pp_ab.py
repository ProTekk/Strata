#!/usr/bin/env python3
"""PP regression A/B (house vs aimd port) + prefill-timing go/no-go probe + deep needles.
Modes: ab (2 alternating rounds), probe (STRATA_PREFILL_TIMING decomposition), deep (262k/1M needles on port).
Receipts: receipts-pp-<arm>-r<N>.jsonl / receipts-probe.jsonl / receipts-deep.jsonl."""
import json, os, signal, subprocess, sys, time, urllib.request

TREE = "/home/jacob/strata-aimd"
HOUSE_CFG = "/home/jacob/strata-0226-tq/strata-qwen4-orca-1m-gpu.json"
R = f"{TREE}/docs/bench-results/2026-12-07-aimd-lookup"
sys.path.insert(0, "/home/jacob/qwen4_fast/tools")
VENV = f"{TREE}/.venv/bin/python"
PORT = 8091
BASE = f"http://127.0.0.1:{PORT}"

ARMS = {
    "house": ("/home/jacob/strata-0226-tq/build/strata", {}, {}),
    "port": (f"{TREE}/build-aimd16/strata", {"spec": "4", "lookup-max-t": "16"}, {"STRATA_LOOKUP_RAMP": "1"}),
}
FILLERS = {
    "A": "The telemetry pipeline aggregates per-host latency samples into rolling windows. Each batch is normalized against the trailing p99 before anomaly scoring. Downstream consumers subscribe to the compressed delta stream and rebuild state lazily. ",
    "B": "Raft consensus elects a leader per term and replicates log entries to a quorum before commit. Followers truncate conflicting suffixes when the leader's prev-log index disagrees. Snapshotting compacts the log so lagging members can catch up without replaying history. ",
    "C": "Sourdough starters thrive on a steady feeding rhythm of flour and water at room temperature. The wild yeast population doubles every few hours while lactic bacteria acidify the dough. Bakers judge readiness by the dome of the rise and the web of bubbles beneath the surface. ",
    "D": "Neutron stars pack a solar mass into a sphere twenty kilometers across, spinning hundreds of times per second. Their magnetic fields channel radiation into lighthouse beams that sweep past Earth as pulses. Timing arrays of millisecond pulsars hunt for the nanohertz gravitational wave background. ",
    "E": "Espresso extraction balances grind size, dose, and water temperature against a nine-bar pump. Channeling ruins the shot when the puck cracks under pressure. ",
    "F": "Topological insulators conduct on their surfaces while the bulk stays insulating, protected by time-reversal symmetry. Edge states spiral around defects without backscattering. ",
    "G": "The Kardashev scale ranks civilizations by the energy they harness, from planetary to stellar to galactic. Waste heat is the unavoidable signature of any such engineering. ",
    "H": "Compilers lower intermediate representations through successive passes, each preserving semantics while exposing optimizations. Register allocation colors the interference graph. ",
}


def evict_model_cache():
    """posix_fadvise(DONTNEED) the big model/pack files so boot pinning starts from free RAM,
    not under page-cache pressure (systemd-oomd killed int8@1M boots twice at the expert-load
    stage). Uniform across arms: every boot re-reads from NVMe (cold-cache, fair)."""
    import ctypes
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    roots = ["/home/jacob/models/qwen4-abli", "/home/jacob/Strata-data/packs/qwen4-orca-trunk40",
             "/home/jacob/Strata-data/mtp/orca-rt-q4_0-dvocab"]
    n = 0
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for f in files:
                p = os.path.join(dirpath, f)
                try:
                    sz = os.path.getsize(p)
                    if sz < 100 << 20:
                        continue
                    fd = os.open(p, os.O_RDONLY)
                    libc.posix_fadvise(fd, 0, 0, 4)  # POSIX_FADV_DONTNEED, whole file
                    os.close(fd)
                    n += 1
                except OSError:
                    pass
    return n


def boot(name, exe, over, env, tag):
    evict_model_cache()
    cfg = json.load(open(HOUSE_CFG))
    cfg["exe"] = exe
    cfg["cwd"] = TREE
    cfg["port"] = PORT
    cfg["model_name"] = f"pp-{name}-{tag}"
    cfg["log"] = f"{R}/server-pp-{name}-{tag}.log"
    cfg.setdefault("env", {}).update(env)
    args = cfg["args"]
    for flag, val in over.items():
        key = f"--{flag}"
        if key in args:
            if val == "":
                pass  # boolean flag already present
            else:
                args[args.index(key) + 1] = val
        else:
            args += [key] if val == "" else [key, val]
    p = f"{R}/cfg-pp-{name}-{tag}.json"
    json.dump(cfg, open(p, "w"), indent=1)
    proc = subprocess.Popen([VENV, "terminal/serve/server.py", "--engine", "strata",
                             "--config", p, "--port", str(PORT), "--host", "127.0.0.1",
                             "--api-key", "test"], cwd=TREE,
                            stdout=open(f"{R}/console-pp-{name}-{tag}.log", "w"),
                            stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
                if json.loads(r.read()).get("loaded"):
                    break
        except Exception:
            pass
        time.sleep(2)
    else:
        raise RuntimeError("never loaded")
    return proc, cfg["log"], time.time() - t0


def stop(proc):
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=90)
    except subprocess.TimeoutExpired:
        proc.kill()
    for _ in range(90):
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        try:
            if int(out.splitlines()[0]) < 200:
                return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("GPU never freed")


def cases(sb, rnd, deep=False):
    sb.case(f"r{rnd}-warmup", "Reply with the single word: ready", 32, "off")
    sb.case(f"r{rnd}-pp2048-cold", sb.exact_filler(2048, FILLERS["A"]), 16, "off")
    sb.case(f"r{rnd}-pp8192-cold", sb.exact_filler(8192, FILLERS["B"]), 16, "off")
    sb.case(f"r{rnd}-pp2048-warm", sb.exact_filler(2048, FILLERS["C"]), 16, "off")
    sb.case(f"r{rnd}-pp32768-cold", sb.exact_filler(32768, FILLERS["D"]), 16, "off")
    sb.case(f"r{rnd}-pp60037-cold", sb.needle_text(60000), 16, "off")
    sb.case(f"r{rnd}-large-edit", sb.LARGE_EDIT_TASK, 1536, "off")
    sb.case(f"r{rnd}-board-edit", sb.PROMPTS_BOARD[3][1], 256, "off")


if __name__ == "__main__":
    import strata_battery as sb
    mode = sys.argv[1]
    if mode == "ab":
        for rnd, order in ((1, ["house", "port"]), (2, ["port", "house"])):
            for name in order:
                exe, over, env = ARMS[name]
                proc, log, boot_s = boot(name, exe, over, env, f"r{rnd}")
                sb.BASE, sb.LOG, sb.OUT, sb.JSONL = BASE, log, R, f"{R}/receipts-pp-{name}-r{rnd}.jsonl"
                print(f"===== PP-AB round {rnd} arm {name} (boot {boot_s:.0f}s) =====", flush=True)
                try:
                    cases(sb, rnd)
                finally:
                    stop(proc)
        print("PP-AB DONE", flush=True)
    elif mode == "probe":
        exe, over, env = ARMS["house"]
        env = dict(env, STRATA_PREFILL_TIMING="1")
        proc, log, boot_s = boot("probe", exe, over, env, "t1")
        sb.BASE, sb.LOG, sb.OUT, sb.JSONL = BASE, log, R, f"{R}/receipts-probe.jsonl"
        print(f"===== PREFILL-TIMING PROBE (boot {boot_s:.0f}s) =====", flush=True)
        try:
            sb.case("warmup", "Reply with the single word: ready", 32, "off")
            for n, key in ((64, "E"), (128, "F"), (284, "G"), (1024, "H"), (2048, "A")):
                sb.case(f"probe-{n}", sb.exact_filler(n, FILLERS[key]), 16, "off")
        finally:
            stop(proc)
        print("PROBE DONE", flush=True)
    elif mode == "deep":
        exe, over, env = ARMS["port"]
        proc, log, boot_s = boot("deep", exe, over, env, "d1")
        sb.BASE, sb.LOG, sb.OUT, sb.JSONL = BASE, log, R, f"{R}/receipts-deep.jsonl"
        print(f"===== DEEP NEEDLES port (boot {boot_s:.0f}s) =====", flush=True)
        try:
            sb.case("warmup", "Reply with the single word: ready", 32, "off")
            sb.case("needle-262k", sb.needle_text(240000), 64, "off")
            sb.case("needle-1m", sb.needle_text(1000000), 64, "off")
        finally:
            stop(proc)
        print("DEEP DONE", flush=True)
