#!/usr/bin/env python3
"""Vanilla control: upstream v0.2.17 vs v0.2.19 (no fork commits), same house pack.
--kv q4_0 (upstream's rotated 4-bit KV, ~turbo4 footprint); no --gdn-state-fp16 (fork-only).
Arms: v0217 (7 default switches), v0219 (13), v0219 with QFUSE=0 LFUSE=0 (11).
One boot each: warm, tg@4096, tg@46080 + boot hit-rate lines."""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, "/home/jacob/.hermes/cache/scratch/engine-ab-0219")
import engine_ab as ab

HERE = Path("/home/jacob/.hermes/cache/scratch/engine-ab-0219")
OUT = HERE / "vanilla.jsonl"
V17 = Path("/home/jacob/strata-0217-vanilla")
V19 = Path("/home/jacob/strata-0219-vanilla")


def run_arm(name: str, root: Path, port: int, env_over: dict):
    cfg = json.loads(ab.LIVE.read_text())
    cfg["exe"] = str(root / "build/strata")
    cfg["cwd"] = str(root)
    cfg["log"] = str(HERE / f"server-{name}.log")
    cfg["port"] = port
    cfg["model_name"] = f"vanilla-{name}"
    cfg["reasoning_budget_tokens"] = 512
    cfg.setdefault("env", {}).update(env_over)
    a = cfg["args"]
    # fork-only args out; upstream q4_0 KV in (closest footprint to turbo4)
    i = a.index("--gdn-state-fp16")
    del a[i]
    a[a.index("--kv") + 1] = "q4_0"
    for i, x in enumerate(a):
        if isinstance(x, str) and x.startswith(str(ab.NEW)):
            a[i] = x.replace(str(ab.NEW), str(root), 1)
    j = a.index("--expert-profile")
    a[j + 1] = str(root / "terminal/data/expert-profile.bin")
    v = cfg.get("vision")
    if isinstance(v, dict):
        v["exe"] = str(ab.NEW / "build-vision-0216/bin/strata-vision")
    p = HERE / f"cfg-{name}.json"
    p.write_text(json.dumps(cfg, indent=1))
    if not ab.wait_gpu_free():
        raise RuntimeError("GPU not free")
    t0 = time.monotonic()
    proc = subprocess.Popen([str(root / ".venv/bin/python"), str(root / "terminal/serve/server.py"),
                             "--engine", "strata", "--config", str(p), "--port", str(port)],
                            cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        up = False
        while time.monotonic() - t0 < 1200:
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited {proc.returncode}; log {cfg['log']}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                    if r.status == 200:
                        up = True
                        break
            except Exception:
                time.sleep(2)
        if not up:
            raise TimeoutError(name)
        boot_s = time.monotonic() - t0
        ab.stream_ttft(port, {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8,
                              "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        for depth, gen in ((4096, 128), (46080, 128)):
            rec, ttft = ab.stream_ttft(port, {"messages": [{"role": "user", "content": ab.build_prompt(depth)}],
                                              "max_tokens": gen, "temperature": 0,
                                              "chat_template_kwargs": {"enable_thinking": False}})
            t = rec.get("timings", {})
            out = {"arm": name, "case": f"tg@{depth}", "boot_s": round(boot_s, 1),
                   "prompt_n": t.get("prompt_n"), "tg": t.get("predicted_per_second"),
                   "pp": t.get("prompt_per_second"), "draft_n": t.get("draft_n"),
                   "draft_n_accepted": t.get("draft_n_accepted")}
            with OUT.open("a") as f:
                f.write(json.dumps(out) + "\n")
            print(json.dumps(out), flush=True)
        for ln in Path(cfg["log"]).read_text(errors="replace").splitlines():
            if "speed switches" in ln or "expert cache " in ln or "hit rate" in ln or "kv " in ln.lower() and "q4" in ln.lower():
                print("BOOT:", ln[:240], flush=True)
    finally:
        ab.stop(proc)


if __name__ == "__main__":
    bout = HERE / "vanilla-builds.out"
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5400:
        if bout.exists() and "VANILLA-BUILDS-DONE" in bout.read_text(errors="replace"):
            break
        if bout.exists() and "Error" in bout.read_text(errors="replace"):
            print("BUILD FAILED — aborting", flush=True)
            sys.exit(1)
        time.sleep(15)
    else:
        print("build wait timeout", flush=True)
        sys.exit(1)
    run_arm("v0217", V17, 8102, {})
    run_arm("v0219", V19, 8103, {})
    run_arm("v0219-qlo", V19, 8104, {"STRATA_QFUSE": "0", "STRATA_LFUSE": "0"})
    print("VANILLA AB COMPLETE", flush=True)
