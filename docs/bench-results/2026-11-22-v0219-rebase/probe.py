#!/usr/bin/env python3
"""Isolate the 0219 deep-tg/acceptance shift: new binary with env overrides.
probeA: STRATA_VERIFY_DEVICE_HITS=0 (device hit planning off)
probeB: STRATA_SM86_PERF=0 (whole sm_86 default table off)
Same house config + cases as the A/B (warm, tg@4096, tg@46080)."""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import engine_ab as ab

OUT = Path(__file__).parent / "probes.jsonl"


def probe(name: str, env_over: dict, port: int, args_over: dict | None = None):
    ab.ROUND = 0
    cfg = json.loads(ab.LIVE.read_text())
    root = ab.NEW
    cfg["exe"] = str(root / "build/strata")
    cfg["cwd"] = str(root)
    cfg["log"] = str(Path(__file__).parent / f"server-{name}.log")
    cfg["port"] = port
    cfg["model_name"] = f"probe-{name}"
    cfg["reasoning_budget_tokens"] = 512
    cfg.setdefault("env", {}).update(env_over)
    a = cfg["args"]
    for flag, val in (args_over or {}).items():
        a[a.index(flag) + 1] = val
    j = a.index("--expert-profile")
    a[j + 1] = str(root / "terminal/data/expert-profile.bin")
    v = cfg.get("vision")
    if isinstance(v, dict):
        v["exe"] = str(root / "build-vision-0216/bin/strata-vision")
    p = Path(__file__).parent / f"cfg-{name}.json"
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
            out = {"probe": name, "case": f"tg@{depth}", "boot_s": round(boot_s, 1),
                   "prompt_n": t.get("prompt_n"), "tg": t.get("predicted_per_second"),
                   "pp": t.get("prompt_per_second"), "draft_n": t.get("draft_n"),
                   "draft_n_accepted": t.get("draft_n_accepted")}
            with OUT.open("a") as f:
                f.write(json.dumps(out) + "\n")
            print(json.dumps(out), flush=True)
        for ln in Path(cfg["log"]).read_text(errors="replace").splitlines():
            if "speed switches" in ln or "expert cache " in ln or "VERIFY_DEVICE_HITS" in ln:
                print("BOOT:", ln[:240], flush=True)
    finally:
        ab.stop(proc)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    if which == "A":
        probe("vdh0", {"STRATA_VERIFY_DEVICE_HITS": "0"}, 8093)
    elif which == "B":
        probe("new6off", {"STRATA_DEQUANT_SIDE": "0", "STRATA_QFUSE": "0", "STRATA_LFUSE": "0",
                          "STRATA_PLE_COMPACT": "0", "STRATA_PLE_COPY_STREAM": "0",
                          "STRATA_VERIFY_DEVICE_HITS": "0"}, 8094)
    elif which == "C":
        # pin the old arm's exact slot count: isolates the 2-slot residency shift
        probe("slots7171", {}, 8095, {"--expert-cache": "7171"})
    elif which == "G":
        probe("qfuse_lfuse_off", {"STRATA_QFUSE": "0", "STRATA_LFUSE": "0"}, 8099)
    elif which == "H":
        probe("dequant_side_off", {"STRATA_DEQUANT_SIDE": "0"}, 8100)
    elif which == "I":
        probe("ple_off", {"STRATA_PLE_COMPACT": "0", "STRATA_PLE_COPY_STREAM": "0"}, 8101)
    elif which == "GHI":
        probe("qfuse_lfuse_off", {"STRATA_QFUSE": "0", "STRATA_LFUSE": "0"}, 8099)
        probe("dequant_side_off", {"STRATA_DEQUANT_SIDE": "0"}, 8100)
        probe("ple_off", {"STRATA_PLE_COMPACT": "0", "STRATA_PLE_COPY_STREAM": "0"}, 8101)
    elif which == "E":
        probe("pin_vdh0", {"STRATA_VERIFY_DEVICE_HITS": "0"}, 8097, {"--expert-cache": "6123"})
    elif which == "F":
        probe("pin_new6off", {"STRATA_DEQUANT_SIDE": "0", "STRATA_QFUSE": "0", "STRATA_LFUSE": "0",
                              "STRATA_PLE_COMPACT": "0", "STRATA_PLE_COPY_STREAM": "0",
                              "STRATA_VERIFY_DEVICE_HITS": "0"}, 8098, {"--expert-cache": "6123"})
    elif which == "EF":
        probe("pin_vdh0", {"STRATA_VERIFY_DEVICE_HITS": "0"}, 8097, {"--expert-cache": "6123"})
        probe("pin_new6off", {"STRATA_DEQUANT_SIDE": "0", "STRATA_QFUSE": "0", "STRATA_LFUSE": "0",
                              "STRATA_PLE_COMPACT": "0", "STRATA_PLE_COPY_STREAM": "0",
                              "STRATA_VERIFY_DEVICE_HITS": "0"}, 8098, {"--expert-cache": "6123"})
    elif which == "D":
        probe("auto6123", {}, 8096, {"--expert-cache": "6123"})
    elif which == "BC":
        probe("new6off", {"STRATA_DEQUANT_SIDE": "0", "STRATA_QFUSE": "0", "STRATA_LFUSE": "0",
                          "STRATA_PLE_COMPACT": "0", "STRATA_PLE_COPY_STREAM": "0",
                          "STRATA_VERIFY_DEVICE_HITS": "0"}, 8094)
        probe("slots7171", {}, 8095, {"--expert-cache": "7171"})
    else:
        probe("sm86off", {"STRATA_SM86_PERF": "0"}, 8094)
    print("PROBE DONE", flush=True)
