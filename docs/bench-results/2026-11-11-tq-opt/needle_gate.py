#!/usr/bin/env python3
"""Needle 6/6 gate for a code change (plan §1.2): boot the daily config on build-parity/strata,
needle 32k+128k depths 10/50/90, stop. Run under systemd-run --user --scope (RAM tier)."""
import json, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT = Path("/home/jacob/strata-tq-port")
R = ROOT / "bench/results/2026-11-11-tq-opt"
PY = ROOT / ".venv/bin/python"
cfg = json.loads((ROOT / "strata-ud-iq4_xs-abliterated-turbo4.json").read_text())
cfg["exe"] = str(ROOT / "build-parity/strata")
cfg.pop("vision", None)
cfg["log"] = str(R / "server-needle-gate.log")
cfg["port"] = 8090
p = R / "cfg-needle-gate.json"
p.write_text(json.dumps(cfg, indent=1))
proc = subprocess.Popen([str(PY), str(ROOT / "serve/server.py"), "--engine", "strata",
                         "--config", str(p), "--port", "8090"], cwd=str(ROOT),
                        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
try:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 900:
        if proc.poll() is not None:
            sys.exit(f"boot failed rc={proc.returncode}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8090/v1/models", timeout=5) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    print(f"ready in {time.monotonic()-t0:.0f}s", flush=True)
    for length in ("32k", "128k"):
        nr = subprocess.run([str(PY), str(ROOT / "tools/needle_bench.py"), "--lengths", length,
                             "--depths", "10,50,90", "--url", "http://127.0.0.1:8090"],
                            capture_output=True, text=True, timeout=7200)
        print(nr.stdout.strip(), flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(90)
    except subprocess.TimeoutExpired:
        proc.kill()