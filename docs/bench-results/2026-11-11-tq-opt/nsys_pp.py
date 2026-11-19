#!/usr/bin/env python3
"""Task 2 (2026-11-11 tq-opt backlog): one 32K prompt per arm under nsys profile -t cuda,
export cuda_gpu_kern_sum. Configs generated from the DAILY config (ud-iq4_xs-abliterated-turbo4),
exe -> build-parity/strata, --kv swapped, vision dropped (separate process, keeps the trace clean),
port 8090. Same method as bench/results/2026-10-16-turbo-kv-merged backlog #2.

    .venv/bin/python bench/results/2026-11-11-tq-opt/nsys_pp.py --arm turbo2tcq
"""
import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/jacob/strata-tq-port")
R = ROOT / "bench/results/2026-11-11-tq-opt"
PY = ROOT / ".venv/bin/python"
DAILY = ROOT / "strata-ud-iq4_xs-abliterated-turbo4.json"
PORT = 8090
PARA = ("The lighthouse keeper recorded the weather each hour: wind from the northwest, "
        "sea moderate, visibility good. ")
PROMPT = PARA * (32768 // 22 + 2) + "\n\nSummarize the pattern in these records in two sentences."


def arm_config(kv: str) -> Path:
    cfg = json.loads(DAILY.read_text())
    cfg["exe"] = str(ROOT / "build-parity/strata")
    a = cfg["args"]
    a[a.index("--kv") + 1] = kv
    cfg.pop("vision", None)
    cfg["model_name"] = f"nsys-pp-{kv}"
    cfg["log"] = str(R / f"server-nsys-{kv}.log")
    cfg["port"] = PORT
    cfg["reasoning_budget_tokens"] = 512
    p = R / f"cfg-nsys-{kv}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def post(payload, timeout=1800.0):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gpu_free(timeout=180):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        if used.isdigit() and int(used) < 1000:
            return True
        time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="kv tier: turbo4 | turbo2tcq | q4_0 | ...")
    a = ap.parse_args()
    kv = a.arm
    assert gpu_free(), "GPU not free before boot"
    cfg = arm_config(kv)
    rep = R / f"pp_{kv}"
    env = dict(os.environ, STRATA_ENGINE_NICE="0")
    cmd = ["nsys", "profile", "-t", "cuda", "-o", str(rep), "--force-overwrite", "true",
           str(PY), str(ROOT / "serve/server.py"), "--engine", "strata",
           "--config", str(cfg), "--port", str(PORT)]
    print(f"booting {kv} under nsys: {' '.join(cmd[:8])}...", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    row = {"arm": kv, "cfg": str(cfg)}
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 600:
            if proc.poll() is not None:
                raise RuntimeError(f"nsys/server exited rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        else:
            raise TimeoutError("server did not come up under nsys")
        row["boot_s"] = round(time.monotonic() - t0, 1)
        print(f"ready in {row['boot_s']}s; sending 32K prompt", flush=True)
        r = post({"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 1,
                  "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = r.get("timings", {})
        row.update(prompt_n=t.get("prompt_n"), pp=t.get("prompt_per_second"),
                   prompt_ms=t.get("prompt_ms"))
        print(f"prompt_n={row['prompt_n']} pp={row['pp']}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        gpu_free()
    (R / f"pp_{kv}_prompt.json").write_text(json.dumps(row, indent=1))
    reps = sorted(R.glob(f"pp_{kv}.nsys-rep")) + sorted(R.glob(f"pp_{kv}_*.nsys-rep"))
    reps = [p for p in reps if "kernsum" not in p.name]
    assert reps, "no .nsys-rep produced"
    rep_path = reps[-1]
    print(f"exporting {rep_path.name}", flush=True)
    e = subprocess.run(["nsys", "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
                        "--output", str(R / f"pp_{kv}"), str(rep_path)],
                       capture_output=True, text=True, timeout=600)
    print(e.stdout[-500:] if e.stdout else "", e.stderr[-500:] if e.stderr else "", flush=True)
    csvs = sorted(R.glob(f"pp_{kv}*kern_sum*.csv"))
    assert csvs, "kernsum csv not produced"
    print("DONE", csvs[-1], flush=True)


if __name__ == "__main__":
    main()