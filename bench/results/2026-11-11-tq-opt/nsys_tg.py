#!/usr/bin/env python3
"""Task 8 TG half: nsys with --cuda-graph-trace=node (decode runs in CUDA graphs; plain nsys shows
nothing). One 46K prompt + 128-token generation per arm, export cuda_gpu_kern_sum. Knob via env.
    STRATA_TURBO_FUSE_ROT=0|1 .venv/bin/python .../nsys_tg.py --tag tg_off|tg_on
"""
import argparse, json, os, subprocess, time, urllib.request
from pathlib import Path
ROOT = Path("/home/jacob/strata-tq-port")
R = ROOT / "bench/results/2026-11-11-tq-opt"
PY = ROOT / ".venv/bin/python"
DAILY = ROOT / "strata-ud-iq4_xs-abliterated-turbo4.json"
PORT = 8090
PARA = ("The lighthouse keeper recorded the weather each hour: wind from the northwest, "
        "sea moderate, visibility good. ")
PROMPT = PARA * (46080 // 22 + 2) + "\n\nSummarize the pattern in these records in two sentences."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    cfg = json.loads(DAILY.read_text())
    cfg["exe"] = str(ROOT / "build-parity/strata")
    cfg.pop("vision", None)
    cfg["model_name"] = f"nsys-{a.tag}"
    cfg["log"] = str(R / f"server-{a.tag}.log")
    cfg["port"] = PORT
    p = R / f"cfg-{a.tag}.json"
    p.write_text(json.dumps(cfg, indent=1))
    rep = R / a.tag
    env = dict(os.environ, STRATA_ENGINE_NICE="0")
    cmd = ["nsys", "profile", "-t", "cuda", "--cuda-graph-trace=node", "-o", str(rep),
           "--force-overwrite", "true", str(PY), str(ROOT / "serve/server.py"), "--engine", "strata",
           "--config", str(p), "--port", str(PORT)]
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    row = {"tag": a.tag, "env_fuse": env.get("STRATA_TURBO_FUSE_ROT", "unset")}
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 900:
            if proc.poll() is not None:
                raise RuntimeError(f" exited rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        else:
            raise TimeoutError("boot")
        # warm the cache at depth, then the measured generation
        rec = {}
        for i in range(2):
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                         data=json.dumps({"messages": [{"role": "user", "content": PROMPT}],
                                                          "max_tokens": 128, "temperature": 0,
                                                          "chat_template_kwargs": {"enable_thinking": False}}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                rec = json.loads(r.read())
        t = rec.get("timings", {})
        row.update(prompt_n=t.get("prompt_n"), tg=t.get("predicted_per_second"),
                   drafts=[t.get("draft_n"), t.get("draft_n_accepted")])
        print(f"{a.tag}: tg {row['tg']} drafts {row['drafts']}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(180)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    (R / f"{a.tag}_run.json").write_text(json.dumps(row, indent=1))
    e = subprocess.run(["nsys", "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
                        "--output", str(R / a.tag), str(rep) + ".nsys-rep"],
                       capture_output=True, text=True, timeout=900)
    print(e.stderr[-300:] if e.returncode else "exported", flush=True)

if __name__ == "__main__":
    main()