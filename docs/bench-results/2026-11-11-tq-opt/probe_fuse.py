#!/usr/bin/env python3
"""Task 8 piece 1 engine gate: STRATA_TURBO_FUSE_ROT=0 vs 1 on the daily config (build-parity).
pp@32K (64-tok reply sha + drafts) + pp@250K, 2 rounds alternating, needle 6/6 on the fused arm.
Run under systemd-run --user --scope."""
import argparse, hashlib, json, os, re, subprocess, time, urllib.request
from pathlib import Path
ROOT = Path("/home/jacob/strata-tq-port")
R = ROOT / "bench/results/2026-11-11-tq-opt"
PY = ROOT / ".venv/bin/python"
DAILY = ROOT / "strata-ud-iq4_xs-abliterated-turbo4.json"
PORT = 8090
PARA = ("The lighthouse keeper recorded the weather each hour: wind from the northwest, "
        "sea moderate, visibility good. ")
def build_prompt(n):
    return PARA * (n // 22 + 2) + "\n\nSummarize the pattern in these records in two sentences."
def make_cfg(tag, val):
    cfg = json.loads(DAILY.read_text())
    cfg["exe"] = str(ROOT / "build-parity/strata")
    cfg.pop("vision", None)
    cfg.setdefault("env", {})["STRATA_TURBO_FUSE_ROT"] = val
    cfg["model_name"] = f"fuse-{tag}"
    cfg["log"] = str(R / f"server-fuse-{tag}.log")
    cfg["port"] = PORT
    cfg["reasoning_budget_tokens"] = 512
    p = R / f"cfg-fuse-{tag}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p
def post(payload, timeout=3600.0):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
def drain(timeout=240):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        out = subprocess.run(["pgrep", "-f", f"server[.]py.*{PORT}|strata --serv[e]|strata-visio[n]"],
                             capture_output=True, text=True).stdout.strip()
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        if not out and used.isdigit() and int(used) < 1000:
            return True
        time.sleep(3)
    return False
def one_boot(cfg, tag, rnd, needle):
    log = Path(json.loads(cfg.read_text())["log"])
    ls = log.stat().st_size if log.exists() else 0
    proc = subprocess.Popen([str(PY), str(ROOT / "serve/server.py"), "--engine", "strata",
                             "--config", str(cfg), "--port", str(PORT)], cwd=str(ROOT),
                            env=dict(os.environ, STRATA_ENGINE_NICE="0"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    rows = []
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 900:
            if proc.poll() is not None:
                raise RuntimeError(f"boot failed rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(2)
        else:
            raise TimeoutError("boot timeout")
        post({"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8,
              "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        r = post({"messages": [{"role": "user", "content": build_prompt(32768)}], "max_tokens": 64,
                  "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = r.get("timings", {})
        txt = (r.get("choices") or [{}])[0].get("message", {}).get("content")
        rows.append({"tag": tag, "round": rnd, "case": "pp@32K", "prompt_n": t.get("prompt_n"),
                     "pp": t.get("prompt_per_second"),
                     "drafts": [t.get("draft_n"), t.get("draft_n_accepted")],
                     "text_sha": hashlib.sha256((txt or "").encode()).hexdigest()[:16]})
        print(f"{tag} r{rnd}: pp@32K {rows[-1]['pp']} sha {rows[-1]['text_sha']}", flush=True)
        r = post({"messages": [{"role": "user", "content": build_prompt(250000)}], "max_tokens": 1,
                  "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = r.get("timings", {})
        rows.append({"tag": tag, "round": rnd, "case": "pp@250K", "prompt_n": t.get("prompt_n"),
                     "pp": t.get("prompt_per_second")})
        print(f"{tag} r{rnd}: pp@250K {rows[-1]['pp']}", flush=True)
        if needle:
            for length in ("32k", "128k"):
                nr = subprocess.run([str(PY), str(ROOT / "tools/needle_bench.py"), "--lengths", length,
                                     "--depths", "10,50,90", "--url", f"http://127.0.0.1:{PORT}"],
                                    capture_output=True, text=True, timeout=7200)
                rows.append({"tag": tag, "round": rnd, "case": f"needle@{length}",
                             "needle": nr.stdout.strip().splitlines()})
                print(f"{tag} r{rnd}: needle@{length} done", flush=True)
        return rows
    finally:
        proc.terminate()
        try:
            proc.wait(90)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        txt = log.read_text(errors="replace")[ls:]
        for row in rows:
            row["fuse_lines"] = [l.strip()[:140] for l in txt.splitlines() if "fuse" in l.lower()][:3]
        drain()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = [("fuse0", make_cfg("fuse0", "0"), False), ("fuse1", make_cfg("fuse1", "1"), True)]
    out = Path(a.out).resolve()
    assert drain(), "drain failed"
    with open(out, "a") as f:
        for r in range(1, a.rounds + 1):
            order = arms if r % 2 else list(reversed(arms))
            for tag, cfg, needle in order:
                for row in one_boot(cfg, tag, r, needle and r == 1):
                    f.write(json.dumps(row) + "\n"); f.flush()
    rows = [json.loads(l) for l in open(out)]
    import statistics
    print("\n=== summary ===")
    for case in ("pp@32K", "pp@250K"):
        for tag, _, _ in arms:
            vals = [x["pp"] for x in rows if x["tag"] == tag and x["case"] == case and x.get("pp")]
            print(f"{case} {tag}: {vals} median {statistics.median(vals):.1f}" if vals else f"{case} {tag}: -")
    for tag, _, _ in arms:
        print(tag, "sha:", sorted({x.get("text_sha") for x in rows if x["tag"] == tag and x.get("text_sha")}))
if __name__ == "__main__":
    main()