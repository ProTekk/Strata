#!/usr/bin/env python3
"""Task 7 (2026-11-11 tq-opt backlog): CUDA prompt host-write DMA A/B. STRATA_KV_HOST_DMA=1
(append writes stage+pool only, kv_unstage_to_host bulk-copies stage->host) vs off, turbo4,
plus a same-day q4_0 control. PP at 32K/250K (the prompt path is where the knob lives; decode's
per-token host writes are untouched). Reply sha + draft counters on the 32K case (64 tokens),
needle 6/6 on the dma1 arm (the changed path). Measurement shape = the v31 shape (reserve 896,
--pcie-frac dropped), same as probe_daily.py. 2 rounds, alternating order.

    .venv/bin/python bench/results/2026-11-11-tq-opt/probe_dma.py --rounds 2 \
        --out bench/results/2026-11-11-tq-opt/dma_ab.jsonl
"""
import argparse
import hashlib
import json
import os
import re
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


def build_prompt(n):
    return PARA * (n // 22 + 2) + "\n\nSummarize the pattern in these records in two sentences."


def make_cfg(tag: str, kv: str, dma: str) -> Path:
    cfg = json.loads(DAILY.read_text())
    cfg["exe"] = str(ROOT / "build-parity/strata")
    cfg.pop("vision", None)
    a = cfg["args"]
    a[a.index("--kv") + 1] = kv
    a[a.index("--vram-reserve-mib") + 1] = "896"   # only deviation from the daily shape (see probe_daily.py)
    cfg.setdefault("env", {})["STRATA_KV_HOST_DMA"] = dma
    cfg["model_name"] = f"dma-ab-{tag}"
    cfg["log"] = str(R / f"server-dma-{tag}.log")
    cfg["port"] = PORT
    cfg["reasoning_budget_tokens"] = 512
    p = R / f"cfg-dma-{tag}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def post(payload, timeout=3600.0):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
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


def one_boot(cfg: Path, tag: str, round_i: int, needle: bool):
    log = Path(json.loads(cfg.read_text())["log"])
    log_start = log.stat().st_size if log.exists() else 0
    env = dict(os.environ, STRATA_ENGINE_NICE="0")
    proc = subprocess.Popen([str(PY), str(ROOT / "serve/server.py"), "--engine", "strata",
                             "--config", str(cfg), "--port", str(PORT)],
                            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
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
        boot_s = round(time.monotonic() - t0, 1)
        post({"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8,
              "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        # pp@32K with a 64-token reply (sha + drafts = the bitwise identity check)
        r = post({"messages": [{"role": "user", "content": build_prompt(32768)}], "max_tokens": 64,
                  "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = r.get("timings", {})
        txt = (r.get("choices") or [{}])[0].get("message", {}).get("content")
        rows.append({"tag": tag, "round": round_i, "case": "pp@32K", "boot_s": boot_s,
                     "prompt_n": t.get("prompt_n"), "pp": t.get("prompt_per_second"),
                     "prompt_ms": t.get("prompt_ms"),
                     "drafts": [t.get("draft_n"), t.get("draft_n_accepted")],
                     "text_sha": hashlib.sha256((txt or "").encode()).hexdigest()[:16]})
        print(f"{tag} r{round_i}: pp@32K {rows[-1]['pp']} prompt_n {rows[-1]['prompt_n']} sha {rows[-1]['text_sha']}", flush=True)
        # pp@250K
        r = post({"messages": [{"role": "user", "content": build_prompt(250000)}], "max_tokens": 1,
                  "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = r.get("timings", {})
        rows.append({"tag": tag, "round": round_i, "case": "pp@250K",
                     "prompt_n": t.get("prompt_n"), "pp": t.get("prompt_per_second"),
                     "prompt_ms": t.get("prompt_ms")})
        print(f"{tag} r{round_i}: pp@250K {rows[-1]['pp']} prompt_n {rows[-1]['prompt_n']}", flush=True)
        if needle:
            for length in ("32k", "128k"):
                nr = subprocess.run([str(PY), str(ROOT / "tools/needle_bench.py"), "--lengths", length,
                                     "--depths", "10,50,90", "--url", f"http://127.0.0.1:{PORT}"],
                                    capture_output=True, text=True, timeout=7200)
                rows.append({"tag": tag, "round": round_i, "case": f"needle@{length}",
                             "needle": nr.stdout.strip().splitlines()})
                print(f"{tag} r{round_i}: needle@{length} done", flush=True)
        return rows
    finally:
        proc.terminate()
        try:
            proc.wait(90)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        txt = log.read_text(errors="replace")[log_start:]
        hits = re.findall(r"expert cache hit rate: ([\d.]+)%", txt)
        for row in rows:
            row["hit_pct"] = hits[-3:] if hits else []
        drain()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = [("dma0", make_cfg("dma0", "turbo4", "0"), False),
            ("dma1", make_cfg("dma1", "turbo4", "1"), True),
            ("q4_0", make_cfg("q4_0", "q4_0", "0"), False)]
    out = Path(a.out).resolve()
    assert drain(), "drain failed before first boot"
    with open(out, "a") as f:
        for r in range(1, a.rounds + 1):
            order = arms if r % 2 else list(reversed(arms))
            for tag, cfg, needle in order:
                for row in one_boot(cfg, tag, r, needle and r == 1):
                    f.write(json.dumps(row) + "\n")
                    f.flush()
    rows = [json.loads(l) for l in open(out)]
    print("\n=== summary (medians) ===")
    import statistics
    for case in ("pp@32K", "pp@250K"):
        line = f"{case:10s}"
        for tag, _, _ in arms:
            vals = [x["pp"] for x in rows if x["tag"] == tag and x["case"] == case and x.get("pp")]
            line += f"  {tag} {statistics.median(vals):8.1f}" if vals else f"  {tag} -"
        print(line)
    for tag, _, _ in arms:
        shas = {x.get("text_sha") for x in rows if x["tag"] == tag and x.get("text_sha")}
        print(f"{tag:6s} 32K reply hashes: {sorted(shas)}")


if __name__ == "__main__":
    main()