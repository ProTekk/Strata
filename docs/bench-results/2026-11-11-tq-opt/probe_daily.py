#!/usr/bin/env python3
"""Task 5 re-A/B on the merged tree (2026-11-11 tq-opt backlog): STRATA_ATTN_DAILY=1 (the
house config env, base) vs =0, on the DAILY ud-iq4_xs-abliterated-turbo4 config shape.
Protocol = tools/knob_probe.py / the 10/17 receipt: alternating boots, 3 rounds, tg@46080 x2
per boot (warm, max_tokens 256, temp 0, thinking off), reply-text sha + draft counters per run,
expert-cache hit % from the serve log. exe -> build-parity/strata; vision dropped from the
generated configs (irrelevant to decode attention, keeps boot/drain deterministic).

    .venv/bin/python bench/results/2026-11-11-tq-opt/probe_daily.py --rounds 3 \
        --out bench/results/2026-11-11-tq-opt/daily_ab.jsonl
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
PROMPT = PARA * (46080 // 22 + 2) + "\n\nSummarize the pattern in these records in two sentences."


def make_cfg(tag: str, daily_val: str) -> Path:
    cfg = json.loads(DAILY.read_text())
    cfg["exe"] = str(ROOT / "build-parity/strata")
    cfg.pop("vision", None)
    # Measurement shape (2026-11-11): ONLY deviation from the daily config is vram-reserve 512 -> 896
    # (the house-adopted value; 512 overcommits the card on fresh boots, #2065, engine asks 832).
    # The 0-GiB RAM tier seen in early probes was NOT the config: Hermes wraps background jobs in a
    # 4-GiB memory cgroup scope, so the engine clamped the budget to 0. The probe now runs under
    # `systemd-run --user --scope` (unlimited memory.max) - see README. pcie-frac stays at the daily
    # 0.00 (Jacob's daily serve pins 46 GiB of RAM experts with it).
    a = cfg["args"]
    a[a.index("--vram-reserve-mib") + 1] = "896"
    cfg.setdefault("env", {})["STRATA_ATTN_DAILY"] = daily_val
    cfg["model_name"] = f"daily-ab-{tag}"
    cfg["log"] = str(R / f"server-ab-{tag}.log")
    cfg["port"] = PORT
    p = R / f"cfg-ab-{tag}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def post(payload, timeout=1800.0):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def drain(timeout=180):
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


def one_boot(cfg: Path, tag: str, round_i: int):
    log = Path(json.loads(cfg.read_text())["log"])
    log_start = log.stat().st_size if log.exists() else 0
    env = dict(os.environ, STRATA_ENGINE_NICE="0")
    proc = subprocess.Popen([str(PY), str(ROOT / "serve/server.py"), "--engine", "strata",
                             "--config", str(cfg), "--port", str(PORT)],
                            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    row = {"tag": tag, "round": round_i}
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 600:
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
        row["boot_s"] = round(time.monotonic() - t0, 1)
        post({"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8,
              "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        tgs, texts, drafts = [], [], []
        for i in range(2):
            r = post({"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 256,
                      "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
            t = r.get("timings", {})
            tgs.append(t.get("predicted_per_second"))
            drafts.append([t.get("draft_n"), t.get("draft_n_accepted")])
            texts.append((r.get("choices") or [{}])[0].get("message", {}).get("content"))
        row["tg"] = tgs
        row["drafts"] = drafts
        row["text_sha"] = [hashlib.sha256((x or "").encode()).hexdigest()[:16] for x in texts]
        row["prompt_n"] = (r.get("timings", {}).get("prompt_n"))
        print(f"{tag} r{round_i}: tg {tgs} drafts {drafts} sha {row['text_sha']}", flush=True)
        return row
    finally:
        proc.terminate()
        try:
            proc.wait(90)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        txt = log.read_text(errors="replace")[log_start:]
        hits = re.findall(r"expert cache hit rate: ([\d.]+)%", txt)
        row["hit_pct"] = hits[-3:] if hits else []
        row["daily_lines"] = [l.strip()[:160] for l in txt.splitlines()
                              if re.search(r"daily|attn_chunk|merge_v2", l, re.I)][:4]
        drain()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = [("base", make_cfg("base", "1")), ("daily0", make_cfg("daily0", "0"))]
    out = Path(a.out).resolve()
    assert drain(), "drain failed before first boot"
    with open(out, "a") as f:
        for r in range(1, a.rounds + 1):
            order = arms if r % 2 else list(reversed(arms))
            for tag, cfg in order:
                row = one_boot(cfg, tag, r)
                f.write(json.dumps(row) + "\n")
                f.flush()
    rows = [json.loads(l) for l in open(out)]
    print("\n=== summary ===")
    for tag, _ in arms:
        mine = [x for x in rows if x["tag"] == tag][-a.rounds:]
        tgs = [t for x in mine for t in x["tg"] if t]
        if tgs:
            print(f"{tag:8s} tg mean {sum(tgs)/len(tgs):6.2f}  vals {[round(t,1) for t in tgs]}")
        shas = {s for x in mine for s in x.get("text_sha", [])}
        print(f"{tag:8s} text hashes: {sorted(shas)}  drafts: {[x.get('drafts') for x in mine]}")


if __name__ == "__main__":
    main()