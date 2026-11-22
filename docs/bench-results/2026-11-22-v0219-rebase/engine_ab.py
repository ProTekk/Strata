#!/usr/bin/env python3
"""Same-night engine A/B: v0.2.17+TQ+HQ (old, 0.1.63) vs v0.2.19+TQ+HQ (new, 0.1.65).

House config (turbo4, resident 46 GiB, spec 6, fp16 GDN, rt-hq995, knobs as served),
each arm through its own-era server.py. 2 alternating rounds; per boot: warm,
tg@4096, tg@46080, pp@32K. Provisional receipt (not the 6-boot protocol).
New arm carries 0.2.19's sm_86 default fusions (PF_FUSED_KQ etc.) — the point of the A/B.
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

SCRATCH = Path("/home/jacob/.hermes/cache/scratch/engine-ab-0219")
SCRATCH.mkdir(exist_ok=True)
OLD = Path("/home/jacob/strata-0217-arm")
NEW = Path("/home/jacob/strata-clean-rebase")
LIVE = NEW / "strata-ud-iq4_xs-abliterated-turbo4.json"
OUT = SCRATCH / "ab.jsonl"

PARAGRAPH = ("The lighthouse keeper recorded the weather each hour: wind from the northwest, "
             "sea moderate, visibility good. ")
PARAS_PER_TOKEN = 22


def build_prompt(target_tokens: int) -> str:
    return PARAGRAPH * (target_tokens // PARAS_PER_TOKEN + 2) + "\n\nSummarize the pattern in these records in two sentences."


def stream_ttft(port: int, payload: dict):
    payload = dict(payload, stream=True)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    started = time.monotonic()
    ttft = None
    rec = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            body = line[6:].strip()
            if body == b"[DONE]":
                break
            d = json.loads(body)
            if d.get("timings"):
                rec = d
            if ttft is None:
                ch = (d.get("choices") or [{}])[0]
                delta = (ch.get("delta") or {})
                if delta.get("content") or delta.get("reasoning_content"):
                    ttft = time.monotonic() - started
    return rec, ttft


def make_cfg(arm: str, port: int) -> Path:
    root = OLD if arm == "old" else NEW
    cfg = json.loads(LIVE.read_text())
    cfg["exe"] = str(root / "build/strata")
    cfg["cwd"] = str(root)
    cfg["log"] = str(SCRATCH / f"server-{arm}-r{ROUND}.log")
    cfg["port"] = port
    cfg["model_name"] = f"ab-engine-{arm}"
    cfg["reasoning_budget_tokens"] = 512
    a = cfg["args"]
    for i, x in enumerate(a):
        if isinstance(x, str) and x.startswith(str(NEW)):
            a[i] = x.replace(str(NEW), str(root), 1)
    # vision reader is lazy and never launched by this text-only A/B; keep the existing binary
    v = cfg.get("vision")
    if isinstance(v, dict) and isinstance(v.get("exe"), str):
        v["exe"] = str(NEW / "build-vision-0216/bin/strata-vision")
    # both trees are post-0.2.16 layout
    j = a.index("--expert-profile")
    a[j + 1] = str(root / "terminal/data/expert-profile.bin")
    p = SCRATCH / f"cfg-{arm}-r{ROUND}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def gpu_free() -> bool:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip()) < 200
    except ValueError:
        return False


def wait_gpu_free(timeout=180):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if gpu_free():
            return True
        time.sleep(3)
    return False


def boot(arm: str, port: int):
    root = OLD if arm == "old" else NEW
    server = root / "terminal/serve/server.py"
    cfg = make_cfg(arm, port)
    if not wait_gpu_free():
        raise RuntimeError(f"GPU not free before {arm} boot")
    t0 = time.monotonic()
    proc = subprocess.Popen([str(root / ".venv/bin/python"), str(server), "--engine", "strata",
                             "--config", str(cfg), "--port", str(port)],
                            cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    while time.monotonic() - t0 < 1200:
        if proc.poll() is not None:
            raise RuntimeError(f"{arm} server exited {proc.returncode}; log {cfg['log']}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return proc, time.monotonic() - t0, json.loads(cfg.read_text())["log"]
        except Exception:
            time.sleep(2)
    proc.kill()
    raise TimeoutError(f"{arm} did not come up")


def stop(proc):
    proc.terminate()
    try:
        proc.wait(120)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    time.sleep(8)


def emit(rec):
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def one_boot(arm: str, port: int, round_i: int):
    global ROUND
    ROUND = round_i
    proc, boot_s, log = boot(arm, port)
    try:
        stream_ttft(port, {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8,
                         "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        for depth, gen in ((4096, 128), (46080, 128)):
            rec, ttft = stream_ttft(port, {"messages": [{"role": "user", "content": build_prompt(depth)}],
                                           "max_tokens": gen, "temperature": 0,
                                           "chat_template_kwargs": {"enable_thinking": False}})
            t = rec.get("timings", {})
            emit({"round": round_i, "arm": arm, "case": f"tg@{depth}", "boot_s": round(boot_s, 1),
                  "ttft_s": round(ttft, 3) if ttft else None, "prompt_n": t.get("prompt_n"),
                  "predicted_n": t.get("predicted_n"), "tg": t.get("predicted_per_second"),
                  "pp": t.get("prompt_per_second"), "draft_n": t.get("draft_n"),
                  "draft_n_accepted": t.get("draft_n_accepted")})
        rec, ttft = stream_ttft(port, {"messages": [{"role": "user", "content": build_prompt(32768)}],
                                       "max_tokens": 1, "temperature": 0,
                                       "chat_template_kwargs": {"enable_thinking": False}})
        t = rec.get("timings", {})
        emit({"round": round_i, "arm": arm, "case": "pp@32K", "ttft_s": round(ttft, 3) if ttft else None,
              "prompt_n": t.get("prompt_n"), "pp": t.get("prompt_per_second")})
        keep = []
        try:
            for ln in Path(log).read_text(errors="replace").splitlines():
                low = ln.lower()
                if ("expert cache" in low or "kv turbo" in low or "warning" in low
                        or "speed switches" in low or "prefill plan" in low or "draft head" in low
                        or "conversation" in low and "cache" in low
                        or "vision" in low and ("load" in low or "reader" in low or "reserve" in low)):
                    keep.append(ln[:220])
        except OSError:
            pass
        emit({"round": round_i, "arm": arm, "case": "bootlog", "boot_s": round(boot_s, 1), "lines": keep[:40]})
    finally:
        stop(proc)


def main():
    global ROUND
    # wait for the full build chain (tests + prod + vision)
    bout = NEW / ".git/rebase-progress/build-0219.out"
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5400:
        txt = bout.read_text(errors="replace") if bout.exists() else ""
        if "BUILD-ALL-DONE" in txt:
            break
        f = subprocess.run(["systemctl", "--user", "is-failed", "strata-build-0219.service"],
                           capture_output=True, text=True)
        if f.stdout.strip() in ("failed", "active"):
            # is-failed prints 'failed' only when failed; 'active' while running is fine
            if f.stdout.strip() == "failed":
                print("BUILD UNIT FAILED — aborting A/B", flush=True)
                sys.exit(1)
        time.sleep(15)
    else:
        print("build wait timeout", flush=True)
        sys.exit(1)
    done = set()
    if OUT.exists():
        for ln in OUT.read_text().splitlines():
            try:
                r = json.loads(ln)
                if r.get("case") == "bootlog":
                    done.add((r["arm"], r["round"]))
            except Exception:
                pass
    order = [("old", 8091), ("new", 8092)]
    for round_i in (1, 2):
        for arm, port in (order if round_i == 1 else order[::-1]):
            if (arm, round_i) in done:
                print(f"skip {arm} r{round_i} (already banked)", flush=True)
                continue
            one_boot(arm, port, round_i)
    print("AB COMPLETE", flush=True)


if __name__ == "__main__":
    ROUND = 0
    main()
