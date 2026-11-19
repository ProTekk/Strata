#!/usr/bin/env python3
"""Model A/B: huihui IQ3_S vs UD IQ4_XS (both abliterated Qwen3.8-Flash-Next).

Same engine (build/strata 0.1.62+TQ), same server.py, mirrored configs.
2 alternating rounds; per boot: warm, tg@4096(128), tg@46080(128), pp@32K(1),
needle@32k (best-effort). Boot receipts capture expert counts / PLE / warnings.
"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

R = Path("/home/jacob/strata-clean-rebase")
S = Path("/home/jacob/.hermes/cache/scratch/model-ab-1119")
S.mkdir(exist_ok=True)
OUT = S / "ab.jsonl"
CFG = {"iq4": R / "strata-ud-iq4_xs-abliterated-turbo4.json",
       "iq3": R / "strata-huihui-iq3_s-turbo4.json"}
PORT = {"iq4": 8091, "iq3": 8092}
PY = R / ".venv/bin/python"
SERVER = R / "terminal/serve/server.py"
NEEDLE = R / "terminal/tools/needle_bench.py"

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


def make_cfg(arm: str, port: int, round_i: int) -> Path:
    cfg = json.loads(CFG[arm].read_text())
    cfg["port"] = port
    cfg["log"] = str(S / f"server-{arm}-r{round_i}.log")
    cfg["model_name"] = f"ab-{arm}"
    cfg["reasoning_budget_tokens"] = 512
    p = S / f"cfg-{arm}-r{round_i}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def gpu_free() -> bool:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip()) < 200
    except ValueError:
        return False


def wait_gpu_free(timeout=120):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if gpu_free():
            return True
        time.sleep(3)
    return False


def boot(arm: str, port: int, round_i: int):
    cfg = make_cfg(arm, port, round_i)
    if not wait_gpu_free():
        raise RuntimeError(f"GPU not free before {arm} boot")
    t0 = time.monotonic()
    proc = subprocess.Popen([str(PY), str(SERVER), "--engine", "strata",
                             "--config", str(cfg), "--port", str(port)],
                            cwd=str(R), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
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
    print(json.dumps(rec)[:300], flush=True)


def one_boot(arm: str, round_i: int):
    port = PORT[arm]
    proc, boot_s, log = boot(arm, port, round_i)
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
        try:
            r = subprocess.run([str(PY), str(NEEDLE), "--lengths", "32k", "--depths", "10,50,90",
                                "--url", f"http://127.0.0.1:{port}"],
                               capture_output=True, text=True, timeout=1500)
            emit({"round": round_i, "arm": arm, "case": "needle@32k",
                  "needle": r.stdout.strip().splitlines()[-30:], "rc": r.returncode})
        except Exception as e:
            emit({"round": round_i, "arm": arm, "case": "needle@32k", "error": str(e)})
        keep = []
        try:
            for ln in Path(log).read_text(errors="replace").splitlines():
                low = ln.lower()
                if ("expert cache" in low or "resident ram" in low or "warning" in low
                        or "ple" in low or "prefill plan: chunk" in low or "hit rate" in low):
                    keep.append(ln[:240])
        except OSError:
            pass
        emit({"round": round_i, "arm": arm, "case": "bootlog", "boot_s": round(boot_s, 1), "lines": keep[:50]})
    finally:
        stop(proc)


def main():
    done = set()
    if OUT.exists():
        for ln in OUT.read_text().splitlines():
            try:
                r = json.loads(ln)
                if r.get("case") == "bootlog":
                    done.add((r["arm"], r["round"]))
            except Exception:
                pass
    for round_i, order in ((1, ["iq4", "iq3"]), (2, ["iq3", "iq4"])):
        for arm in order:
            if (arm, round_i) in done:
                print(f"skip {arm} r{round_i} (banked)", flush=True)
                continue
            one_boot(arm, round_i)
    print("MODEL AB COMPLETE", flush=True)


if __name__ == "__main__":
    main()
