#!/usr/bin/env python3
"""Two-slot concurrency test on huihui IQ3_S (single 3090).

Boot 1: parallel=2 + --batch-mtp; Boot 2: parallel=2 alone.
Per boot: solo 8K baseline, concurrent 2x8K (distinct topics), mixed 46K+4K.
Measures per-stream tg, aggregate, wall, TTFT; checks answer isolation.
"""
import json, subprocess, sys, threading, time, urllib.request
from pathlib import Path

R = Path("/home/jacob/strata-clean-rebase")
S = Path("/home/jacob/.hermes/cache/scratch/slot-test-1119")
S.mkdir(exist_ok=True)
OUT = S / "slots.jsonl"
BASE = json.loads((R / "strata-huihui-iq3_s-turbo4.json").read_text())
PY = R / ".venv/bin/python"
SERVER = R / "terminal/serve/server.py"
PORT = 8093

TOPICS = {
    "light": ("The lighthouse keeper recorded the weather each hour: wind from the northwest, "
              "sea moderate, visibility good. ", "lighthouse keeper's weather records"),
    "harbor": ("The harbor master logged the tide tables each dawn: current from the east, "
               "swell slight, barometer rising. ", "harbor master's tide tables"),
    "station": ("The station master noted the coal deliveries each dusk: wagons from the south, "
                "weight full, signals clear. ", "station master's coal deliveries"),
}


def prompt(topic: str, tokens: int) -> str:
    para, _ = TOPICS[topic]
    return para * (tokens // 22 + 2) + f"\n\nSummarize the pattern in these records in two sentences."


def stream(port: int, payload: dict):
    payload = dict(payload, stream=True)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    rec = {}
    text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            b = line[6:].strip()
            if b == b"[DONE]":
                break
            d = json.loads(b)
            if d.get("timings"):
                rec = d
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                if ttft is None:
                    ttft = time.monotonic() - t0
                text.append(piece)
    return rec, ttft, "".join(text), time.monotonic() - t0


def req(topic, tokens, gen=256):
    return {"messages": [{"role": "user", "content": prompt(topic, tokens)}],
            "max_tokens": gen, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}


def emit(rec):
    with OUT.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:260], flush=True)


def gpu_free():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip()) < 200
    except ValueError:
        return False


def boot(name: str, batch_mtp: bool):
    cfg = dict(BASE)
    cfg["parallel"] = 2
    cfg["args"] = list(BASE["args"]) + (["--batch-mtp"] if batch_mtp else [])
    cfg["port"] = PORT
    cfg["log"] = str(S / f"server-{name}.log")
    cfg["model_name"] = f"ab-slots-{name}"
    cfg["reasoning_budget_tokens"] = 512
    p = S / f"cfg-{name}.json"
    p.write_text(json.dumps(cfg, indent=1))
    t0 = time.monotonic()
    while not gpu_free():
        time.sleep(3)
    proc = subprocess.Popen([str(PY), str(SERVER), "--engine", "strata", "--config", str(p),
                             "--port", str(PORT)], cwd=str(R),
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    while time.monotonic() - t0 < 1200:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited {proc.returncode}; see {cfg['log']}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return proc, time.monotonic() - t0, cfg["log"]
        except Exception:
            time.sleep(2)
    proc.kill()
    raise TimeoutError(name)


def stop(proc):
    proc.terminate()
    try:
        proc.wait(120)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    time.sleep(8)


def concurrent(name, case, specs):
    results = {}
    def run(i, topic, tokens):
        rec, ttft, text, wall = stream(PORT, req(topic, tokens))
        results[i] = (rec, ttft, text, wall, topic)
    t0 = time.monotonic()
    threads = [threading.Thread(target=run, args=(i, t, n)) for i, (t, n) in enumerate(specs)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall_all = time.monotonic() - t0
    tgs = []
    for i, (rec, ttft, text, wall, topic) in sorted(results.items()):
        t = rec.get("timings", {})
        tg = t.get("predicted_per_second")
        tgs.append(tg or 0)
        _, label = TOPICS[topic]
        own = label.split()[0] in text.lower()
        emit({"boot": name, "case": case, "stream": i, "topic": topic, "prompt_n": t.get("prompt_n"),
              "tg": tg, "pp": t.get("prompt_per_second"), "ttft_s": round(ttft, 2) if ttft else None,
              "wall_s": round(wall, 1), "draft_n": t.get("draft_n"),
              "draft_n_accepted": t.get("draft_n_accepted"), "answer_mentions_own_topic": own,
              "answer_head": text[:90]})
    emit({"boot": name, "case": case, "stream": "ALL", "aggregate_tg": round(sum(tgs), 1),
          "wall_all_s": round(wall_all, 1)})


def bootlog(name, log, boot_s):
    keep = []
    for ln in Path(log).read_text(errors="replace").splitlines():
        low = ln.lower()
        if any(k in low for k in ("expert cache", "batch", "slot", "parallel", "warning", "resident ram mode")):
            keep.append(ln[:240])
    emit({"boot": name, "case": "bootlog", "boot_s": round(boot_s, 1), "lines": keep[:40]})


def main():
    for name, bmtp in (("bmtp", True), ("nobmtp", False)):
        proc, boot_s, log = boot(name, bmtp)
        try:
            stream(PORT, req("light", 512, 8))     # warm
            rec, ttft, text, wall = stream(PORT, req("light", 8192))
            t = rec.get("timings", {})
            emit({"boot": name, "case": "solo8K", "tg": t.get("predicted_per_second"),
                  "pp": t.get("prompt_per_second"), "prompt_n": t.get("prompt_n"),
                  "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                  "wall_s": round(wall, 1)})
            concurrent(name, "dup8K", [("light", 8192), ("harbor", 8192)])
            concurrent(name, "mixed46K+4K", [("station", 46080), ("harbor", 4096)])
            bootlog(name, log, boot_s)
        finally:
            stop(proc)
    print("SLOT TEST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
