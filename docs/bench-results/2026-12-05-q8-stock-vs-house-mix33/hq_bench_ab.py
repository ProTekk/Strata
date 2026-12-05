#!/usr/bin/env python3
"""HyperQwen-port A/B battery for strata-clean-rebase (single slot, IQ4_XS house rig).

Arms are prepared config JSONs; each round boots every arm in alternating order on port
8091 (gpu_free gate), runs a fixed greedy battery with DISTINCT topics per (case, round)
(conversation-cache suffix reuse would fake tg), records the server's own timings incl.
draft_n/draft_n_accepted, and stops the arm (VRAM gate) before the next.

Usage: hq_bench.py --out receipts.jsonl --rounds 2 --arm base=/path/cfg.json [--arm ...]
Cases: warm (discarded), shallow4K, deep46K, vdeep100K, code, reproduce25K.
"""
import argparse, json, re, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

R = Path("/home/jacob/strata-0226-tq")
PY = Path("/home/jacob/strata-clean-rebase/.venv/bin/python")
SERVER = R / "terminal/serve/server.py"
PORT = 8091

TOPICS = {
    "light": "The lighthouse keeper recorded the weather each hour: wind from the northwest, sea moderate, visibility good. ",
    "harbor": "The harbor master logged the tide tables each dawn: current from the east, swell slight, barometer rising. ",
    "station": "The station master noted the coal deliveries each dusk: wagons from the south, weight full, signals clear. ",
    "observatory": "The astronomer charted the comet's tail each midnight: arc toward the zenith, dust faint, seeing steady. ",
    "bakery": "The baker tallied the flour sacks each morning: grain from the mill, moisture low, ovens hot. ",
    "ferry": "The ferryman counted the crossings each noon: passengers few, river calm, engine warm. ",
    "greenhouse": "The gardener measured the seedbeds each evening: soil damp, lamps dim, vents closed. ",
    "clocktower": "The clockwright wound the escapements each week: brass bright, oil fresh, chimes true. ",
}
CASE_TOPIC = {"shallow4K": ("light", "harbor"), "deep46K": ("station", "observatory"),
              "vdeep100K": ("bakery", "ferry"), "reproduce25K": ("greenhouse", "clocktower")}
CASE_TOKENS = {"shallow4K": 4000, "deep46K": 46000, "vdeep100K": 100000, "reproduce25K": 25000}
GEN = {"shallow4K": 256, "deep46K": 256, "vdeep100K": 256, "code": 512, "reproduce25K": 2200}
CODE = [
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Write a Python decorator that debounces a function by a given delay in seconds, with a docstring and a small test using time.sleep.",
]


def prompt(topic, tokens):
    para = TOPICS[topic]
    return para * (tokens // 22 + 2) + "\n\nSummarize the pattern in these records in two sentences."


def reproduce_prompt(topic, tokens):
    para = TOPICS[topic]
    lines = [f"Line {i:03d}: {para.strip()} Entry {i} verified." for i in range(1, 61)]
    doc = "\n".join(lines)
    filler = para * (tokens // 22)
    return (f"Reference document:\n{doc}\n\nAdditional context:\n{filler}\n\n"
            "Reproduce lines 001 through 060 of the reference document verbatim, one per line.")


def stream(payload):
    payload = dict(payload, stream=True)
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer test"})
    t0 = time.monotonic(); ttft = None; rec = {}; text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            b = line[6:].strip()
            if b == b"[DONE]":
                break
            d = json.loads(b)
            if d.get("timings"):
                rec = d["timings"] if isinstance(d["timings"], dict) else d
            ch = (d.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                if ttft is None:
                    ttft = time.monotonic() - t0
                text.append(piece)
    return rec, ttft, "".join(text), time.monotonic() - t0


def req(content, gen):
    return {"messages": [{"role": "user", "content": content}], "max_tokens": gen,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}


def gpu_free():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip()) < 200
    except ValueError:
        return False


def wait_gate(timeout_s=240):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if gpu_free():
            return True
        time.sleep(3)
    return False


def boot(label, cfgpath, scratch):
    cfg = json.loads(Path(cfgpath).read_text())
    cfg["port"] = PORT
    cfg["log"] = str(scratch / f"server-{label}.log")
    cfg["model_name"] = f"hq-{label}"
    p = scratch / f"cfg-{label}.json"
    p.write_text(json.dumps(cfg, indent=1))
    if not wait_gate():
        raise RuntimeError("GPU not free before boot")
    t0 = time.monotonic()
    proc = subprocess.Popen([str(PY), str(SERVER), "--engine", "strata", "--config", str(p),
                             "--port", str(PORT)], cwd=str(R),
                            stdout=open(scratch / f"server-{label}-stderr.log", "w"), stderr=subprocess.STDOUT)
    while time.monotonic() - t0 < 900:
        if proc.poll() is not None:
            raise RuntimeError(f"{label} exited {proc.returncode}; see {cfg['log']}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return proc, time.monotonic() - t0, cfg["log"]
        except Exception:
            time.sleep(2)
    proc.kill()
    raise TimeoutError(label)


def stop(proc):
    proc.terminate()
    try:
        proc.wait(120)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait()
    if not wait_gate():
        raise RuntimeError("GPU not free after stop")


def boot_receipt(logpath):
    txt = Path(logpath).read_text(errors="replace")
    out = {}
    m = re.findall(r"expert cache (\d+) slots, ([\d.]+) GiB", txt)
    if m:
        out["fill_slots"], out["fill_gib"] = int(m[-1][0]), float(m[-1][1])
    m = re.findall(r"expert cache auto:.*?-> (\d+) slots", txt)
    if m:
        out["auto_slots"] = int(m[-1][0])
    hits = re.findall(r"expert cache ([\d.]+)% hit", txt)
    if hits:
        out["hit_last"] = float(hits[-1])
    return out


def run_case(label, rnd, case, out):
    if case == "code":
        content = CODE[rnd % len(CODE)]
    elif case == "reproduce25K":
        topic = CASE_TOPIC[case][rnd % 2]
        content = reproduce_prompt(topic, CASE_TOKENS[case])
    else:
        topic = CASE_TOPIC[case][rnd % 2]
        content = prompt(topic, CASE_TOKENS[case])
    rec, ttft, text, wall = stream(req(content, GEN[case]))
    row = {"arm": label, "round": rnd, "case": case, "wall_s": round(wall, 2),
           "ttft_s": round(ttft, 2) if ttft else None,
           "tg": rec.get("predicted_per_second"), "pp": rec.get("prompt_per_second"),
           "prompt_n": rec.get("prompt_n"), "predicted_n": rec.get("predicted_n"),
           "draft_n": rec.get("draft_n"), "draft_n_accepted": rec.get("draft_n_accepted"),
           "answer_head": text[:100]}
    if row["draft_n"]:
        row["accept_pct"] = round(100.0 * row["draft_n_accepted"] / row["draft_n"], 1)
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("arm", "round", "case", "tg", "pp", "prompt_n", "accept_pct", "wall_s")}), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--arm", action="append", required=True, help="NAME=/path/cfg.json")
    ap.add_argument("--cases", default="shallow4K,deep46K,vdeep100K,code,reproduce25K")
    a = ap.parse_args()
    arms = [tuple(x.split("=", 1)) for x in a.arm]
    cases = a.cases.split(",")
    scratch = Path(a.out).parent
    scratch.mkdir(parents=True, exist_ok=True)
    rows = []
    for rnd in range(a.rounds):
        order = arms if rnd % 2 == 0 else arms[::-1]
        for label, cfgpath in order:
            print(f"=== boot {label} round {rnd} ===", flush=True)
            proc, bt, log = boot(label, cfgpath, scratch)
            br = boot_receipt(log)
            br.update({"arm": label, "round": rnd, "boot_s": round(bt, 1)})
            with open(a.out, "a") as f:
                f.write(json.dumps(br) + "\n")
            print(json.dumps(br), flush=True)
            # warm throwaway (discarded): distinct topic per boot
            wt = list(TOPICS)[(rnd * len(arms) + arms.index((label, cfgpath))) % len(TOPICS)]
            stream(req(prompt(wt, 1000), 64))
            for case in cases:
                try:
                    rows.append(run_case(label, rnd, case, a.out))
                except Exception as e:
                    print(f"CASE FAIL {label} {case}: {e}", flush=True)
                    with open(a.out, "a") as f:
                        f.write(json.dumps({"arm": label, "round": rnd, "case": case, "error": str(e)}) + "\n")
            # needle recall at 32K (depths 10/50/90): per-boot correctness gate, same as house receipts
            try:
                nb = subprocess.run([str(PY), "/home/jacob/strata-0226-tq/terminal/tools/needle_bench.py",
                                     "--lengths", "32k", "--depths", "10,50,90",
                                     "--url", f"http://127.0.0.1:{PORT}", "--api-key", "test",
                                     "--out", str(scratch / f"needles-{label}-r{rnd}.json")],
                                    capture_output=True, text=True, timeout=1200,
                                    cwd="/home/jacob/strata-0226-tq")
                tail = nb.stdout.strip()[-400:]
                print(f"NEEDLE {label} r{rnd} rc={nb.returncode}: {tail}", flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps({"arm": label, "round": rnd, "case": "needle32k",
                                        "rc": nb.returncode, "needle_tail": tail}) + "\n")
            except Exception as e:
                print(f"NEEDLE FAIL {label} r{rnd}: {e}", flush=True)
            stop(proc)
    # summary
    print("\n=== SUMMARY (medians over rounds) ===", flush=True)
    for label, _ in arms:
        for case in cases:
            sel = [r for r in rows if r["arm"] == label and r["case"] == case and r.get("tg")]
            if not sel:
                continue
            med = lambda k: round(statistics.median([r[k] for r in sel if r.get(k) is not None]), 1)
            print(f"{label:12s} {case:14s} tg={med('tg'):7} pp={med('pp'):8} "
                  f"accept={med('accept_pct') if any(r.get('accept_pct') for r in sel) else '-':>6} "
                  f"wall={med('wall_s')}", flush=True)


if __name__ == "__main__":
    main()
