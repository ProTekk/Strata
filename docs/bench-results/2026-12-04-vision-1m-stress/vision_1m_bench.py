#!/usr/bin/env python3
"""1M-context stress: vision CPU vs GPU, native 1M (no rope flags), tq/0226 engine, orca pack.
Cases: shallow4K, deep46K, vdeep200K, code, img-small, img-large. Needles: 262k x depths
10/50/90 every round + a ~1M (1000k) depth-50 needle in round 0 (the definitive native-1M
proof on the abliterated pack). Fresh image variants + model names per bench (no cache resume).
2 rounds, alternating boot order, GPU-free gates.
"""
import argparse, base64, json, statistics, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, "/home/jacob/strata-0226-tq/docs/bench-results/2026-12-04-upstream-0226-tq-vs-house")
import hq_bench_ab as H

BD = Path(__file__).resolve().parent
PY = H.PY
IMG_QUESTION = ["Describe this image precisely: what shapes, colors, and text do you see?",
                "List every shape, color and piece of text visible in this image, precisely."]

def img_payload(path, rnd):
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    return {"messages": [{"role": "user", "content": [
        {"type": "text", "text": IMG_QUESTION[rnd % 2]},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}],
        "max_tokens": 300, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}

def vram():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try: return int(r.stdout.strip())
    except ValueError: return None

def run_case(label, rnd, case, out):
    if case.startswith("img-"):
        payload = img_payload(BD / f"{case.split('-')[1]}-r{rnd}.png", rnd)
    elif case == "code":
        payload = H.req(H.CODE[rnd % len(H.CODE)], H.GEN["code"])
    elif case == "vdeep200K":
        topic = H.CASE_TOPIC["vdeep100K"][rnd % 2]
        payload = H.req(H.prompt(topic, 200000), 256)
    else:
        topic = H.CASE_TOPIC[case][rnd % 2]
        payload = H.req(H.prompt(topic, H.CASE_TOKENS[case]), H.GEN[case])
    rec, ttft, text, wall = H.stream(payload)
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
    print(json.dumps({k: row[k] for k in ("arm", "round", "case", "tg", "pp", "prompt_n", "ttft_s", "wall_s")}), flush=True)
    return row

def needles(label, rnd, lengths, depths, out):
    tag = f"needles-{label}-r{rnd}-{lengths.replace(',','_')}"
    try:
        nb = subprocess.run([str(PY), "/home/jacob/strata-rebase-0225/terminal/tools/needle_bench.py",
                             "--lengths", lengths, "--depths", depths,
                             "--url", f"http://127.0.0.1:{H.PORT}", "--api-key", "test",
                             "--out", str(BD / f"{tag}.json")],
                            capture_output=True, text=True, timeout=2400,
                            cwd="/home/jacob/strata-rebase-0225")
        res = json.loads((BD / f"{tag}.json").read_text()) if (BD / f"{tag}.json").exists() else []
        row = {"arm": label, "round": rnd, "case": f"needle-{lengths}", "rc": nb.returncode,
               "found": sum(bool(n.get("found")) for n in res), "n": len(res),
               "detail": [(n.get("length"), n.get("depth"), n.get("found"),
                           round(n.get("prompt_tokens", 0) / max(n.get("seconds", 1), 0.1))) for n in res]}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    except Exception as e:
        print(f"NEEDLE FAIL {label} {lengths}: {e}", flush=True)
        with open(out, "a") as f:
            f.write(json.dumps({"arm": label, "round": rnd, "case": f"needle-{lengths}", "error": str(e)}) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--arm", action="append", required=True)
    a = ap.parse_args()
    arms = [tuple(x.split("=", 1)) for x in a.arm]
    cases = ["shallow4K", "deep46K", "vdeep200K", "code", "img-small", "img-large"]
    scratch = Path(a.out).parent
    rows = []
    for rnd in range(a.rounds):
        order = arms if rnd % 2 == 0 else arms[::-1]
        for label, cfgpath in order:
            print(f"=== boot {label} round {rnd} ===", flush=True)
            proc, bt, log = H.boot(label, cfgpath, scratch)
            br = H.boot_receipt(log)
            br.update({"arm": label, "round": rnd, "boot_s": round(bt, 1), "vram_mib": vram()})
            txt = Path(log).read_text(errors="replace")
            rl = [l for l in txt.splitlines() if "strata-vision:" in l]
            br["reader"] = rl[-1][:160] if rl else "?"
            wl = [l for l in txt.splitlines() if "LOW" in l or "rope" in l.lower() or "context" in l.lower()]
            br["warnings"] = wl[-3:]
            with open(a.out, "a") as f:
                f.write(json.dumps(br) + "\n")
            print(json.dumps(br), flush=True)
            wt = list(H.TOPICS)[(rnd * len(arms) + arms.index((label, cfgpath))) % len(H.TOPICS)]
            H.stream(H.req(H.prompt(wt, 1000), 64))
            H.stream(img_payload(BD / "warm.png", rnd))
            for case in cases:
                try:
                    rows.append(run_case(label, rnd, case, a.out))
                except Exception as e:
                    print(f"CASE FAIL {label} {case}: {e}", flush=True)
                    with open(a.out, "a") as f:
                        f.write(json.dumps({"arm": label, "round": rnd, "case": case, "error": str(e)}) + "\n")
            needles(label, rnd, "262k", "10,50,90", a.out)
            if rnd == 0:
                needles(label, rnd, "1000k", "50", a.out)
            H.stop(proc)
    print("\n=== SUMMARY (medians over rounds) ===", flush=True)
    for label, _ in arms:
        for case in cases:
            sel = [r for r in rows if r["arm"] == label and r["case"] == case and (r.get("tg") or r.get("ttft_s"))]
            if not sel:
                continue
            def med(k):
                vals = [r[k] for r in sel if r.get(k) is not None]
                return round(statistics.median(vals), 2) if vals else None
            print(f"{label:6s} {case:12s} tg={med('tg')} pp={med('pp')} ttft={med('ttft_s')} wall={med('wall_s')}", flush=True)

if __name__ == "__main__":
    main()
