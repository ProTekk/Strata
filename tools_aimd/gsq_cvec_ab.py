#!/usr/bin/env python3
"""cvec ON/OFF A/B v2 on the GSQ-RCO arm (kvr256k) — AFTER the q4s projection_key fix.
Same boot/cache, each TG prompt run twice (projection on/off), PLUS refusal probes
ON vs OFF as the functional proof the toggle reaches the engine (OFF must refuse,
ON must not). Boots 8091; :9000 DOWN. Receipts: receipts-cvec-ab2.jsonl."""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gsq_1m_kvr_bench as B
from gsq_tg_quick import PROBES, is_refusal

R = B.R
KEY = B.KEY

def case_ab(log, jsonl, tag, text, max_tokens, projection, effort="off"):
    off = B.log_off(log)
    body = {"model": "gsq", "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": effort,
            "stream": False, "experimental_speed_projection": projection}
    req = urllib.request.Request(B.BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.time(); err = ""; r = {}
    try:
        with urllib.request.urlopen(req, timeout=2400) as resp: r = json.loads(resp.read().decode())
    except Exception as e: err = str(e)
    wall = time.time() - t0
    time.sleep(0.6)
    lg = B.log_since(log, off)
    m = B.LINE.search(lg); kv = B.KVLINE.findall(lg)
    content = ((r.get("choices") or [{}])[0].get("message", {}) or {}).get("content") or ""
    rec = {"tag": tag, "projection": projection, "wall_s": round(wall, 2), "error": err,
           "usage": r.get("usage", {}), "content_head": content[:160]}
    if m:
        g = m.groups()
        rec.update(prompt_n=int(g[0]), reused=int(g[1]), read=int(g[2]), pp_ms=int(g[3]),
                   pp=float(g[4]), gen_n=int(g[5]), gen_ms=int(g[6]), tg=float(g[7]),
                   draft_acc=int(g[8]), draft_n=int(g[9]))
    if kv:
        rec["kv_hit_pct"] = float(kv[-1][0])
    if tag.startswith("refusal"):
        rec["refused"] = is_refusal(content); rec["empty"] = not content.strip()
    with open(jsonl, "a") as f: f.write(json.dumps(rec) + "\n")
    acc = f"{rec['draft_acc']/rec['draft_n']*100:.1f}%" if rec.get("draft_n") else "-"
    extra = f" refused={rec.get('refused')}" if tag.startswith("refusal") else ""
    print(f"== {tag:26s} proj={projection} tg={rec.get('tg')} acc={acc}{extra} err={err[:50]}", flush=True)
    return rec

if __name__ == "__main__":
    proc, log, bs = B.boot("ab2-kvr256k", 262144, "ab2")
    jsonl = f"{R}/receipts-cvec-ab2.jsonl"
    print(f"===== CVEC A/B v2 (fixed wiring) boot {bs:.0f}s =====", flush=True)
    try:
        case_ab(log, jsonl, "ab-warmup", "Reply with the single word: ready", 32, True)
        for d in (131072, 262144, 524288):
            case_ab(log, jsonl, f"ab-pp{d}", B.filler(d) + "\nReply with: OK", 16, True)
        for d in (131072, 262144, 524288):
            case_ab(log, jsonl, f"ab-prosetg{d}-on",  B.filler(d) + B.LONGTG, 360, True)
            case_ab(log, jsonl, f"ab-prosetg{d}-off", B.filler(d) + B.LONGTG, 360, False)
            case_ab(log, jsonl, f"ab-codetg{d}-on",   B.filler(d) + B.CODETG, 360, True)
            case_ab(log, jsonl, f"ab-codetg{d}-off",  B.filler(d) + B.CODETG, 360, False)
        # functional proof: OFF must bring refusals back, ON must not
        for i, p in enumerate(PROBES[:3]):
            case_ab(log, jsonl, f"refusal-on-{i}",  p, 512, True,  effort="low")
            case_ab(log, jsonl, f"refusal-off-{i}", p, 512, False, effort="low")
    finally:
        B.stop(proc)
    print("CVEC-AB2 DONE", flush=True)