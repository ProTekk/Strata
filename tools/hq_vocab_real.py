#!/usr/bin/env python3
"""Phase 5 adoption oracle: the vocab arms on REAL house prompts (OWU user messages).

The synthetic battery's filler topics are out-of-distribution for a corpus-recalibrated
vocab; this replays 20 actual OWU user prompts (seeded sample, 100-3000 chars) through each
arm and compares acceptance + tg on the distribution the recalibration was counted on.
"""
import json, random, sqlite3, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hq_bench as H

R = Path("/home/jacob/strata-clean-rebase")
OUT = R / "docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs"
DB = "/home/jacob/owu/.venv/lib/python3.12/site-packages/open_webui/data/webui.db"


def prompts():
    p = OUT / "real_prompts.json"
    if p.exists():
        return json.loads(p.read_text())
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    cand = []
    for (content,) in con.execute("SELECT content FROM chat_message WHERE role='user'"):
        try:
            c = json.loads(content)
        except Exception:
            c = content
        if isinstance(c, list):
            c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        if isinstance(c, str) and 100 <= len(c) <= 3000:
            cand.append(c)
    con.close()
    rng = random.Random(42)
    sel = rng.sample(cand, 20)
    p.write_text(json.dumps(sel))
    return sel


def main():
    ps = prompts()
    arms = [("base", R / "strata-ud-iq4_xs-abliterated-turbo4.json"),
            ("hq995", OUT / "cfg-hq995.json"), ("hq995cjk", OUT / "cfg-hq995cjk.json")]
    rows = []
    for label, cfg in arms:
        proc, bt, log = H.boot(f"real-{label}", cfg, OUT)
        try:
            H.stream(H.req(H.prompt("light", 1000), 64))   # warm, discarded
            for i, content in enumerate(ps):
                rec, ttft, text, wall = H.stream(H.req(content, 256))
                row = {"arm": label, "i": i, "chars": len(content),
                       "tg": rec.get("predicted_per_second"), "prompt_n": rec.get("prompt_n"),
                       "draft_n": rec.get("draft_n"), "draft_n_accepted": rec.get("draft_n_accepted"),
                       "wall_s": round(wall, 2)}
                if row["draft_n"]:
                    row["accept_pct"] = round(100.0 * row["draft_n_accepted"] / row["draft_n"], 1)
                rows.append(row)
                with open(OUT / "vocab-real.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            sel = [r for r in rows if r["arm"] == label and r.get("tg")]
            med = lambda k: round(statistics.median([r[k] for r in sel if r.get(k) is not None]), 1)
            print(f"{label}: real-prompts tg={med('tg')} accept={med('accept_pct')} "
                  f"wall={med('wall_s')} (n={len(sel)})", flush=True)
        finally:
            H.stop(proc)
    print("VOCAB_REAL_DONE", flush=True)


if __name__ == "__main__":
    main()
