#!/usr/bin/env python3
"""Phase 2 adoption oracle: fp16 GDN state on REAL house prompts (same 20 OWU prompts as the
vocab oracle). The synthetic battery showed a context split (shallow diverse-vocab answers
lose acceptance-chain compounding; deep copying contexts gain); this measures the net on the
distribution the house actually serves."""
import json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hq_bench as H

R = Path("/home/jacob/strata-clean-rebase")
OUT = R / "docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs"


def main():
    ps = json.loads((OUT / "real_prompts.json").read_text())
    arms = [("base", OUT / "cfg-base-tests.json"), ("fp16", OUT / "cfg-fp16.json")]
    rows = []
    for label, cfg in arms:
        proc, bt, log = H.boot(f"real16-{label}", cfg, OUT)
        try:
            H.stream(H.req(H.prompt("light", 1000), 64))
            for i, content in enumerate(ps):
                rec, ttft, text, wall = H.stream(H.req(content, 256))
                row = {"arm": label, "i": i, "tg": rec.get("predicted_per_second"),
                       "prompt_n": rec.get("prompt_n"), "draft_n": rec.get("draft_n"),
                       "draft_n_accepted": rec.get("draft_n_accepted"), "wall_s": round(wall, 2),
                       "answer_head": text[:80]}
                if row["draft_n"]:
                    row["accept_pct"] = round(100.0 * row["draft_n_accepted"] / row["draft_n"], 1)
                rows.append(row)
                with open(OUT / "fp16-real.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            sel = [r for r in rows if r["arm"] == label and r.get("tg")]
            med = lambda k: round(statistics.median([r[k] for r in sel if r.get(k) is not None]), 1)
            print(f"{label}: real-prompts tg={med('tg')} accept={med('accept_pct')} wall={med('wall_s')} (n={len(sel)})", flush=True)
        finally:
            H.stop(proc)
    print("FP16_REAL_DONE", flush=True)


if __name__ == "__main__":
    main()
