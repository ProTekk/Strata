#!/usr/bin/env python3
"""Phase 2 deep gate: fp16 GDN state at depth - needle recall + long-generation drift.

Boots the fp16 arm, runs needle_bench at 32K/100K x depths 10/50/90, then a 2000-token greedy
generation over a 100K prompt (fp16 recurrent accumulation drift shows up as degradation deep
in a long answer, which the 256-token battery cases would miss). Compares against the fp32
baseline boot on the same drift prompt.
"""
import json, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hq_bench as H

R = Path("/home/jacob/strata-clean-rebase")
OUT = R / "docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs"
PY = R / ".venv/bin/python"


def drift_case(label):
    content = H.prompt("bakery", 100000) + "\n\nWrite a detailed 40-line report about these records, line by line."
    rec, ttft, text, wall = H.stream(H.req(content, 2000))
    row = {"arm": label, "case": "drift100K-2000gen", "tg": rec.get("predicted_per_second"),
           "predicted_n": rec.get("predicted_n"), "accept_pct": None,
           "draft_n": rec.get("draft_n"), "draft_n_accepted": rec.get("draft_n_accepted"),
           "answer_head": text[:200], "answer_tail": text[-300:], "wall_s": round(wall, 1)}
    if row["draft_n"]:
        row["accept_pct"] = round(100.0 * row["draft_n_accepted"] / row["draft_n"], 1)
    # garbage detectors: repetition loops and replacement chars
    tail = text[-300:]
    row["tail_repetition"] = len(set(tail.split())) < 15
    row["replacement_chars"] = text.count("\ufffd")
    with open(OUT / "deep.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: row[k] for k in ("arm", "tg", "predicted_n", "accept_pct", "tail_repetition", "replacement_chars")}), flush=True)
    return row


def main():
    rows = {}
    for label, cfg in (("fp32", R / "strata-ud-iq4_xs-abliterated-turbo4.json"),
                       ("fp16", OUT / "cfg-fp16.json")):
        proc, bt, log = H.boot(f"deep-{label}", cfg, OUT)
        try:
            if label == "fp16":
                nb = subprocess.run([str(PY), str(R / "terminal/tools/needle_bench.py"),
                                     "--lengths", "32k,100k", "--depths", "10,50,90",
                                     "--url", f"http://127.0.0.1:{H.PORT}",
                                     "--out", str(OUT / "needles-fp16.json")],
                                    capture_output=True, text=True, timeout=1800)
                print(nb.stdout[-2000:], flush=True)
                (OUT / "needle-fp16.log").write_text(nb.stdout + nb.stderr)
            rows[label] = drift_case(label)
        finally:
            H.stop(proc)
    print("DEEP_DONE", flush=True)


if __name__ == "__main__":
    main()
