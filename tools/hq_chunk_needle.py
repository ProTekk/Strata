#!/usr/bin/env python3
"""Phase 3 discriminator: is the chunk-size GDN hash difference functional or ulp rounding?

Needle recall at 32K (depths 10/50/90) on fp32 boots with --prefill 4096 vs 16384, plus the
STRATA_DBG_NAN finiteness/max-magnitude report the prompt path leaves. If both chunk sizes
recall every needle and the state stays finite with similar magnitude, the hash difference
is kernel-variant rounding (the prefill GDN recurrence picks its variant by chunk T), not a
state-carry bug. If recall drops or magnitudes explode at 4096, the mamba-align bug class is
live on Strata.
"""
import json, re, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hq_bench as H
import hq_chunk_invariance as CI

R = Path("/home/jacob/strata-clean-rebase")
OUT = R / "docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs"
PY = R / ".venv/bin/python"


def run(prefill):
    cfg = CI.arm_cfg(f"needle-{prefill}", prefill, False)
    c = json.loads(cfg.read_text())
    c["env"]["STRATA_DBG_NAN"] = "1"
    cfg.write_text(json.dumps(c, indent=1))
    proc, bt, log = H.boot(f"needle-{prefill}", cfg, OUT)
    try:
        nb = subprocess.run([str(PY), str(R / "terminal/tools/needle_bench.py"),
                             "--lengths", "32k", "--depths", "10,50,90",
                             "--url", f"http://127.0.0.1:{H.PORT}",
                             "--out", str(OUT / f"needles-chunk{prefill}.json")],
                            capture_output=True, text=True, timeout=1200)
        (OUT / f"needle-chunk{prefill}.log").write_text(nb.stdout + nb.stderr)
        print(nb.stdout[-1200:], flush=True)
        txt = Path(log).read_text(errors="replace")
        nan = re.findall(r"GDN state 0 (\d+) non-finite \(max \|x\| ([\d.e+]+)\)", txt)
        print(f"prefill {prefill}: DBG_NAN reports: {nan[-3:]}", flush=True)
        return {"prefill": prefill, "nan": nan[-3:] if nan else [],
                "needles": json.loads((OUT / f"needles-chunk{prefill}.json").read_text())
                if (OUT / f"needles-chunk{prefill}.json").exists() else nb.stdout[-400:]}
    finally:
        H.stop(proc)


def main():
    rows = [run(4096), run(16384)]
    (OUT / "chunk_needle.json").write_text(json.dumps(rows, indent=1))
    print("CHUNK_NEEDLE_DONE", flush=True)


if __name__ == "__main__":
    main()
