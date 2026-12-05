#!/usr/bin/env python3
"""KL panel: house Mix-33G (ref) vs stock Q8_0, teacher-forced top-20 logprobs.
Adapted from the strata-ops model_kl.py: both arms fixed --expert-cache 4000,
adapt off, prompt-cache off, ROUTE_RESIDENT=0, pcie-frac 0 (determinism).
Tokenizers verified byte-identical (md5 vocab.json match). Fresh scratch dir.
Usage: .venv/bin/python kl_panel.py make|run|compare [texts]"""
import json, os, subprocess, sys, time
from pathlib import Path

R = Path("/home/jacob/strata-0226-tq")
D = Path(__file__).parent
S = Path("/home/jacob/.hermes/cache/scratch/kl-q8-house-0228")
S.mkdir(exist_ok=True)
sys.path.insert(0, str(R / "tools"))
sys.path.insert(0, str(R / "terminal" / "tools"))
import kv_kl_panel as P

P.S = S
P.TOKENIZER = Path.home() / "Strata-data/packs/qwen4-orca-trunk40/tokenizer"
P.ENGINE = R / "build/strata"
P.REF = "house"
P.ARMS = ["q8"]
CFG = {"house": D / "cfg-house.json", "q8": D / "cfg-q8.json"}


def arm_args(cfg: dict) -> list[str]:
    a = list(cfg["args"])
    i = a.index("--expert-cache")
    a[i + 1] = "4000"
    if "--pcie-frac" in a:
        a[a.index("--pcie-frac") + 1] = "0"
    else:
        a += ["--pcie-frac", "0"]
    return a + ["--adapt-swaps", "0", "--adapt-every", "0", "--prompt-cache", "0"]


def run(texts):
    for kind in texts:
        n = P.TEXTS[kind]
        ids = (S / f"{kind}.ids").read_text()
        for arm in [P.REF] + P.ARMS:
            out = S / f"{kind}-{arm}.logpos"
            if out.exists():
                why = P.validate(out, kind, n)
                if why is None:
                    print(f"{kind}/{arm}: banked", flush=True)
                    continue
                print(f"{kind}/{arm}: rejected ({why}); rerun", flush=True)
                out.unlink()
            cfg = json.loads(CFG[arm].read_text())
            args = arm_args(cfg)
            env = dict(os.environ)
            env["PATH"] = os.pathsep.join(cfg.get("lib_dirs", [])) + os.pathsep + env.get("PATH", "")
            env.update(cfg.get("env", {}))
            env["STRATA_ROUTE_RESIDENT"] = "0"
            env["STRATA_LOGPOS"] = str(out)
            env["STRATA_LOGPOS_TOPK"] = str(P.TOPK)
            cmd = [str(P.ENGINE), *args, "--serve", "--short-read", str(n + 64)]
            log_path = S / f"{kind}-{arm}.log"
            t0 = time.monotonic()
            with open(log_path, "w") as log:
                try:
                    r = subprocess.run(cmd, input=f"GEN 1 {ids}\nQUIT\n".encode(),
                                       cwd=cfg.get("cwd", str(R)), stdout=log,
                                       stderr=subprocess.STDOUT, env=env, timeout=7200)
                except subprocess.TimeoutExpired:
                    out.unlink(missing_ok=True)
                    raise SystemExit(f"{kind}/{arm}: timeout - see {log_path}")
            print(f"{kind} {arm}: exit {r.returncode} in {time.monotonic() - t0:.0f}s", flush=True)
            err = next((l for l in log_path.read_text().splitlines() if l.startswith("ERR ")), None)
            if err or r.returncode != 0:
                out.unlink(missing_ok=True)
                raise SystemExit(f"{kind}/{arm}: {err or f'exit {r.returncode}'} - see {log_path}")
            why = P.validate(out, kind, n)
            if why:
                out.unlink(missing_ok=True)
                raise SystemExit(f"{kind}/{arm}: invalid dump ({why}) - see {log_path}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    texts = sys.argv[2].split(",") if len(sys.argv) > 2 else list(P.TEXTS)
    if cmd == "make":
        P.make()
    elif cmd == "run":
        run(texts)
    elif cmd == "compare":
        P.compare(P.ARMS, texts)
