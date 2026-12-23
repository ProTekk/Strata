#!/usr/bin/env python3
"""Teacher-forced KL panel: ENGINE pair (old0180 house vs new0192 main-1223 rebase),
same pack/tokenizer/int8 KV. Measures the distribution shift behind the deterministic
greedy-text divergence. Method: kv_kl_panel (GEN 1 + STRATA_LOGPOS serial verify windows).
Determinism: expert-cache 4000 uniform, adapt off, pcie-frac 0, prompt-cache 0,
ROUTE_RESIDENT=0 (documented deviation from the serve env; identical for both arms).
Usage: engine_kl_main1223.py make|run|compare [texts,csv]"""
import json, os, subprocess, sys, time
from pathlib import Path

R = Path("/home/jacob/strata-aimd")
S = Path("/home/jacob/.hermes/cache/scratch/kl-engine-main1223")   # FRESH dir per pair
S.mkdir(exist_ok=True)
sys.path.insert(0, str(R / "tools"))
sys.path.insert(0, str(R / "terminal" / "tools"))
import kv_kl_panel as P

P.S = S
P.TOKENIZER = Path.home() / "Strata-data/packs/qwen4-ud-iq4xs-hui/tokenizer"
P.REF = "old0180"
P.ARMS = ["new0192"]
EXES = {"old0180": "/home/jacob/Strata-data/binaries/strata-0180-mmproj-gpu-swap-872838881/strata",
        "new0192": "/home/jacob/Strata-data/binaries/strata-0192-main-1223-37f8d24b9/strata"}
BASE_CFG = R / "strata-qwen4-ud-iq4xs-hui-kvr32k.json"
VENV = R / ".venv/bin/python"

def arm_args():
    cfg = json.loads(BASE_CFG.read_text())
    a = list(cfg["args"])
    a[a.index("--expert-cache") + 1] = "4000"          # fixed uniform budget, both arms
    if "--vision" in a:                               # no images in the panel; drop the reader reserve
        i = a.index("--vision"); del a[i]
    if "--conversation-cache-mib" in a:
        i = a.index("--conversation-cache-mib"); del a[i:i + 2]
    if "--spec" not in a:
        a += ["--spec", "2"]                    # native pack gate: engine-direct gets no serve injection
    return cfg, a + ["--pcie-frac", "0", "--adapt-swaps", "0", "--adapt-every", "0", "--prompt-cache", "0"]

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
            cfg, args = arm_args()
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            env["PATH"] = os.pathsep.join(cfg.get("lib_dirs", [])) + os.pathsep + env.get("PATH", "")
            env.update(cfg.get("env", {}))
            env["STRATA_ROUTE_RESIDENT"] = "0"
            env["STRATA_LOGPOS"] = str(out)
            env["STRATA_LOGPOS_TOPK"] = str(P.TOPK)
            cmd = [EXES[arm], *args, "--serve", "--short-read", str(n + 64)]
            log_path = S / f"{kind}-{arm}.log"
            t0 = time.monotonic()
            with open(log_path, "w") as log:
                try:
                    r = subprocess.run(cmd, input=f"GEN 1 {ids}\nQUIT\n".encode(),
                                       cwd=str(R), stdout=log, stderr=subprocess.STDOUT,
                                       env=env, timeout=7200)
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
