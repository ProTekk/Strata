#!/usr/bin/env python3
"""Phase 3 discriminator 2: teacher-forced KL between --prefill 4096 and 16384 (fp32 state).

Same engine-direct logpos machinery as hq_kl_state, arms = chunk size. doc8k (8192: 2 chunks
at 4096, 1 at 16384) and doc20k (20480: 5 vs 2 chunks - boundaries crossed at BOTH sizes).
KL ~ 1e-4..1e-3 => kernel-variant ulp rounding (benign); KL >> 0.01 => state-carry divergence.
"""
import json, math, os, subprocess, sys, time
from pathlib import Path

R = Path("/home/jacob/strata-clean-rebase")
sys.path.insert(0, str(R / "tools"))
sys.path.insert(0, str(R / "terminal/tools"))
import kv_kl_panel as K
import strata_tokenizer as ST

OUT = R / "docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs"
S = OUT / "kl-chunk"
ENGINE = R / "build-tests" / "strata"
CONFIG = R / "strata-ud-iq4_xs-abliterated-turbo4.json"
GGUF = "/home/jacob/UD-IQ4_XS-abliterated/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
TEXTS = {"doc8k": 8192, "doc20k": 20480}
ARMS = ["16384", "4096"]
TOPK, COLS, N_VOCAB = 20, 8, 248320


def make():
    S.mkdir(parents=True, exist_ok=True)
    tok = ST.Tokenizer.from_gguf(GGUF)
    corpus = K.text_corpus("doc8k")
    for kind, n in TEXTS.items():
        ids = tok.encode(corpus, parse_special=True)[:n]
        if len(ids) < n:
            raise SystemExit(f"{kind}: only {len(ids)} tokens")
        (S / f"{kind}.ids").write_text(",".join(map(str, ids)))
        print(f"{kind}: {len(ids)}", flush=True)


def run():
    cfg = json.loads(CONFIG.read_text())
    args0 = list(cfg["args"])
    i = args0.index("--expert-cache"); args0[i + 1] = "4000"
    args0 += ["--pcie-frac", "0", "--adapt-swaps", "0", "--adapt-every", "0", "--prompt-cache", "0"]
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(cfg.get("lib_dirs", [])) + os.pathsep + env.get("PATH", "")
    for kind, n in TEXTS.items():
        ids = (S / f"{kind}.ids").read_text()
        for arm in ARMS:
            out = S / f"{kind}-{arm}.logpos"
            if out.exists():
                continue
            args = list(args0)
            j = args.index("--prefill"); args[j + 1] = arm
            run_env = dict(env, STRATA_LOGPOS=str(out), STRATA_LOGPOS_TOPK=str(TOPK))
            cmd = [str(ENGINE), *args, "--serve", "--short-read", str(n + 64)]
            t0 = time.monotonic()
            log_path = S / f"{kind}-{arm}.log"
            with open(log_path, "w") as log:
                r = subprocess.run(cmd, input=f"GEN 1 {ids}\nQUIT\n".encode(), cwd=str(R),
                                   stdout=log, stderr=subprocess.STDOUT, env=run_env, timeout=7200)
            print(f"{kind} {arm}: exit {r.returncode} in {time.monotonic() - t0:.0f}s", flush=True)
            if r.returncode != 0:
                raise SystemExit(f"{kind}/{arm} failed - see {log_path}")


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        if not line:
            continue
        f = line.split("\t")
        topk = {}
        for pair in f[COLS:]:
            i, _, lp = pair.partition(":")
            topk[int(i)] = float(lp)
        rows[int(f[0])] = (float(f[2]), int(f[3]), topk)
    return rows


def compare():
    print("text      top-1%   KL(16384||4096)   dPPL nats/tok", flush=True)
    rep = {}
    for kind in TEXTS:
        ref = load(S / f"{kind}-16384.logpos")
        x = load(S / f"{kind}-4096.logpos")
        top1 = 0; kl = 0.0; nll_r = nll_a = 0.0
        for pos, (lp_r, top_r, tk_r) in ref.items():
            lp_a, top_a, tk_a = x[pos]
            top1 += top_r == top_a
            nll_r -= lp_r; nll_a -= lp_a
            s_r = sum(math.exp(v) for v in tk_r.values())
            s_a = sum(math.exp(v) for v in tk_a.values())
            b_r, b_a = max(0.0, 1 - s_r), max(1e-12, 1 - s_a)
            qf = b_a / (N_VOCAB - len(tk_a))
            for v, lp in tk_r.items():
                p = math.exp(lp)
                if p <= 0:
                    continue
                q = math.exp(tk_a[v]) if v in tk_a else qf
                kl += p * (lp - math.log(max(q, 1e-12)))
            if b_r > 0:
                kl += b_r * math.log(b_r / b_a)
        nr = len(ref)
        row = {"top1_pct": round(100 * top1 / nr, 2), "kl": round(kl / nr, 6),
               "dppl": round((nll_a - nll_r) / nr, 6)}
        rep[kind] = row
        print(f"{kind:9s} {row['top1_pct']:6.2f}  {row['kl']:14.6f}  {row['dppl']:12.6f}", flush=True)
    (OUT / "kl_chunk_report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"make": make, "run": run, "compare": compare}[sys.argv[1]]()
