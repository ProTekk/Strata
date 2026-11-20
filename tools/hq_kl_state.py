#!/usr/bin/env python3
"""Phase 2 quality gate: teacher-forced KL panel, fp32 vs fp16 GDN state (same turbo4 KV).

Reuses the kv_kl_panel machinery (engine-direct GEN 1 + STRATA_LOGPOS serial verify windows,
fixed 4000-expert cache, adapt off, prompt-cache off) with ENV arms instead of KV arms:
  fp32: STRATA_GDN_STATE_FP16=0 (reference)
  fp16: STRATA_GDN_STATE_FP16=1
Texts: code 512, doc 1024, chat 1024, doc8k 8192. Reports top-1 agreement, KL(fp32||fp16),
PPL and dPPL per text. Usage: hq_kl_state.py make|run|compare
"""
import json, math, os, subprocess, sys, time
from pathlib import Path

R = Path("/home/jacob/strata-clean-rebase")
sys.path.insert(0, str(R / "tools"))
sys.path.insert(0, str(R / "terminal/tools"))
import kv_kl_panel as K
import strata_tokenizer as ST

OUT = R / "docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs"
S = OUT / "kl-state"
ENGINE = R / "build-tests" / "strata"
CONFIG = R / "strata-ud-iq4_xs-abliterated-turbo4.json"
GGUF = "/home/jacob/UD-IQ4_XS-abliterated/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
TEXTS = {"code": 512, "doc": 1024, "chat": 1024, "doc8k": 8192}
ARMS = {"fp32": "0", "fp16": "1"}
REF = "fp32"
TOPK = 20
COLS = 8
N_VOCAB = 248320


def make():
    S.mkdir(parents=True, exist_ok=True)
    tok = ST.Tokenizer.from_gguf(GGUF)
    for kind, n in TEXTS.items():
        ids = tok.encode(K.text_corpus(kind), parse_special=True)[:n]
        if len(ids) < n:
            raise SystemExit(f"text {kind}: only {len(ids)} tokens, need {n}")
        (S / f"{kind}.ids").write_text(",".join(str(i) for i in ids))
        print(f"{kind}: {len(ids)} tokens", flush=True)


def base_args():
    cfg = json.loads(CONFIG.read_text())
    a = list(cfg["args"])
    i = a.index("--expert-cache")
    a[i + 1] = "4000"
    return a + ["--pcie-frac", "0", "--adapt-swaps", "0", "--adapt-every", "0", "--prompt-cache", "0"], cfg


def validate(path, kind, n):
    if not path.exists():
        return "no file"
    lines = [l for l in path.read_text().splitlines() if l]
    if len(lines) != n - 1:
        return f"{len(lines)} rows, expected {n - 1}"
    ids = [int(x) for x in (S / f"{kind}.ids").read_text().split(",")]
    for i, line in enumerate(lines):
        f = line.split("\t")
        if len(f) <= COLS:
            return f"row {i}: {len(f)} columns (no top-k?)"
        pos, tgt = int(f[0]), int(f[1])
        if pos != i or tgt != ids[i + 1]:
            return f"row {i}: pos/target {pos}/{tgt} != {i}/{ids[i + 1]}"
    return None


def run():
    S.mkdir(parents=True, exist_ok=True)
    args, cfg = base_args()
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(cfg.get("lib_dirs", [])) + os.pathsep + env.get("PATH", "")
    for kind, n in TEXTS.items():
        ids = (S / f"{kind}.ids").read_text()
        for arm, flag in ARMS.items():
            out = S / f"{kind}-{arm}.logpos"
            if out.exists() and validate(out, kind, n) is None:
                print(f"{kind}/{arm}: cached", flush=True)
                continue
            run_env = dict(env, STRATA_LOGPOS=str(out), STRATA_LOGPOS_TOPK=str(TOPK), STRATA_GDN_STATE_FP16=flag)
            cmd = [str(ENGINE), *args, "--serve", "--short-read", str(n + 64)]
            t0 = time.monotonic()
            log_path = S / f"{kind}-{arm}.log"
            with open(log_path, "w") as log:
                r = subprocess.run(cmd, input=f"GEN 1 {ids}\nQUIT\n".encode(),
                                   cwd=str(R), stdout=log, stderr=subprocess.STDOUT, env=run_env, timeout=7200)
            print(f"{kind} {arm}: exit {r.returncode} in {time.monotonic() - t0:.0f}s", flush=True)
            err = next((l for l in log_path.read_text().splitlines() if l.startswith("ERR ")), None)
            if err or r.returncode != 0:
                out.unlink(missing_ok=True)
                raise SystemExit(f"{kind}/{arm}: {err or 'exit ' + str(r.returncode)} - see {log_path}")
            why = validate(out, kind, n)
            if why:
                out.unlink(missing_ok=True)
                raise SystemExit(f"{kind}/{arm}: invalid dump ({why})")


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        if not line:
            continue
        f = line.split("\t")
        pos, tgt, logp, top = int(f[0]), int(f[1]), float(f[2]), int(f[3])
        topk = {}
        for pair in f[COLS:]:
            i, _, lp = pair.partition(":")
            topk[int(i)] = float(lp)
        rows[pos] = (tgt, logp, top, topk)
    return rows


def compare():
    print(f"text     top-1%   KL(fp32||fp16)   PPL_fp32   PPL_fp16   dPPL nats/tok", flush=True)
    report = {}
    for kind, n in TEXTS.items():
        ref = load(S / f"{kind}-{REF}.logpos")
        x = load(S / f"{kind}-fp16.logpos")
        top1 = 0
        kl = 0.0
        nll_r = nll_a = 0.0
        for pos, (tgt, lp_r, top_r, tk_r) in ref.items():
            _, lp_a, top_a, tk_a = x[pos]
            top1 += top_r == top_a
            nll_r -= lp_r
            nll_a -= lp_a
            s_r = sum(math.exp(lp) for lp in tk_r.values())
            s_a = sum(math.exp(lp) for lp in tk_a.values())
            b_r, b_a = max(0.0, 1.0 - s_r), max(1e-12, 1.0 - s_a)
            q_floor = b_a / (N_VOCAB - len(tk_a))
            for v, lp in tk_r.items():
                p = math.exp(lp)
                if p <= 0:
                    continue
                q = math.exp(tk_a[v]) if v in tk_a else q_floor
                kl += p * (lp - math.log(max(q, 1e-12)))
            if b_r > 0:
                kl += b_r * math.log(b_r / b_a)
        nr = len(ref)
        row = {"top1_pct": round(100.0 * top1 / nr, 2), "kl": round(kl / nr, 5),
               "ppl_fp32": round(math.exp(nll_r / nr), 4), "ppl_fp16": round(math.exp(nll_a / nr), 4),
               "dppl": round((nll_a - nll_r) / nr, 5)}
        report[kind] = row
        print(f"{kind:8s} {row['top1_pct']:6.2f}  {row['kl']:12.5f}  {row['ppl_fp32']:9.4f}  {row['ppl_fp16']:9.4f}  {row['dppl']:12.5f}", flush=True)
    (OUT / "kl_state_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"make": make, "run": run, "compare": compare}[sys.argv[1]]()
