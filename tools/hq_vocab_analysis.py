#!/usr/bin/env python3
"""HyperQwen port Phase 5: draft-vocab coverage on real house traffic + recalibrated candidates.

Corpus: OWU chat_message + chat blobs (the local model's actual conversations, ~2.8M tokens).
Reports the shipped rt/draft_vocab.bin's coverage, the own-corpus saturation curve, and writes
candidate bins (int32 ids, the engine's format):
  draft_vocab_hq995.bin      - top corpus ids covering 99.5% of occurrences (pure recalibration)
  draft_vocab_hq995_cjk.bin  - the same PLUS the base's non-Latin script ids (keeps the #137 CJK fix)
"""
import json, sys
from array import array
from collections import Counter
from pathlib import Path

R = Path("/home/jacob/strata-clean-rebase")
sys.path.insert(0, str(R / "terminal/tools"))
import strata_tokenizer as ST
import draft_vocab as DV

OUT = R / "docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs"
CORPUS = Path("/home/jacob/.hermes/cache/scratch/hq-corpus")
GGUF = "/home/jacob/UD-IQ4_XS-abliterated/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
BASE = Path("/home/jacob/Strata-data/mtp/rt/draft_vocab.bin")

tok = ST.Tokenizer.from_gguf(GGUF)
n = len(tok.tokens)
base = list(array("i", BASE.read_bytes()))
print(f"vocab {n}, base subset {len(base)} ids", flush=True)

counts_all = DV.corpus_counts(tok, [str(CORPUS / "owu_all.txt")])
counts_asst = DV.corpus_counts(tok, [str(CORPUS / "owu_assistant.txt")])
tot = sum(counts_all.values())
print(f"corpus: {tot} occurrences, {len(counts_all)} distinct (assistant-only {sum(counts_asst.values())})", flush=True)

base_set = set(base)
cov_all = 1 - DV.outside(counts_all, base)
cov_asst = 1 - DV.outside(counts_asst, base)
print(f"BASE coverage: all {cov_all:.4%}, assistant-only {cov_asst:.4%}", flush=True)

# script composition of the base (the #137 CJK fix lives here)
kinds = [DV.scripts_of(t) if (t := DV.token_text(tok, i)) is not None else set() for i in range(n)]
comp = {nm: sum(1 for i in base if nm in kinds[i]) for nm in DV.SCRIPTS}
print("base script composition:", comp, flush=True)

# saturation curve: top-N corpus ids
ranked = [i for i, _ in counts_all.most_common()]
curve = {}
for N in (10000, 20000, 30000, 40000, 50000, 64000, 80000, 106000):
    if N > len(ranked):
        break
    curve[N] = 1 - DV.outside(counts_all, ranked[:N])
print("saturation (top-N own-corpus ids -> coverage):", json.dumps(curve), flush=True)

c995 = DV.covering(counts_all, 0.995)
c99 = DV.covering(counts_all, 0.99)
print(f"covering 99.5%: {len(c995)} ids; covering 99%: {len(c99)} ids", flush=True)

nonlatin = {nm for nm in DV.SCRIPTS if nm not in ("latin",)}
base_cjk = [i for i in base if kinds[i] & nonlatin]
union = list(dict.fromkeys(c995 + base_cjk))
print(f"union (99.5% corpus + base non-Latin {len(base_cjk)}): {len(union)} ids", flush=True)

(OUT / "draft_vocab_hq995.bin").write_bytes(array("i", c995).tobytes())
(OUT / "draft_vocab_hq995_cjk.bin").write_bytes(array("i", union).tobytes())

report = {
    "vocab": n, "base_ids": len(base), "corpus_occurrences": tot, "corpus_distinct": len(counts_all),
    "base_coverage_all": cov_all, "base_coverage_assistant": cov_asst,
    "base_scripts": comp, "saturation": curve,
    "c995_ids": len(c995), "c99_ids": len(c99), "base_nonlatin": len(base_cjk), "union_ids": len(union),
    "union_coverage_all": 1 - DV.outside(counts_all, union),
    "c995_coverage_all": 1 - DV.outside(counts_all, c995),
}
(OUT / "vocab_analysis.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1), flush=True)
print("VOCAB_ANALYSIS_DONE", flush=True)
