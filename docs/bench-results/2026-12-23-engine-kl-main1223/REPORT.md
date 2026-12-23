# Teacher-forced KL panel: old0180 house engine vs new0192 main-1223 rebase

Date: 2026-12-23. Verdict: **distribution-level quality parity within the house's adopted
precedent class.** KL 0.015-0.077 nats/token, dPPL ≤ 0.004, top-1 agreement 92.9-98.5%.
The deterministic greedy-text divergence is near-tie argmax flips on a tiny distribution
shift — not a quality regression by the adoption standard.

## Method

tools_aimd/engine_kl_main1223.py (wraps tools/kv_kl_panel.py): engine-direct GEN 1 with
STRATA_LOGPOS top-20, --short-read n+64 so the whole prompt runs the SERIAL verify windows
(one teacher-forced row per position). Same pack (qwen4-ud-iq4xs-hui), same tokenizer
(byte-identical by construction), same int8 KV, both engines.

Determinism (identical both arms, documented deviation from the serve env):
--expert-cache 4000 uniform, --adapt-swaps 0 --adapt-every 0 --pcie-frac 0 --prompt-cache 0,
STRATA_ROUTE_RESIDENT=0, --spec 2 (native-pack gate; engine-direct gets no serve injection),
--vision and --conversation-cache-mib dropped. No drafter loaded (teacher-forced path).

Corpus: kv_kl_panel standard — code 512 (kv_*.cu), doc 1024 (docs/*.md), chat 1024 (fixed
turns), doc8k 8192 (docs + hpp). Fresh scratch dir per pair (kl-engine-main1223); dumps
validated (exit/rows/position-sequence/target-alignment) before compare. Banked in kl/.

## Results (KL(old0180 || new0192), top-20 + rest bucket)

| text | top-1 agreement | KL nats/tok | PPL new | PPL old | dPPL |
|---|---|---|---|---|---|
| code | 96.5% | 0.0246 | 3.349 | 3.345 | +0.001 |
| doc | 92.9% | 0.0773 | 10.361 | 10.360 | +0.000 |
| chat | 98.5% | 0.0154 | 1.342 | 1.347 | -0.004 |
| doc8k | 93.1% | 0.0669 | 7.872 | 7.853 | +0.002 |

## Reading

- The adopted fp16-GDN port's gate was KL 0.036-0.254 / dPPL ≤ 0.04 (12/06, adopted). This
  engine pair sits at or below that band on every text; PPL is flat to 3 decimals.
- Top-1 flips (1.5-7% of positions) are the near-tie argmax sensitivity that makes greedy
  text diverge deterministically; the mass that moves is tiny (KL ≤ 0.077).
- Consistent with the upstream int8 production-batch vs merge-reference parity discrepancy
  (../2026-12-23-upstream-main-1223-rebase/vanilla-control-ctest.log): a real numerics change,
  quality-neutral at the distribution level.
- Needles 3/3 on both engines in the sampled battery; no refusal/behavior panel run here
  (the cvec/steering path is untouched by the engine pair — same pack, no cvec loaded).

## Reproduce

GPU free, house down: `env -u PYTHONPATH .venv/bin/python tools_aimd/engine_kl_main1223.py
make|run|compare` (fresh scratch dir per pair; run validates and rejects bad dumps).
