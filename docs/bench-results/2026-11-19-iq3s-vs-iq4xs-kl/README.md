# Model KL panel: huihui IQ3_S vs UD IQ4_XS (2026-11-19)

Teacher-forced top-20 logprob dumps (STRATA_LOGPOS, serial verify windows via
--short-read), the kv_kl_panel machinery with MODEL arms instead of KV arms.
Reference = UD IQ4_XS abliterated; arm = huihui abliterated-v2 IQ3_S.
Same engine (build/strata 0.1.62+TQ), both turbo4 KV, tokenizers byte-identical
(vocab 248320, same md5) so targets align position-for-position.

Determinism protocol (per arm): --expert-cache 4000 (fixed uniform budget;
per-layer repricing gives iq3 more real experts — part of the as-served
character), --adapt-swaps 0 --adapt-every 0 --prompt-cache 0 --pcie-frac 0,
STRATA_ROUTE_RESIDENT=0 (deviation from the serve env: routing not
residency-stepped), rest of the house env kept (HC_Q8=1, ATTN_DAILY=1,
PRIOR=0, KVA=0, TAIL_SKIP=0, CPU_SHARE=0). One engine process per (text, arm);
GEN 1 <ids> / QUIT; dumps validated (row count, pos/target alignment).
Corpora: code 512 (engine kv_*.cu), doc 1024 (docs/*.md), chat 1024 (fixed
KV-cache Q&A turns), doc8k 8192 (docs + engine headers). Dumps (*.logpos)
kept in ~/.hermes/cache/scratch/kl-models-1119/ (gitignored here by convention).

## Results — KL(iq4 || iq3), top-20 + tail bucket

| text  | top-1 agree | KL nats/tok | PPL iq3 | PPL iq4 | dPPL nats/tok |
|-------|-------------|-------------|---------|---------|---------------|
| code  | 87.9%       | 0.17858     | 3.113   | 3.105   | +0.003        |
| doc   | 79.0%       | 0.27601     | 10.600  | 10.336  | +0.025        |
| chat  | 82.4%       | 0.80270     | 1.708   | 2.454   | -0.362        |
| doc8k | 82.6%       | 0.27407     | 8.021   | 7.802   | +0.028        |

## Reading

1. Code: perplexity parity (+0.003 nats). The 12% top-1 disagreement is
   near-tie reshuffling, not predictive loss.
2. Prose (doc, doc8k): a small real cost, +0.025/+0.028 nats (~2.5-2.8% PPL).
   No depth amplification: doc8k ~ doc (teacher-forced; autoregressive
   compounding is NOT probed by this panel).
3. Chat: the largest KL (0.80) and iq3 fits the corpus BETTER (-0.362 nats).
   This is fine-tune personality, not quant quality — the two abliterations
   have different conversational preferences; lower PPL here means corpus
   fit, not "smarter".
4. Scale check: the audit's GPU/CPU rounding noise moved top-1 2-5% with
   PPL +/-0.005. The model switch moves top-1 12-21% — a genuinely larger
   distributional shift than residency rounding, but the perplexity cost
   stays small outside chat style.
5. CAVEAT: this measures SWITCHING MODELS (quant + fine-tune together), not
   IQ3_S vs IQ4_XS of one fine-tune. huihui-v2 and UD are different
   abliterations; the KL cannot be attributed to quantization alone.
   Upstream's same-model ladder puts IQ3_S ~0.053 KL vs BF16; the extra
   distance here is the fine-tune delta.

## Verdict alongside the speed A/B (2026-11-19-iq3s-vs-iq4xs)

IQ3_S: +6.2% deep tg, +19% shallow tg, +7.1% deep pp, +23.5% expert slots,
whole model pinned in RAM; needle@32k 3/3; code PPL parity, prose +0.025-0.028
nats, chat personality different. Faster with a small prose cost and a
different voice — a live-day trial is the next step, not a quality emergency.
