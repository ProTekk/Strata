# HyperQwen ports — final report (IQ4_XS rig, 2026-11-19)

Source: github.com/syv-ai/HyperQwen (Apache-2.0), cloned ~/HyperQwen. Branch: hyperqwen-ports.
Rig: RTX 3090 24 GB, UD-IQ4_XS-abliterated Flash-Next pack, turbo4 KV, --spec 6, single slot.
Harness: tools/hq_bench.py (5-case greedy battery, distinct topics, 2 alternating rounds,
server timings + draft acceptance), engine-direct KL panels, needle/drift gates, real-prompt
oracles (20 seeded OWU user messages). All receipts in this directory.

## Verdicts

| Port | Verdict |
|---|---|
| fp16 GDN state (`--gdn-state-fp16`) | **ADOPTED** on house IQ4_XS — flat on real chat, +9% at 100K, all quality gates pass |
| Draft-vocab recalibration (27K own-corpus ids) | **ADOPTED** — `--mtp ~/Strata-data/mtp/rt-hq995` |
| cuBLAS small-M cliff pad | NOT APPLICABLE (no cuBLAS in the core decode path; phase1-cublas-audit.md) |
| token_embd pinned UVA | ALREADY IMPLEMENTED (native_head: 322 MiB IQ4_XS in mapped host memory; phase4-embed-uva-audit.md) |
| Stall sentinel + SSE keepalive | ALREADY IMPLEMENTED, stronger (ENGINE_STALL_S=90 + CPU/I/O-silence watchdog that restarts a frozen engine; 10 s SSE heartbeats; stream-write timeout) |
| Chunk-boundary state carry | CLOSED — no mamba-align bug class; hash diff is documented rounding-level variant switching (below) |
| MTP fine-tune / DFlash2 / W4A8 / LSA / KVarN | NOT PURSUED — their negative results / wrong regime for this box (assessment §not-worth) |

## Baseline (house binary, 2-round medians)

shallow4K 84.2 t/s (accept 66.7%), deep46K 81.1 (73.1%), vdeep100K 82.8 (67.1%),
code 102.4 (77.1%), reproduce25K 167.7 (90.7%). Fill 7075 slots / 16.13 GiB, boot 66-70 s.

## fp16 GDN state — adopted, with a documented tradeoff

Implementation: phase2-implementation.md. Storage templated (fp32 math, RNE fp16 stores),
prefill expands/compresses at chunk boundaries, checkpoints stay fp32 on disk.

Quality gates (all pass):
- gdn_state16_parity: 300-step state rel_err 8.6e-05, fused-y 9.0e-04, conv 1.2e-04,
  native 3.9e-04, verify commit 3.0e-05; host converters bit-exact vs device on 107,682
  values incl. subnormals and RNE ties. Conversation tests 7/7 (fp32 checkpoint format intact).
- KL(fp32||fp16) teacher-forced: code 0.036 / doc 0.068 / chat 0.254 / doc8k 0.074 nats;
  top-1 95.3 / 92.0 / 88.6 / 92.0%; dPPL −0.004 / +0.003 / −0.040 / −0.002 nats.
  (The IQ4→IQ3 model switch adopted this morning: KL 0.179/0.276/0.803, top-1 87.9/79.0/82.6%
  — fp16 state perturbs outputs less than that switch.)
- Needle fp16: 6/6 (32K and 100K × depths 10/50/90). Drift: 465-token generation at 100K,
  tg 100.3 vs fp32 102.0, no tail repetition, no replacement chars.
- State magnitude max |x| = 2.91 (fp16 range headroom ~22000×; overflow ruled out).

Speed (same binary both arms, 2-round medians):
| case | base | fp16 | Δ | accept base→fp16 |
|---|---|---|---|---|
| shallow4K | 81.8 | 74.1 | −9.4% | 65.9→58.0 |
| deep46K | 83.5 | 80.9 | −3.1% | 76.4→71.1 |
| vdeep100K | 82.8 | 90.2 | **+8.9%** | 67.1→74.4 |
| code | 105.0 | 104.9 | 0% | 80.0→78.2 |
| reproduce25K | 155.8 | 162.6 | +4.4% | 85.9→90.5 |
Real OWU prompts (20): base tg 97.5 accept 70.2 / fp16 97.2 accept 68.2 — flat.

Mechanism: per-position top-1 flips compound over the 6-token draft chain (~0.9^6 ≈ 53% vs
~0.93^6 ≈ 65%), so shallow diverse-vocab answers lose acceptance while PPL stays flat; deep
copying contexts (the 200K+ agent regime) gain. Crossover ≈ 60-80K context. The shallow
battery loss is on out-of-distribution filler topics; real short prompts are flat.
Reversible: remove --gdn-state-fp16 from the config (or STRATA_GDN_STATE_FP16=0).

## Draft-vocab recalibration — adopted

Corpus: 2,505,104 tokens / 36,488 distinct from 538 OWU chats + 9,445 chat_message rows.
Shipped rt/draft_vocab.bin: 106,299 ids (66,071 whole-script CJK from the #137 fix),
coverage 96.41% (assistant-only 96.28%). Own-corpus top-27,110 ids: 99.50%; saturation
10K→95.1%, 20K→98.6%, 30K→99.7% (HyperQwen's ~40-49K saturation reproduced).

Battery medians (base / hq995 / hq995cjk-union-93K):
deep46K 82.1 / 91.0 (+10.8%) / 87.5; vdeep100K 85.6 / 94.7 (+10.6%) / 88.0;
reproduce 169.3 / 177.4 (+4.8%) / 171.0; shallow 83.3 / 77.5 / 79.9; code 106.2 / 99.8 / 98.1
(shallow/code losses are OOD filler topics — rare English the web-corpus base covers).
Real OWU prompts: base 97.7 accept 70.2 / hq995 100.2 (+2.6%) accept 69.8 / cjk-union 93.8 accept 68.9.
Adopted: pure hq995 (best on real traffic + deep context). CJK caveat: CJK text still
generates correctly (verify falls back to the target token) but drafts poorly; the 93K
union arm (cfg-hq995cjk.json) restores CJK drafting at ~4% English cost if ever needed.
Original rt/ untouched (IQ3_S config still uses it).

## Chunk-boundary invariance — closed, benign

fp32 GDN state hashes differ 36/36 layers between --prefill 4096 and 16384 (same 100K
prompt). Discriminators: needle 3/3 at BOTH chunk sizes; STRATA_DBG_NAN max |x| = 2.91
identical, 0 non-finite; teacher-forced KL(16384||4096) = 0.000000, top-1 100.00% on doc8k
and doc20k (verify path). The hash diff is the documented rounding-level variant switch
(pf_switch_min_t: padding/upmix paths selected by chunk T) — ulp accumulation order, not
state loss. Strata's one-live-state-row-per-layer design has no vLLM-style state-column
juggling, so HyperQwen's mamba-align bug class (wrong source column at block crossings,
unmasked partial-chunk NaNs) is absent by construction. fp16 hashes also differ across
chunk sizes (rounding at different boundaries) — expected, reported, not a gate.

## House restore — verified

:9000 screen strata, run-ud-iq4_xs-abliterated-turbo4.sh, config now carries
--mtp ~/Strata-data/mtp/rt-hq995 + --gdn-state-fp16. /health loaded:true; live probe
returned exactly "house serve restored". Boot: expert cache **7171 slots / 16.35 GiB
(+96 vs base 7075)** — fp16 session shrink (+26) + smaller draft-head reservation (+68)
compound; token embedding IQ4_XS 322 MiB in mapped host memory. House build/ rebuilt
from the adopted source (tests OFF). IQ3_S config untouched.
