# GSQ-RCO IQ3_XXS — huihui-baked build: download + prep (2026-12-13)

## What was requested
Download huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
and prep it for the current strata (engine build-aimd16/strata; house was cyber-q4 at prep time).

## Download + verification
- File: 15,537,914,144 b, sha256 `ed73491515e2654f24ce8818bee444090b0710fc53357d1ddf6290335f3b68c5`
  == the repo tree API's `lfs.oid` (authoritative). GGUF magic verified.
- Placed at `~/models/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-huihui-00001-of-00002.gguf`.
- The huihui ISTA-DASLab mirror ships ONLY shard 1 per quant; shard 2 is the 20B
  per_layer_token_embd (PLE) table. The house already carries a byte-identical copy:
  unbound-Q8_0 shard-2 oid `537fac73...` == ISTA `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`
  (both listings, same oid) → `--ple-gguf` unchanged, zero new PLE bytes.

## Comparison vs the 12/09 arm source (alesha-pro shard = ISTA stock, sha 187f5736...)
Header-level: metadata diffs 0, tensor tables identical (911 tensors, same names/types/
shapes/offsets, same data_start). Full-file data-section sha differs → per-tensor diff:
**765/911 byte-identical, 146 differ.** The differing set is EXACTLY huihui's abliteration:
- layers 3-31 (huihui's documented ablation band, 0-indexed): 119 tensors — attn_qkv_gate(12),
  attn_q(9), attn_output(6), attn_q_norm(4, F32!), attn_v(4, BF16!), ffn_gate_exps(30),
  ffn_down_exps(30), ffn_*_shexp, indexer, hc_* — i.e. real weight surgery, not re-quant noise.
- blk.40 (MTP): 27/30 tensors differ — huihui edited the drafter head to match.
- layers 0-2, 32-39, and ALL non-block tensors: identical.
Per-tensor hash detail: `gsq_diff_results.json` (this dir).
Conclusion: huihui's file = ISTA GSQ-RCO IQ3_XXS quant (same RCO allocation) + huihui's own
abliteration baked in. The ISTA original repo (oid 6c9edd5e..., unchanged since 12/08) is a
third byte-variant; not pulled — the local 12/09 shard was tensor-slice-verified vs ISTA then.

## Prep performed (12/13)
1. Split: `qwen4_split_gguf.py` → `gsq-iq3xxs-hui-trunk40.gguf` (1021 tensors, trunk 40,
   +1 MTP left out, 320 fused splits; block_count 40, no nextn/PLE — verified).
2. Config `strata-qwen4-gsq-iq3xxs.json`: `--native` + vision.model repointed at the hui
   trunk; runtime cvec args DROPPED (abliteration is baked; the 12/09 A/B showed runtime
   steering collapses deep-code acceptance 75→54% @512K while baked edits reach parity).
   Backup of the 12/09 config: `.bak-alesha-cvec`. All other knobs = the 12/09-tested set
   (int8 kv-resident 262144, resident 44, 1M ctx, reserve 391, spec 4 min-p 0.35,
   lookup-max-t 16 + RAMP, engine nice 0, vram_elastic false).
3. `run-qwen4-gsq-iq3xxs.sh` + `gsq-iq3xxs-adopt.sh` written (mirror cyber/ora pattern):
   adopt = serve-down gate → GPU parity gate (native_expert_parity layers 0/1/2/13/37,
   Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512) → iq_pack --compat-bf16 (marker-idempotent)
   → exec run script. Both `sh -n` clean.
4. `tools_aimd/evict_cache.py` roots += models/qwen4-gsq + packs/qwen4-gsq-iq3xxs.
5. Old 12/09 pack preserved at `packs/qwen4-gsq-iq3xxs-alesha1209` (A/B: stock+runtime-cvec
   vs huihui-baked). Old trunk + source kept beside the hui ones.

## Environment note (pitfall, seen today)
A Hermes terminal's `PYTHONPATH` (…/.hermes/installs/.../python3.14/site-packages, numpy
2.5.4 for 3.14) shadows the strata venv's numpy 2.4.6 (3.11 .so) → `import numpy` breaks
for repo tools run from the agent terminal. Fix: `env -u PYTHONPATH <venv python>`. The
house serve (Jacob's screen env) is unaffected; adopt script carries the fix belt-and-braces.

## Bring-up (Jacob, when ready to swap)
```
screen -S strata -p 0 -X stuff $'\003'
screen -dmS strata sh /home/jacob/strata-aimd/gsq-iq3xxs-adopt.sh
```
Expected: parity 0 failures → pack ~11.3 GiB experts → boot ~26-28 s → 10240/10240 experts
on-card (type layout identical to the 12/09 boot-verified pack) → text + vision probe.
Rollback: run-qwen4-cyber-q4.sh (current house) same procedure.

## Open items (post-adoption)
- Live checks the 12/09 battery didn't cover for THIS build: refusal probe (thinking mode,
  ≥4096 max_tokens — huihui's bake should reduce refusals with no cvec), draft acceptance vs
  the vanilla unbound-rt-q8 drafter (baked trunk edits can shift activations; the 12/09
  cvec lesson), KL/needle panel per model-comparison.md before calling it house.
- MTP follow-up IF acceptance is poor: dedicated rt from huihui's blk.40 (qwen4_mtp_rt.py);
  ISTA also ships mtp-patch-20261207 (486 MB) for updating stock in-file MTP vintage.
- A/B vs the preserved alesha pack is one config swap away (model_name distinct → no KV
  cross-resume).