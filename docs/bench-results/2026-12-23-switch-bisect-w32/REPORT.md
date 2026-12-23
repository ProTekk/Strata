# Switch bisect + w32/BwDeepSpec + fp16tc confirmation (main-1223 engine)

Date: 2026-12-23. Verdicts:
1. **Adoption config found and CONFIRMED (2 independent boots): new 0.1.92 engine +
   `STRATA_VHEAD_BITPLANE=0`** — prose tg +3-5% OVER the old house engine, code flat-to-+6%,
   PP +13-16%, needles clean, KL quality parity. Pure win.
2. **int8 merge parity failure root-caused and live-confirmed**: the FP16-TC int8 decode
   kernel (642d27b6a, v0.2.37 Qwen4 overhaul). STRATA_QSA_DEC_FP16TC=0 → 1172/1172 bit-identical
   PASS on vanilla main. Upstream-report draft: UPSTREAM-REPORT.md. cvec pending-write failure
   is a SEPARATE bug (persists with fp16tc off and SM86_PERF=0).
3. **w32 + BwDeepSpec: mixed, parked as experimental.** Clamp lifts (windows up to 16),
   parity 5/5, code tg +7% over old, 46K/131K prose ≈ old, but shallow 4K prose -11%
   (196 vs 220). Controller priors are Blackwell-tuned; needs sm_86 calibration work.
   Its image turn fell back to CPU vision: the swap room gate defaults to 1536 MiB
   (swap_need_mib unset) and w32's larger late allocations (474 vs 432 MiB) fell under it
   after the 131K cases — config fix: swap_need_mib ~1100 (951 measured + margin).

## Phase 1 — env probes (vanilla, zero fork commits)

qsa_merge_daily_parity: FAIL 237/294 int8 identically under default, STRATA_ATTN_PF=0,
STRATA_SM86_PERF=0 → NOT perf-stack-gated. cvec_parity: 2 FAILED under default and
SM86_PERF=0. (phase1-env-probes.json)

## Phase 2 — group bisect + drop-one (new engine, sampled house mode, 2 samples/case)

Groups (means tg4096prose/tg46080prose/pp4096; new baseline 209.1/200.7/5893, old 220.5/209.8/5155):
- decode6off (HC_BF16TC Q8_V70 DQ_FAST VHEAD_BITPLANE UC_SWZ MMVQ_IL_86Q): 220.1/210.2/5822
  → prose restored, PP kept → coster in this group.
- prefill7off (RTX30_Q4 KQP_CUDA KQP_CUDA_FAST K256_CPASYNC PF_GEMM_W8A8 PA_I8_TR ATTN_PF):
  208.2/192.9/5274 → no prose lift, PP -10% → PP winners here.

Drop-one (prose lift vs new baseline / pp4096 delta):
| switch OFF | 4096prose | 46080prose | pp4096 | read |
|---|---|---|---|---|
| **VHEAD_BITPLANE** | **228.4 (+9.2%)** | **217.5 (+8.4%)** | 5946 (+0.9%) | **THE COSTER** |
| HC_BF16TC | 214.0 (+2.3%) | 201.1 | 5944 | minor |
| DQ_FAST | 208.3 | 205.4 | 5862 | noise |
| Q8_V70 | 209.6 | 198.7 | 5946 | none |
| UC_SWZ | 210.2 | 205.2 | 5806 | none |
| MMVQ_IL_86Q | 197.5 (-4.2%) | 194.8 | 5940 | HELPS prose — keep on |

(phase2-bisect.json, receipts-off-*.jsonl)

## Confirmation round (VHEAD_BITPLANE=0, second independent boot)

tg4096prose 227.3/227.1 → 227.2 (old 220.5, +3.0%); tg46080prose 222.8/217.3 → 220.1
(old 209.8, +4.9%); tg46080code 288.9/259.7 → 274.3 (old 258.3, +6.2%, wide spread);
pp4096 5836 (old 5155, +13.2%); needle46080 PASS. Reproduces round 1.
(receipts-vhead-off-confirm.jsonl)

## Phase 3 — WINDOW_MAX_T=32 + BwDeepSpec (build-w32, lookup-max-t 16)

Build clean; parity 5/5 (kv_turbo, qsa_prompt_attn, gdn_state16, rope, draft_policy).
Boot: NO clamp — "windows up to 16 tokens", sizes 1..8,16; 10240 slots/16.25 GiB.
Sampled r1: pp4096 5818 / pp32768 6273 / pp131072 5544 (PP wins kept);
tg4096prose 196.8/195.2 (mean 196.0, -11% vs old); tg46080prose 200.6/215.4 (208.0 ≈ old);
tg46080code 266.1/286.5 (276.3, +7% vs old); tg131072prose 188.3/198.9 (193.6 ≈ old r1);
needles 3/3. Image: CPU fallback (room gate, see verdict 3). Single round — provisional.
(w32-build.log, w32-parity.log, receipts-w32-l16.jsonl, server-old0180-w32-l16.log)

## fp16tc confirmation (vanilla test binaries)

- STRATA_QSA_DEC_FP16TC=0 + STRATA_ATTN_V3=0: **1172 cases, 0 differ → PASS** (all four formats).
- STRATA_QSA_DEC_FP16TC=0 alone: PASS → q8_v3 is bit-exact as claimed; fp16tc was the sole cause.
- cvec_parity with fp16tc off: still 2 FAILED → independent bug.
(probe-merge-fp16tc-off.log, probe-merge-fp16tc-off-v3only.log, probe-cvec-fp16tc-off.log)

Mechanism: launch_chunks_batch dispatches int8 (kv_mode 1, G==8/HD==256/KV_Q8_GROUP==64) to
attn_chunk_i8_fp16tc_kernel when attn_dec_fp16tc_on() — default-on via sm_86 device check,
OUTSIDE the SM86_PERF stack (off only via STRATA_QSA_DEC_FP16TC=0 or STRATA_DEFAULTS=026).
The test's reference is the FP32 generic chunk kernel (chunks_only daily_chunk=0) and the
production-batch check demands bitwise. FP16-TC partials round differently → 237/294 int8
cases fail; fp16/q4_0/k8v4 unaffected. Introduced 642d27b6a (v0.2.37); absent v0.2.28/0.1.80.
KL(old||new) 0.015-0.077 nats (../2026-12-23-engine-kl-main1223/) = rounding-class shift.

## Adoption recommendation

New engine (staged ~/Strata-data/binaries/strata-0192-main-1223-37f8d24b9/strata) +
`STRATA_VHEAD_BITPLANE: "0"` in the config env, everything else as-was. Gates passed:
parity fork-clean, KL parity, needles, sampled speed confirmed twice, boots/fill identical.
Remaining before flipping :9000: Jacob's go + a live-traffic watch (the skill's adoption
checklist). The fp16tc numerics change rides along (quality-neutral per KL); the upstream
report covers it. Push decision (personal-data file) still open separately.

## Reproduce

tools_aimd/bisect_w32_driver.py (master: house stop → phases 1-3 → house up in finally),
tools_aimd/confirm_window.py (fp16tc probes + VHEAD confirmation). systemd-run --user
--collect -p MemoryMax=infinity -p LimitMEMLOCK=infinity --wait, env -u PYTHONPATH,
repo .venv. Master 27.5 min, confirm 2.9 min.
