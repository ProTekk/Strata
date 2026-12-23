# Upstream report draft (anonymous publication — Jacob's call, nothing submitted)

## Title
qsa_merge_daily_parity: production int8 batch fails bitwise vs FP32 reference since 0.2.37 —
attn_chunk_i8_fp16tc_kernel is default-on outside STRATA_SM86_PERF; test needs a named
fp16tc reference or tolerance (plus a separate cvec pending-write failure)

## Body

**Summary.** On current main (112694e6c) and every tag since v0.2.37, `qsa_merge_daily_parity`
fails its "production batch differs from merge reference" check for the int8 format
(237/294 cases; fp16/q4_0/k8v4 pass), on a clean vanilla build with no local commits.
Root cause: the production int8 dispatch takes `attn_chunk_i8_fp16tc_kernel` (FP16
tensor-core partials) while the test's reference is the FP32 generic chunk kernel, and the
check demands bitwise equality. The fp16tc path is default-on via a device check
(`attn_dec_fp16tc_on()`, sm_86 + q4_lite build), NOT part of the STRATA_SM86_PERF stack —
`STRATA_SM86_PERF=0` and `STRATA_ATTN_PF=0` do not disable it, which makes the failure look
environment-independent.

**Introduced by.** 642d27b6a "Strata 0.2.37: Qwen4-35B-A3B engine overhaul (community
#10502/#9306/#10530 + multi-arch ...)". Absent at v0.2.28.

**Repro.**
```
git clone https://github.com/Niko1221/Strata && cd Strata
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q4S=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_BUILD_INKLING=ON -DSTRATA_BUILD_INKLING2=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON \
  -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_BUILD_TESTS=ON -DSTRATA_PORTABLE=OFF -DSTRATA_WERROR=OFF
cmake --build build --target qsa_merge_daily_parity cvec_parity -j32
cd build && ctest -R 'qsa_merge_daily_parity|cvec_parity' --output-on-failure
# qsa_merge_daily_parity_default/daily: FAIL (int8 237/294), cvec_parity: 2 FAILED
STRATA_QSA_DEC_FP16TC=0 ./qsa_merge_daily_parity   # -> 1172 cases, 0 differ, PASS
```
RTX 3090 (sm_86), CUDA 13.5, driver 595.112.07. Also reproduces with STRATA_ATTN_V3=0 set
(q8_v3 is bit-exact as its comment claims; fp16tc is the sole cause of the merge failure).

**Mechanism.** `launch_chunks_batch` (engine/src/kernels/cuda/qsa_decode_attn.cu): for
`kernel < 0 && kv_mode == 1 && G == 8 && HD == 256 && KV_Q8_GROUP == 64 && attn_dec_fp16tc_on()`
production launches `attn_chunk_i8_fp16tc_kernel`; the harness reference
(`qsa_decode_attn_chunks_only(..., daily_chunk=0)`) names the FP32 `attn_chunk_kernel<1>`.
FP16-TC accumulation rounds differently from the FP32 reference — the merge-v1-vs-v2 and
daily-chunk checks pass; only the production-vs-reference bitwise check fails. Teacher-forced
top-20 KL between a pre-0237 engine and main on the same pack is 0.015-0.077 nats/token
(dPPL <= 0.004) — rounding-class, not broken math.

**Suggested fix.** Either (a) give the harness a fp16tc-named reference arm (the way
`daily_chunk` names the pre75 kernel) and compare production against the kernel it actually
dispatches, keeping a tolerance-based cross-kernel check; or (b) document the fp16tc path as
non-bitwise and relax the production check for int8 on sm_86. Also worth documenting that
`attn_dec_fp16tc_on()` sits outside STRATA_SM86_PERF (an A/B with the perf stack off still
runs fp16tc).

**Separate issue: cvec_parity pending-write.** `cvec_parity` fails 2 checks on the same
vanilla build — "off, pending write: bitwise the fused read's folded write" (write+project
max |err| 6.21) and "on, pending write: the write, then the projection". Persists with
STRATA_SM86_PERF=0 and STRATA_QSA_DEC_FP16TC=0; the no-pending-write and add-mode checks
pass. Looks like the fused read's folded-write path in the cvec apply, independent of the
attention kernels. Repro: same build, `./cvec_parity`.

## Publication notes
- Throwaway identity per Jacob's standing practice; no credit, public priority record.
- Banked receipts backing every claim: parity-ctest.log + vanilla-control-ctest.log
  (2026-12-23-upstream-main-1223-rebase/), probe-merge-fp16tc-off*.log + phase1-env-probes.json
  (this dir), KL table (2026-12-23-engine-kl-main1223/).
