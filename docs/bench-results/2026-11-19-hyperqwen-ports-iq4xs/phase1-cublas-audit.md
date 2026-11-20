# Phase 1 — HyperQwen small-M cuBLAS cliff audit (IQ4_XS rig)

2026-11-19. HyperQwen's `gdn-ba-pad-small-m` patch: on their vLLM stack the GDN `in_proj_ba`
projection runs unquantized bf16 through cuBLAS, and at M=2..4 (exactly MTP-3 verify) cuBLAS
picks a 16x16 wmma kernel that is ~5x slower than at M=1 or M=5 (23.8 vs 3.9/4.9 us on a
[M,5120]x[5120,96] shape), costing ~1.8 ms/step across 48 GDN layers; padding to 5 rows
measured -4.8% short / -3.8% @25k step time.

## Finding: the cliff's regime does not exist on Strata's Flash-Next path

Code audit (no GPU needed — the dispatch is static):

1. **Family switch** (`engine/src/program/generate.cpp:3703-3715`): only `qwen35moe` GGUFs
   route to `src/qwen35` (the engine whose `f32mm` calls `cublasSgemm`, and only for T>8
   prompt chunks or the opt-in `STRATA_Q36_BLAS_F32` A/B arm; decode T<=8 runs the custom
   `k_gemv_f32` warp-per-row kernel). Flash-Next is `qwen4exp` → the CORE engine.
2. **Core decode projections** (`engine/src/core/layer.cpp:107-120`): custom
   `bf16_gemv` / `bf16_gemv_split` / `bf16_gemv_fp32_mmvf` warp-per-row kernels, plus MMVQ
   for quantized weights. No cuBLAS at any decode batch size, including spec-verify M=2..7.
3. **Core prefill** (`engine/src/prefill/gemm.cu`): cuBLAS IS present, but (a) below sm_80
   it is the bf16/fp32 fallback path (Turing/Volta/Pascal, #655/#540/#395), (b) on sm_86 the
   fused `strata_pf_own` WMMA kernels run the chunk GEMMs and cuBLAS keeps the beta=1
   remainder products (`STRATA_PREFILL_BF16X2`), and (c) every prefill GEMM has
   T = chunk tokens (hundreds..16384) and N = projection width (>=640) — never the
   M=2..4, N=96 skinny shape the cliff lives at.
4. `rg -l cublas engine/src/core engine/src/kernels` → zero hits (decode + attention are
   fully custom, incl. `native_flash_attn.cu`).

## Conclusion

Nothing to port: Strata's custom decode GEMVs already avoid the cuBLAS heuristic cliff by
construction, and prefill never presents the cliff shape. The HyperQwen finding remains
valid for vLLM/cuBLAS stacks; on this rig the equivalent risk would be a small-M anomaly in
`bf16_gemv` itself, which the fp16-state A/B (Phase 2) exercises at every verify batch size
anyway — no separate microbench warranted.

Status: CLOSED (audit, no code change).
