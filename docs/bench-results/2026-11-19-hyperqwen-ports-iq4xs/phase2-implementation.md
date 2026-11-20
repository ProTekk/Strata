# Phase 2 — fp16 GDN recurrent state: implementation notes

2026-11-19, branch `hyperqwen-ports`. Port of HyperQwen's optimization #3 (fp32 -> fp16 GDN
state, fp32 arithmetic; their PPL unchanged to three decimals on Qwen3.8-27B).

## Design

- **Storage flag**: `--gdn-state-fp16` (env `STRATA_GDN_STATE_FP16=1`), process-wide, set at
  boot BEFORE any session carve (`generate.cpp`, beside `native_gdn_set_enabled`).
  `strata::kernels::gdn_state_elem()` = 2 or 4 bytes per state value.
- **Kernels templated on the storage type** (`ST = float | __half`), arithmetic unchanged in
  fp32 registers; loads/stores through `gdn_ld`/`gdn_st` (round-to-nearest-even on store):
  - `gdn.cu`: gdn_step_kernel, gdn_conv_kernel
  - `fused_gdn.cu`: gdn_step_norm_kernel<SILU,ST>, gdn_conv_l2_kernel
  - `native_gdn.cu`: step<ST> (+ span alignment by elem)
  - `native_gdn_preprocess.cu`: conv_silu<ST> (+ span sizing)
  - `verify_kernels.cu`: commit body/kernel/layers, conv_commit (+layers), conv_l2_multi,
    conv_ab_kernel, norm_multi<ALL_OUT,Q,ST>, split<OUT,ST>, replay<MAXT,ST>
  Host wrappers keep their names, take `void*` state, dispatch on the flag via a generic
  lambda (one launch site per wrapper).
- **Session carve**: `SessionState.gdn_state` and `GdnBuffers.state/conv_state` are `void*`;
  row addressing through `core::gdn_row()/gdn_conv_row()` (byte math by elem). All 12 call
  sites in verify.cpp / session.cpp / prefill.cpp use the helpers.
- **Prefill boundary**: the prefill recurrence variants (quad/WMMA/cols/serial, KVA
  state-only) keep their fp32 state math UNTOUCHED. With the flag on, each layer's row is
  expanded into a per-device fp32 scratch (`pf_gdn_state32_scratch`, lazy cudaMalloc, serial
  per layer) before the GDN section and compressed back after — rounding happens at chunk
  boundaries, exactly like the decode path's per-step rounding.
- **Checkpoints stay fp32 on disk**: save D2H's the half bytes and host-expands
  (`gdn_h2f`); restore host-compresses (`gdn_f2h`) and H2D's; the VRAM-slot restore path
  compresses device-side. The async staging path is bypassed when fp16 (plain copy +
  conversion). Format-compatible with fp32-boot parked conversations. The host converters
  are bit-checked against the device's `__float2half_rn`/`__half2float` in the parity test
  (100K random + subnormal + round-to-even tie values).
- **Debug paths**: STRATA_STATE_HASH_GDN hashes the actual storage bytes; STRATA_DBG_NAN's
  finiteness dump expands fp16 rows.

## What it buys on this rig (geometry: 36 GDN layers, 817,152 values/layer)

- Per-slot state: 112.2 MiB fp32 -> 56.1 MiB fp16 (the rest of the 1.51 GiB slot session is
  QSA RoPE/KV, untouched).
- Per-step state traffic halved (read+write across 36 layers every decode/verify step).
- Expert cache count UNCHANGED (4666/4666 on the KL boots): the cache is sized before the
  session carve, so the freed bytes are session headroom, not extra slots. (Converting them
  to ~21 slots would mean shaving --vram-reserve-mib — not worth the activation risk.)

## Gates

1. `gdn_state16_parity` (new ctest): 300-step decode (plain/fused/conv), 50-step native,
   4-row verify commit — fp16-vs-fp32 state relative error bounds (2e-2 state, 2e-3 conv),
   finiteness, host-converter bit parity.
2. KL panel fp32||fp16 (hq_kl_state.py): code/doc/chat/doc8k, teacher-forced top-20.
3. Needle 32K/100K x depths 10/50/90 on fp16 + 2000-token drift generation at 100K both arms.
4. Speed A/B: hq_bench 5 cases x 2 rounds, same binary both arms.
5. Chunk-boundary invariance (Phase 3): fp32 hashes exact across --prefill 4096/16384; fp16
   hashes may differ (rounding at different boundaries) — reported, not failed.
