# Phase 4 — token_embd pinned-UVA audit (IQ4_XS rig)

2026-11-19. HyperQwen's `qwen3_5-embed-uva` patch keeps the quantized token embedding in pinned
host RAM behind a CUDA UVA view (+1.25 GiB VRAM on their bf16-embed stack, no measured decode
or prefill cost — the gather reads one row per token).

## Finding: already Strata's design, active on the house rig

`engine/src/core/native_head.cpp` (NativeEmbed::load) maps `token_embd.weight` out of the GGUF
into **mapped pinned host memory** by default; `STRATA_EMBED_VRAM=1` is the opt-in to move it
INTO VRAM (taken only with the table + 512 MiB free — the reverse trade for slow PCIe links).
The boot receipt on every house arm:

    strata generate: native pack: ... token embedding IQ4_XS in mapped host memory (322 MiB, 0.4 s)

So the 322 MiB IQ4_XS table is already off the VRAM budget and already counted toward the
expert cache's free-VRAM sizing — HyperQwen's trick is the status quo here, not a port.
Status: CLOSED (already implemented; no code change).

## Deferred: output.weight Q6_K -> calibrated int4

The other half of HyperQwen's head economics (GPTQ-calibrated int4 lm_head, -1.8 ms/step
combined with the int4 MTP module, KL 0.0029 / GSM8K flat) needs a GPTQ Hessian pipeline
Strata does not have; round-to-nearest int4 on the head cost +1.5% PPL in their measurements.
The draft-head slice of this idea IS pursued in Phase 5 (the draft head reads only the
draft-vocab rows of output.weight; shrinking the subset 106K -> 27K cuts that read ~4x with
no weight-format change). A dedicated requantized draft-head tensor remains future work:
pack-format change + dequant kernel + KL gate.
