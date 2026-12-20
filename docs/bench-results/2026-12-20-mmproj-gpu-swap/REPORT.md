# mmproj-gpu-swap port — GPU receipt (2026-12-20)

Port of buun-llama-cpp `--mmproj-gpu-swap` (commit 8e64d7a3a + the DFlash-sidecar/restore-guard
follow-ups) into strata's native engine + serve. Branch `mmproj-gpu-swap` in ~/strata-aimd.

## What it does
Between requests the engine frees its speculative drafter (MTP layer or DFlash2 pack) so the
separate `strata-vision` reader can load the mmproj on the GPU, encodes the picture (~1 s),
then recreates the drafter before the next generation. A resident-mode serve (`vram_elastic:
false`) whose expert cache cannot shrink still reads pictures on the GPU instead of the CPU.

## Receipt — orca MTP arm, RTX 3090, port 8091 (build-swap/strata, engine 0.1.80)
Config: house orca-trunk40 pack, `--mtp orca-rt-q4_0-dvocab --mtp-q4 all --spec 4`, turbo4 KV,
1M ctx, vision `gpu_swap: true`, own-tower reader + mmproj-Qwen4-35B-A3B-F16.gguf.

| step | result |
|---|---|
| boot expert cache (lazy reader, reserve 391) | **10240 slots** (all experts; resident reader would cost ~951 MiB ≈ 560 slots) |
| text baseline tg | 210 t/s, drafts accepted 122/214 |
| DRAFT FREE | **560 MiB** freed (the Q4 MTP layer) |
| GPU reader load + warmup | own tower on GPU, 0.2 s + 0.4 s, **951 MiB** |
| image probe | read "STRATA SWAP" correctly |
| DRAFT LOAD | **369 ms** (also 435 / 519 ms across runs) |
| image-turn decode | 216 t/s, drafts accepted 34/52 (drafter restored) |
| text-after tg | 209 t/s, drafts accepted 114/179 |

Full swap overhead ≈ 1.6 s for a GPU encode vs ~30–60 s on CPU.

## Receipt — DFlash2 arm (the house shape), reserve 391 UNCHANGED
Config: ud-iq4xs-hui pack, `drafting: dflash2` (quant-mind Q4_0 drafter, `--draft-fallback none`,
no MTP), int8 KV, `--resident-budget-gib 44`, reserve 391, vision `gpu_swap: true`.

| step | result |
|---|---|
| boot expert cache | **10240 slots** (all experts, reserve 391 — no bump needed) |
| DFlash2 drafter | 399 MiB Q4_0 weights + 170 MiB draft head |
| text baseline tg | 227 t/s, drafts accepted 75/166 |
| DRAFT FREE | **408 MiB** freed |
| GPU reader | own tower on GPU, 0.2 s + 0.4 s, 951 MiB (no CPU fallback) |
| image probe | read "STRATA SWAP" correctly |
| DRAFT LOAD | **dflash2 in 90 ms** (graphs recapture fast) |
| image-turn decode | **343 t/s**, drafts accepted 35/49 (DFlash2 restored) |
| text-after tg | 272 t/s, drafts accepted 113/180 |

The DFlash2 arm has more base free VRAM (int8 KV, 16.25 GiB cache) so 408 MiB freed + reserve 391
clears the reader's load peak at the house reserve — GPU vision with every expert resident. This
is the configuration the swap pays off most: no resident reader tax, no reserve bump.

## VRAM headroom (the one tuning knob)
The reader's GPU **load peak** exceeds its 951 MiB steady footprint (CUDA context + weights +
warmup transient). With the Q4 MTP freeing only 560 MiB:
- reserve 391 → ~1095 MiB free after DRAFT FREE → reader OOM at load → **CPU fallback** (safe;
  the conservative `swap_need_mib` default 1536 predicts this and restores the drafter immediately).
- reserve 1200 → ~1900 MiB free → **GPU encode succeeds** (9847 expert slots).

Guidance: size `--vram-reserve-mib` so `free_after_DRAFT_FREE ≥ reader load peak (~1536)`.
- **MTP arm** (frees ~560 MiB with `--mtp-q4 all`): reserve ≈ 1000–1200 for GPU vision.
- **DFlash2 arm** (quant-mind Q4_0 frees ~408 MiB; a larger Flash-Next DFlash2 pack frees more):
  measured GPU vision at house reserve 391 with all experts resident — the int8-KV arm's extra base
  free VRAM clears the reader peak. The swap pays off most here (no resident-reader tax, no bump).
- `vision.swap_need_mib` declares the reader footprint for the room gate (default 1536 = the
  mtmd planning figure; strata's own tower measures 951 steady, but keep the default so the gate
  only attempts GPU when there is real headroom — the reader's own OOM→CPU fallback is the net).

## Tests
- `serve.test_vision_swap` — 16 fake-engine tests (protocol parse, swap up/down ordering,
  idempotency, restore-on-failed-encode, CPU fallback, engine-refusal fallback, GEN routing). Green.
- `serve.test_slots serve.test_security serve.test_session_save_retry` — 79 tests. Green.

## Not ported (llama.cpp-specific, no strata analog)
buun's auto-fit context margin and kv-unified auto-enable ride llama.cpp's fitter / unified KV;
strata sizes its expert cache at boot around the drafter reserve and has its own KV, so the
runtime swap needs no boot-margin change. The drafter's per-lineage draft KV (MTP host copy /
DFlash2 ring log) is released by FREE and starts cold on the next request — drafts are poor for
the first rounds after a swap, never wrong (the verify window decides every token), exactly as
buun's recreated MTP context behaves.