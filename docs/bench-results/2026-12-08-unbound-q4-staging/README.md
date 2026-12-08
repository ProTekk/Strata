# Unbound Q4_K_M staging (2026-12-08)

Staged the nokeep Qwen4-35B-A3B-Unbound Q4_K_M arm for strata (download + config
+ pack; NOT served — the Q8 arm remains house on :9000). `window.log` is the full
self-restoring staging run; highlights:

- Downloaded Q4_K_M `00001` (fe484b6f, 21.63 GiB) + `00002` PLE Q5_0 (4efe6316,
  13.11 GiB), sha256-verified against MANIFEST.tsv. MTP sidecar hardlinked (one
  1207 MTP drafter is shared across every quant in the repo).
- Split -> `unbound-q4-trunk40.gguf` (1021 tensors, trunk 40, 320 merged-tensor splits).
- **Mixed-precision wrinkle:** nokeep's Q4_K_M quantizes 11/40 layers with gate != up
  (0-9: gate Q4_K / up Q6_K; 39: gate Q6_K / up Q8_0). Strata's native expert blob is
  `[gate|up|down]` with ONE `gu_type` per layer, so `iq_pack` rejected it ("gate and up
  differ in type"). Fixed with `tools_aimd/qwen4_promote_mixed_experts.py`: those layers'
  gate (and up where needed) promoted to Q8_0 — finer than both Q4_K and Q6_K, so values
  are preserved to Q8_0 precision (round-trip rel err ~0.3%). The other 29 layers and
  every `down` tensor are untouched; the engine already supports per-layer `gu_type`.
  trunk40 grows 22.74 -> 24.79 GiB; 21 tensors promoted in-place; verify shows
  "mismatched layers after promotion: []".
- `iq_pack --compat-bf16` -> `packs/qwen4-unbound-q4`: index.txt 901 tensors / 253 served
  natively / arena 0.72 GiB; 384 conversions (140 exact, 244 rounded, max err 0.0078);
  native_experts.txt 40 layers, total expert bytes 21.69 GB; tokenizer exported.
- Config `strata-qwen4-unbound-q4.json` + `run-qwen4-unbound-q4.sh` staged on port 9000,
  reusing the calibrated `expert-profile-qwen4-unbound.bin` (Q4 is the same weights at
  lower precision, so the Q8-trace calibration transfers) and `unbound-rt-q8`.
- The promote step was oomd-killed twice with the Q8 house up (37 GiB pinned + trunk
  memmap cache + writer dirty pages spike PSI past systemd-oomd). The self-restoring
  window (`tools_aimd/q4_stage_window.sh`) ran it house-down successfully; house
  auto-restored via the EXIT/TERM trap.

Expected: 21.69 GB of experts vs the ~16 GiB on-card cache -> ~74% resident, between the
Q8 arm's 48% and orca IQ4's ~93% -> decode in the ~170-190 tok/s class. Not yet booted
(Q8 house is serving); a live A/B vs the Q8 / neutral arms is the pending validation.