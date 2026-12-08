# Three-way KV A/B on qwen4 (turbo4 / int8 / q4_0) — 2026-12-07 night

**Verdict: the Flash-Next turbo4 PP tax DOES carry to qwen4 — int8 buys +8–10% deep PP
(8K–60K) at tg parity, but taxes small-prompt PP −10–18% (284–1581 tokens), which is the
agentic-edit bread and butter. q4_0 ≈ turbo4 everywhere. Keep turbo4 for the mixed house
workload; int8-r16k is the candidate if work shifts deep-context-heavy.**

## Setup
Port binary (build-aimd16, spec4 lookup16 ramp=1) on all arms, 1M max-context, 2 alternating
rounds, matched battery. Arms: turbo4 (house), int8, q4_0, int8-r16k (int8 + kv-resident 16384).
All arms ran --kv-grow + conversation-cache-mib 4096 (added during boot debugging; uniform).
Needle recall PASS on every arm. Receipts: receipts-<arm>-r<N>.jsonl, meta-*.json.

## Results (2-round means)

| case | turbo4 | int8 | q4_0 | int8-r16k |
|---|---:|---:|---:|---:|
| pp2048 | 4265 | 4371 | 4205 | 4235 |
| pp8192 | 4938 | **5329 (+7.9%)** | 4912 | **5368 (+8.7%)** |
| pp32768 | 5213 | **5712 (+9.6%)** | 5150 | **5707 (+9.5%)** |
| pp60037 (needle) | 5191 | **5720 (+10.2%)** | 5142 | **5711 (+10.0%)** |
| pp1581 (edit prompt) | 3522 | 2936 (−16.6%) | 3608 | 2902 (**−17.6%**) |
| pp284 (board edit) | 1250 | 1125 (−10.0%) | 1294 | 1111 (−11.1%) |
| tg large-edit | 439.1 | 445.4 | 443.0 | 447.2 |
| tg needle60k | 196.0 | 200.3 | 201.6 | 204.9 |
| tg board-edit | 380.4 | 379.8 | 381.0 | 368.8 |
| KV arena @1M | 5.16 GiB | 10.31 GiB | 5.63 GiB | 10.31 GiB |
| expert slots | 9555 | 9442 (−113) | 9546 (−9) | **9540 (−15)** |

Per-round large-edit pp confirms the small-prompt tax is real, not one bad boot:
turbo4 3505/3539, q4_0 3573/3608, int8 2623/2936, int8-r16k 2960/2843.

## Interpretation
- **Deep PP:** turbo4's TCQ trellis decode inside QSA prompt-attention costs ~8–10% vs int8
  (the 10/09 Flash-Next kernel receipt: mode-5 128 regs/53KB smem = 1 block/SM vs mode-4's 2;
  qsa_prompt_attn per-chunk 1.77×). q4_0 (rotated scalar, mode-4) shows NO tax → the cost is
  the trellis decode, not the rotation. int8-r16k ≈ int8 (window size doesn't move PP).
- **Small-prompt PP:** int8 pays −10–18% at 284–1581 tokens (both rounds, both sizes) —
  mechanism unprobed (candidate: int8 KV append/quantize per-chunk overhead dominates when
  the prompt is small; at depth the attention-read savings dominate). STRATA_PREFILL_TIMING
  on int8 vs turbo4 at 1581 would settle it.
- **tg:** parity everywhere (±2%, noise); int8-r16k marginally best at depth (204.9 vs 196).
- **End-to-end:** edit (1581+1486): turbo4 3.80s vs int8-r16k 3.89s (+2.5% slower).
  Deep (60K+256): turbo4 12.87s vs int8-r16k 11.76s (−8.6% faster). Crossover ~8K prompt.
- **Footprint:** int8-r16k is VRAM-neutral (−15 slots, 0.16%) — the halved window offsets the
  2× cell bytes. KV RAM +5.15 GiB (10.31 vs 5.16), runtime headroom ~22 GiB on the 61 GiB box.
- **Quality:** int8 > turbo4 ≈ q4_0 (banked KL ladder); recall clean on all arms tonight.

## Operational finding — int8@1M boot is at the oomd edge
systemd-oomd KILLED the int8@1M boot twice (expert-load + pinning stage, ~27s in) with warm
page cache: the +5.15 GiB pin on top of PLE 20.3 + experts 21 + model-file cache crosses the
PSI threshold. Fix that worked: posix_fadvise(DONTNEED) the big model/pack files before boot
(evict_model_cache in tools_aimd/pp_ab.py) → int8 boots 56s cold / 20s warm, stable both rounds.
turbo4/q4_0 boot fine either way. **Adopting int8@1M would need this cache eviction (or an
oomd exemption / lazy KV arena) wired into every house restart.** kv-grow did NOT defer the
arena pin (boot still reports the full 10.31 GiB).

## Recommendation
- **House stays turbo4** (mixed workload: the small-prompt PP tax hits short edits, the edit
  end-to-end is +2.5% slower; turbo4 is the balanced default and boots cleanly).
- **int8-r16k** is a real option for deep-context-heavy sessions (+10% PP at 32K–60K, −8.6%
  end-to-end at 60K, quality up, VRAM-neutral) — but needs the boot-cache handling and a
  KL panel before adoption.
- **q4_0**: no reason to switch (parity with turbo4, +0.47 GiB, −9 slots).
- Next probe if pursued: STRATA_PREFILL_TIMING int8-vs-turbo4 at 1581 to explain the
  small-prompt tax; KL panel int8-vs-turbo4; 1M needle on int8-r16k.
