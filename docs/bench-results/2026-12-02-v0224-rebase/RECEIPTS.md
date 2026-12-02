# v0.2.24 rebase receipts — TurboQuant fork (house IQ4_XS), 2026-12-02

**Verdict: ADOPTED.** `~/strata-clean-rebase` rebased from upstream v0.2.19 (engine 0.1.65) onto
**v0.2.24+1** (`origin/main` `03bb4f48b`, **engine 0.1.72**). 74 fork picks, 4 real conflicts resolved,
zero unexpected code drift, full engine + vision build clean, **parity 6/6**, adoption boot healthy,
and deep tg **better** than 0.2.19 once measured with the correct warm-up order.

## Scope
- Upstream advanced **991 commits** (v0.2.19 `c6f6427d9` → `03bb4f48b`). New surface: Hy4-Flash GGUF
  clean-room engine, Inkling launcher, `--kv auto` final rule (NVIDIA now defaults **FP8**, was FP16),
  `--kv-prealloc` (CUDA VMM K/V growth), opt-in `--deterministic`, COMPACT codec refusals, owner/app
  GUI+Harness merge, and the **#4870 mid-coverage adaptive cache policy** (`STRATA_ADAPT_MID`, on for CUDA).
- Fork delta: **74 commits** (`git cherry` all `+`, none patch-equivalent). Branch `hyperqwen-ports`
  tip **`e9ab43ce7`**; `main` fast-forwarded to `03bb4f48b`; old tip kept at `backup/hyperqwen-ports-0219` (`a4dc896a3`).
- The house `--kv turbo4` is explicit, so upstream's new FP8 `--kv auto` default does not touch it.

## Conflicts (4) and resolutions
| file | upstream change | resolution |
|---|---|---|
| `engine/src/kernels/cuda/qsa_decode_attn.cu` | split `attn_chunk_kernel_pre75` into a `__device__ attn_chunk_pre75_body` + thin `__global__` wrapper | added our `int TIER=0` to **both** body and wrapper templates; wrapper passes `TIER` to the body call. Batched slots/rows pre75 wrappers stay TIER-less (turbo gated off them: `qsa_decode_attn_slots` returns false for kv_mode 4, `_batch_rows` forces per_row). |
| `engine/src/core/verify.cpp` | moved `streamed`/`rows_ok` declarations earlier + new `if (stream_opt_ok) { … kv_stream_resolve_groups }` branch | took `--ours`, re-applied the tiny `STRATA_TURBO_FUSE_ROT` delta (`fuse_tg`/`fused` after `bool streamed`; `fuse_tg ? 1 : 0` arg + `fused = fuse_tg` + `!fused` guard in the per-row batch tail). |
| `engine/include/strata/core/mtp.hpp` | added `STRATA_BATCH_MTP_FUSED` methods before `norm_rope` | kept them all + our `norm_rope(..., int fuse_rot = 0)`. |
| `terminal/serve/server.py` | added `model_arch == "hy4-flash"` 501 guard atop `slot_action` | kept the guard first, then our `if action == "forget"` branch (both additive). FORGET engine command + `StrataEngine.forget` + web/tests applied clean. |
| `docs/bench-results/README.md` | auto-generated index, upstream added community folders | **regenerated** with `tools/bench_results_index.py` (never hand-merge). |

The fp16-GDN megakernel gate (`use_mk = g_megakernel() && !gdn_state16_enabled()`, the 0.2.19 adaptation)
picked clean at 0.2.24 and compiles; `gdn_state16_parity` confirms correctness against 0.2.24's GDN.

## Zero-drift verification
Per-file normalized diff-of-diffs (`diff -U0 … | grep '^[+-][^+-]' | sort`, old range vs new range):
**333 of 335 files line-identical.** The 2 that differ are both benign (`diff-of-diffs.txt`):
- `docs/bench-results/README.md` — the regenerated index (upstream added receipt folders; expected).
- `engine/src/kernels/cuda/qsa_decode_attn.cu` — (a) upstream **independently** centralized
  `qsa_decode_attn_batch_rows`'s kv_mode via `attn_kv_mode(pools)`, so our old inline→`attn_kv_mode`
  change at that site correctly vanished from the delta (same end state); (b) our TIER threading
  adapted to the pre75 body/wrapper split. No fork feature lost.

## Build (CPU, CUDA 13.5, sm_86)
- Full engine `build/strata` (150 TUs) — **BUILD_EXIT=0**, no errors/undefined refs.
- Parity build `build-tests` (TESTS=ON) — clean.
- **Vision reader rebuilt**: `terminal/tools/vision` changed 0.2.19→0.2.24 (11 files, `vit_gpu.cu` +48),
  so the kept `build-vision-0216` binary was stale → fresh `build-vision-0224/bin/strata-vision`,
  house config `vision.exe` repointed. (0217/0219 had kept the 0216 binary; 0224 could not.)

## Parity gate — 6/6 (`ctest-parity.log`)
`qsa_prompt_attn_parity`, `kv_turbo_parity`, `qsa_merge_daily_parity_default`,
`qsa_merge_daily_parity_daily`, `gdn_state16_parity`, `rope_parity` — **100% passed, 0 failed** (23 s).

## Adoption boot (house serve :9000, engine 0.1.72)
- `expert cache 7069 slots, 16.12 GiB of VRAM`; pre-filled 7069/7069, slot 0 verified; loaded ~76 s.
- `vram_elastic:false` holds the reserve at **896 MiB** (not the 2048 auto-reserve).
- KV streaming 32768/262144 cells in VRAM, K/V in 1.55 GiB pinned RAM; MTP `rt-hq995` draft loaded.
- **Text probe**: "The capital of France is Paris." ✓
- **Image probe** (new vision reader): generated `vision-probe.png` ("magic number: 8347") → model
  answered **"8347"** ✓; log: `strata-vision: own tower (qwen3vl_merger, 27 layers, width 1152) loaded`.

## Deep A/B vs 0.2.19 — and a warm-up-order lesson
**The first probe falsely looked like a regression.** `probes.jsonl` ran tg@46080 as the *first*
substantial request after boot (cold route-resident routing): tg 67.2, hit 79.4%. The 0.2.19 harness
warms the lighthouse corpus at **4096 first**, then 46080 — so its 46080 decode hits a *warmed*
route-resident cache. Replicating that order (`isolate.py`, probes C/D) removes the gap entirely:

| metric @46K (prompt_n 44041, cold prefill, reused 0) | 0.2.19 adopted (probe G) | 0.2.24 C | 0.2.24 D | 0.2.24 mean |
|---|---|---|---|---|
| tg (tok/s) | 92.5 | 96.8 | 95.8 | **96.3 (+4.1%)** |
| expert hit rate | 85.0% | 92.7% (24027/25920) | 92.7% (24027/25920) | **92.7% (+7.7pp)** |
| pp (tok/s) | ~2715 | 2732 | 2747 | **2739 (parity)** |
| expert slots | 7169 | 7069 | 7069 | 7069 (−100) |
| drafts accepted | 20/27 | 21/29 | 21/29 | 21/29 |

- The hit pattern is **bit-identical across C and D** (24027/25920) — deterministic, not boot noise.
- **Fewer slots yet a higher hit rate**: 0.2.24's residency/eviction (the #4870 adaptive policy and
  routing) more than compensates for the ~100-slot loss (~250 MiB more pre-cache alloc). Expert
  *residency*, not slot count, is the binding constraint — confirmed again.
- Isolation probes A (`HC_UPMIX/Q80_ROWS1/EXP_MODE/PREFILL_CPU_SHARE_NT=0`) and B (`ADAPT_MID=0`)
  were run with the **cold order** and are therefore not valid isolation data (`isolation.jsonl`
  labels them); the warmed default C/D already beats 0.2.19, so **no new env override is needed**.

## House config / env (unchanged)
`--kv turbo4 --kv-resident 32768 --resident-budget-gib 46 --vram-reserve-mib 896 --spec 6
--mtp ~/Strata-data/mtp/rt-hq995 --gdn-state-fp16 --pcie-frac 0.00 --pool-workers 15`,
env `HC_Q8=1 ROUTE_RESIDENT=0.25 ATTN_DAILY=1 ROUTE_PRIOR=0 KVA=0 ROUTE_TAIL_SKIP=0
PREFILL_CPU_SHARE=0 QFUSE=0 LFUSE=0`, `vram_elastic:false`. The 0.2.19 `QFUSE=0 LFUSE=0` rule still
holds; 0.2.24's new defaults (incl. `ADAPT_MID` on) are deep-**positive** on this pack, left at default.
Only change: `vision.exe` → `build-vision-0224/bin/strata-vision`.

## Files
`pick-log.txt` (74), `range-diff.txt`, `diff-of-diffs.txt`, `ctest-parity.log`,
`isolate.py` + `isolation.jsonl` (A/B cold artifacts, C/D valid), `probes.jsonl` (cold-order artifact),
`cfg-*.json` + `server-*.log` (probe boots), `vision-probe.png`.

## Not done / follow-ups
- Fork push to `protekk/hyperqwen-ports` needs `--force-with-lease` (history rewritten); not pushed.
- Shallow pp@4K is boot-order dependent (not re-measured here); deep tg/pp are the integrating metrics.
- A full alternating old-vs-new A/B and a live-traffic acceptance check are the usual fuller protocol;
  this adoption rests on parity 6/6 + the deterministic warmed deep improvement + text/image probes.
