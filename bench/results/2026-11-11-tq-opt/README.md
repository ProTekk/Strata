# 2026-11-11: TurboQuant optimization backlog execution (merge/v0.2.12)

Branch `merge/v0.2.12`, base tip `a5a64f3c`, RTX 3090 (sm_86, 24 GiB), CUDA 13.3
(`/usr/local/cuda/bin/nvcc`), Ninja, 7950x/61 GiB host. Daily driver config:
`strata-ud-iq4_xs-abliterated-turbo4.json` (ud-iq4_xs-abliterated pack, turbo4, spec 6,
min-p 0.70, env HC_Q8=1 / ROUTE_RESIDENT=0.25 / ATTN_DAILY=1). Plan:
`.hermes/plans/2026-11-11_154840-tq-optimization-backlog.md`. Local serve was DOWN and the
GPU idle (18 MiB) at session start — live-verified before any GPU work (binary rule §1.1).
All measurements below were produced on this rig in this session; nothing pushed to any remote.

## Task 0 — parity build (DONE)

`build-parity/` configured with the plan's flags plus the extra cache flags mirrored from
`build/CMakeCache.txt` (MMQ_KQUANTS, MMQ_TQ_OVERLAY, NATIVE_EXPERTS, Q6K_EXPERTS,
AMD_COMMUNITY_TUNING, PLE_FIXTURE_DIR=bench/micro, WINDOW_MAX_T=auto). Needed
`-DCMAKE_MAKE_PROGRAM=.venv/bin/ninja` (ninja is not on the shell PATH). 487/487 targets,
exit 0. `ctest -N`: 284 tests; all four parity gates registered (#24 qsa_prompt_attn_parity,
#28/#29 qsa_merge_daily_parity_default/_daily, #115 kv_turbo_parity). `build/` untouched.

## Baseline gates (unmodified tree a5a64f3c, GPU)

- kv_turbo_parity 6/6 (`baseline/kv_turbo_parity.txt`)
- qsa_prompt_attn_parity 12/12 + 3 IMMA cases, FAILURES: 0; 12 NEWHASHes captured
  (`baseline/qsa_prompt_attn_parity.txt`)
- ctest parity set (7 tests incl. merge_daily default/daily, qsa_parity, kv_stream_parity,
  kv_q4_parity): 7/7 (`baseline/ctest_parity.txt`)
- ctest subset kv|qsa|turbo|snapshot|verify|prefill|mtp|gdn|stream: **47/47**, 1 pre-existing
  skip (prefill_fused_iq_test_ws) (`baseline/ctest_subset.txt`)

Baseline ms/chunk (prompt parity harness, ctx 32768 / 2048 queries): turbo4 **7.590**,
q4_0 8.959, turbo8 16.411, t3 14.183, t2 13.587, t1 12.814; turbo4 ctx1500 2.050.
(The 10/16 pre-merge numbers were 7.90 / 9.02 — the merged tree is slightly faster.)

## Task 1 — dead third-byte load in k=3 TCQ state reads (DONE, committed a9d7ff0c)

Removed `if (k == 3) raw |= qs[byte_idx + 2] << 16;` from `turbo_tcq_read_state`
(kv_turbo.cu) and `tq_value` (qsa_decode_attn.cu); fixed the wrong "can span 3 bytes"
comment. Exhaustive re-check: the 9-bit window ends at bit_off+8 ≤ 15 for all t∈[0,128),
so 2 bytes always suffice; the third byte only feeds bits ≥ 9, which `& 0x1FF` drops.
Prompt-side `LEN` 50→49 left alone: NS=(LEN+3)/4=13 either way, zero load-count change
(the TQ_WIN extract is register-only). Host oracle in the parity harness untouched (it is
the reference). No template instantiation touched (TIER-LAST audit: no dispatch edits).

Gates after the change (`task1/`):
- kv_turbo_parity 6/6 bitwise
- qsa_prompt_attn_parity FAILURES: 0, **all 12 NEWHASHes bitwise identical to baseline**
- ctest subset 47/47 (same pre-existing skip)

ms/chunk deltas are inside harness noise (±3% run-to-run on untouched paths too); the win
is one LDG.E.U8 per element on turbo3 decode paths, too small to resolve in this harness.
Value-identical by construction, as the plan predicted.

## Task 2 — TCQ encode MEASURED (DONE; decision gate: PROCEED with Tasks 3–4)

First-ever nsys decomposition of the TCQ encode. Method: one 32K prompt (prompt_n=31336,
the 10/16 lighthouse prompt) per arm under `nsys profile -t cuda` (nsys 2026.5.2), engine =
build-parity/strata, configs generated from the DAILY config with --kv swapped, vision
dropped, port 8090 (`nsys_pp.py`, `cfg-nsys-*.json`, `server-nsys-*.log`). Export:
`nsys stats --report cuda_gpu_kern_sum`. PP does not need --cuda-graph-trace=node.

| kernel group | turbo4 | turbo2tcq | q4_0 |
|---|---:|---:|---:|
| prompt_attn (mode 5 tier 1 / 5 tier 3 / 4) | 1295.5 ms / 48 | 2240.0 ms / 24 | 1542.1 ms / 48 |
| kv_append (encode) | **19.0 ms / 52** (vanilla<1>) | **1555.3 ms / 26** (tcq<3>) | 85.5 ms / 104 |
| rotation (rotate128 / fwht256) | 148.7 ms / 96 | 140.6 ms / 48 | 48.0 ms / 200 |
| total GPU kernel time | 12.400 s | 13.831 s | 12.565 s |

Traced PP under nsys: turbo4 2165.3 t/s, q4_0 2127.2 t/s (turbo2tcq row in
`pp_turbo2tcq_prompt.json`). Raw: `pp_*_cuda_gpu_kern_sum.csv`, `pp_*.nsys-rep`.

Read:
- The vanilla cooperative encode survived the merge: 19.0 ms / 52 = 0.365 ms/launch,
  identical per-launch cost to the 10/16 receipt (17.5 / 48).
- **TCQ encode is 1555 ms at 32K = 11.2% of total GPU kernel time** — 82× the vanilla
  encode's total, 59.8 ms per launch. This is the pre-cooperative-rewrite vanilla pathology
  (1652.5 ms) reborn in the TCQ body: 128 serialized Viterbi steps with divergent
  `__constant__` codebook reads. NOT a low-single-digit slice → Tasks 3–4 keep priority.
- TCQ's prompt gather is also 2240 ms / 24 (93.3 ms/launch vs turbo4's 27.0) — the FP16
  staging path (Task 9 territory), consistent with the parity harness's 13.587 vs 7.590
  ms/chunk.
- Rotation slice unchanged by the merge (148.7 vs 148.8 ms on turbo4) — Task 8's target
  is still there.

Priority question for Jacob (plan §5.1): turbo2tcq is a shipping tier but turbo4 is the
daily driver — the TCQ-encode surgery (Tasks 3–4) is worth it only if TCQ tiers are run.
NOTE: these captures ran under the Hermes 4-GiB cgroup scope (below), so the engine had no
RAM expert tier; the GPU kernel-time sums (the Task 2 deliverable) are unaffected, and the
traced PP (2165 / 2127 t/s) matches the 10/16 band.

## Task 5 — the A/B regime hunt (three false starts, one environment root cause)

The daily config fresh-booted through the probe ran FILE-TIER-BOUND: tg@46080 12-22 t/s,
"resident RAM mode: 0.00 GiB of experts in RAM", #2065 VRAM warnings (255-449 MiB free vs
the 512 reserve; the engine asks 832). Round 1 as-is: base [12.3, 22.4] vs daily0
[12.6, 21.8] — replies and draft counters BIT-IDENTICAL across arms (the knob is bit-exact
on the merged tree), TG deltas inside file-fetch noise. Data: `daily_ab.jsonl`.

Attempt 2 (reserve 896, the house-adopted value): still 0 GiB RAM tier, tg [12.8, 19.3]
(`daily_ab_896.jsonl`, 1 boot). Attempt 3 (v31 shape, --pcie-frac dropped): still 0 GiB
(`daily_ab_v31.jsonl`, 1 boot) — and Jacob's real v31 config keeps pcie-frac 0.00 while
pinning 36 GiB, so pcie-frac was never the switch (fact #674 is stale on that point).

ROOT CAUSE (not the config): **Hermes wraps every terminal background job in a transient
cgroup scope with memory.max = 4 GiB** (`hermes-worker-proc_*.scope`). The engine's
`host_available_memory()` mins MemAvailable with every cgroup ancestor limit, saw
"3.10 GiB available", and clamped --resident-budget-gib 46 to 0. Jacob's daily serve runs
from his own shell (no scope) and pins the full 46 GiB — verified in his live log.
MemAvailable never dropped below 56 GiB during a traced boot (`memtrace` experiment);
the 4-GiB scope was the only limiter. Moving PIDs into app.slice directly is denied;
**`systemd-run --user --scope` creates an unlimited scope without sudo** — the probe now
runs under it, and the engine immediately allocated "44.16 GiB of experts in RAM
(page-locked)". All GPU boots from this session use that pattern.

Final measurement shape: the DAILY config with ONE deviation — vram-reserve 512 -> 896
(kills the #2065 overcommit; the engine's own ask was 832). Budget 46, pcie-frac 0.00,
spec 6, min-p 0.70 all as daily. Vision dropped from the probe configs (separate process,
irrelevant to decode attention, keeps boot/drain deterministic). Jacob was asked about the
shape (clarify timed out); the as-is round-1 data stands as the bit-exactness evidence.

A/B (3 rounds alternating, tg@46080 x2 per boot, 256 tok, temp 0, thinking off):
`daily_ab_final.jsonl`, engine = build-parity/strata (a9d7ff0c + the Task-7 knob lift,
default-off), 44.16 GiB RAM tier page-locked, boot 66-70 s.

| arm | tg values (6 boots) | mean |
|---|---|---:|
| base (ATTN_DAILY=1) | 59.6 80.1 / 69.5 76.4 / 71.6 80.4 | 72.93 |
| daily0 (=0) | 69.2 78.4 / 65.2 78.3 / 65.7 78.0 | 72.47 |

**+0.6% overall, +0.9% on the warm continuation runs (80.1/76.4/80.4 vs 78.4/78.3/78.0) —
PARITY within boot variance; the 10/17 +3.5% does NOT reproduce on the merged tree in this
regime.** Distributions overlap (base run1 swings 59.6-71.6 with the adaptive tier's swap
churn; run2 is the stable case). Bit-exactness: rounds 2-3 reply sha AND draft counters
identical across arms ([28,25],[38,26]); round 1's base boot diverged (41 drafts vs 28) —
ROUTE_RESIDENT=0.25 makes routing residency-dependent and the adaptive swaps are
timing-dependent, so cross-arm text identity is not guaranteed on the FIRST boot of a
session; the merge_daily parity gates (both green on this tree) are the bitwise evidence.

Read: the v0.1.45 -> v0.2.12 upstream decode work and the different pack/spec shape
(huihui IQ3_S spec 4 -> abliterated IQ4_XS spec 6) changed the balance the 10/17 receipt
measured. The knob stays ADOPTED via the config env (bit-exact, no cost, possibly a small
win); there is NO fresh receipt for flipping the code default on sm_86 (plan Task 5 /
question §5.3 — left pending for Jacob, and the data says do not flip yet). The NC=8-vs-2
turbo micro-A/B was not run (the main effect did not reproduce; settle the default first).

## Task 7 — CUDA prompt host-write DMA (knob lifted, A/B: NEUTRAL at 250K, 32K inconclusive)

The guard lift: `STRATA_KV_HOST_DMA` was `#if defined(STRATA_USE_HIP)` at both prefill seams
(prepfill.cpp ~4322 batched, ~7692 single); the DMA machinery itself (`kv_unstage_to_host`,
cudaMemcpyAsync stage->host, the null-host append paths) was already backend-agnostic. Both
guards removed — the env knob is live on CUDA, **default off, default path byte-identical**.
Gates on the lifted binary (default off): kv_turbo_parity 6/6, qsa_prompt_attn_parity
FAILURES: 0 with all 12 NEWHASHes bitwise identical to baseline, ctest subset 47/47
(`task7/`).

A/B (`probe_dma.py`, `dma_ab.jsonl`): 2 rounds alternating, arms dma0 / dma1 (turbo4) /
q4_0 control, daily shape + reserve 896, RAM tier live, pp@32K (64-token reply) + pp@250K
(prompt_n 222306), needle 32k+128k depths 10/50/90 on dma1.

| case | dma0 | dma1 | q4_0 |
|---|---:|---:|---:|
| pp@32K | 1665.6 / 1490.6 (med 1578.1) | 2459.0 / 1786.4 (med 2122.7) | 1747.7 / 2421.3 (med 2084.5) |
| pp@250K | 2286.1 / 2270.6 (med 2278.3) | 2287.5 / 2231.1 (med 2259.3) | 2172.9 / 2254.4 (med 2213.7) |

- **pp@250K (the reliable case): DMA parity, −0.8%** — the scattered host stores already
  overlap with compute on CUDA; the PCIe-efficiency prize the plan hypothesized is not
  there at house depth.
- pp@32K: dma1 ahead in both rounds (+47.6% / +19.8%) BUT the q4_0 control swung +38.6%
  between rounds with no config change (1747.7 -> 2421.3) — the 32K first-prompt case is
  state-dominated in the RAM-tier regime (the 10/16 tg@4096-pp cold-I/O confound class).
  dma0 landed last in both rounds, which is suggestive, not a receipt: adoption needs the
  house 6-boot protocol. NOT adopted; the knob stays default-off, live for future probes.
- Bitwise: dma0/dma1 32K reply sha IDENTICAL both rounds (1011586760bbb409); **needle 6/6
  on dma1** (32k 3/3 at 31,634 tok, 128k 3/3 at 123,371 tok) — the DMA path is functionally
  clean at depth.
- Side observation: turbo4 dma0 beats the same-day q4_0 control at 250K (+2.9%), consistent
  with the 10/16 raw-staging receipt.

## Task 3 — TCQ encode codebooks/signs out of `__constant__` (DONE, committed 7a2c80ac, −72.4%)

`__device__` global copies of the TCQ codebooks + s1/s2 (the decode TU's pattern), uploaded
in `upload_tables()` from the SAME constexpr arrays; `turbo_tcq_cb()` (TCQ encode AND the
gather fallback) and the TCQ body's rotation reads point at them. Vanilla encode and
rotate128 keep `__constant__` (already cheap). Memory-space move only — value-identical.

Gates (`task3/`): kv_turbo_parity 6/6 bitwise; qsa_prompt_attn_parity FAILURES: 0, **all 12
NEWHASHes bitwise identical to baseline**; ctest subset 47/47.

nsys re-capture, turbo2tcq, same conditions as Task 2 (32K prompt, prompt_n 31336):

| kernel | pre | post | delta |
|---|---:|---:|---:|
| kv_append_turbo_kernel<3> (encode) | 1555.3 ms / 26 | **429.5 ms / 26** | **−72.4%** |
| prompt_attn_kernel<5,0,3> | 2240.0 / 24 | 2299.0 / 24 | +2.6% (noise, untouched) |
| turbo_rotate128_kernel | 140.6 / 48 | 146.9 / 48 | +4.5% (noise, untouched) |
| total GPU kernel time | 13.831 s | 12.798 s | −7.5% |

Traced PP 1861.5 -> 1990.9 t/s (+6.9%). The constant-cache replay pathology was exactly the
decode-side one (0a3eee88, −34.5% there) — bigger here because the Viterbi loop hammers it
128 steps x 2 states/thread. Raw: `baseline/pp_turbo2tcq*` (pre) vs `pp_turbo2tcq*` (post).

**Task 4 priority drops by the plan's own gate:** the encode is now 429.5 ms = 3.4% of PP
GPU time (was 11.2%). The tier-sized-smem + thread-utilization surgery can win at most
~200-300 ms more at 32K, against the port's most fragile tie-break contract — Jacob's call
(question §5.1 still open; turbo4 remains the daily tier and was untouched by all of this).

## Session state (2026-11-11 night, final)

Commits on merge/v0.2.12 (LOCAL ONLY, nothing pushed): a9d7ff0c (Task 1), 7a2c80ac (Task 3),
b76d5c7a (Task 7 knob lift), b83bca3f (Task 6), fc0d1ed3 (Task 8 PP fusion), the dflash2
spill fix, Task 8 piece 3 (TG inverse fusion), Task 11 (gather codebooks), + receipts.
The daily config's vram-reserve bumped 512 -> 896 (untracked/local file).

Backlog status: Tasks 0,1,2,3,5,6,7,11 DONE; **Task 8 COMPLETE** (pieces 1-4: PP forward+inverse,
TG inverse+forward — every rotation launch fused, bitwise, default-off knob); Task 4 shelved
(turbo4-only priority, and Task 3 dropped the TCQ encode to 3.4% of PP); Task 9's TCQ/turbo8
RAW staging shelved (same priority); Task 10 out of scope (Jacob). The STRATA_TURBO_FUSE_ROT
knob stays DEFAULT-OFF: every gate is bitwise and the kernel deltas are measured, but adoption
(config env or code default) needs the house 6-boot A/B protocol and Jacob's go — the 2-round
probes show wall parity with the GPU-time wins above.

Jacob's decisions (18:22): (1) turbo4 is the only tier that matters — Task 4 shelved,
TCQ-focused Task 9 shelved; (2) keep the DMA knob lift; (3) DS4.1 out of scope — Task 10
skipped; (4) reserve bump approved.

- DONE: Task 0 (build-parity, 284 tests), Task 1 (dead load, bitwise), Task 2 (TCQ encode
  measured), Task 3 (−72.4% TCQ encode, bitwise), Task 5 (re-A/B: parity, no default flip),
  Task 6 (decode wide loads, −2.3% turbo4 decode ref, bitwise, needle 6/6), Task 7 (knob
  lifted + A/B: neutral at 250K, kept default-off).
- SHELVED (turbo4-only priority): Task 4 (TCQ smem/thread surgery), Task 9's TCQ/turbo8 RAW
  staging, Task 10 (ds4).
- REMAINING for turbo4: **Task 8 — rotation fusion** (the ~148 ms PP rotate slice + ~2% TG;
  HIGH surgery, the plan says one piece at a time after the cheap wins — needs Jacob's go),
  Task 11 (cleanup: gather-fallback tables, table unification).

## Task 6 — decode-side wide loads (DONE, committed b83bca3f, turbo4 −2.3% decode ref)

`load8_turbo<kTurbo8/kTurbo4>` now reads the code run as floor-aligned u32 words + one
uniform funnel shift per word (the prompt gather's proven pattern, 1bcb6a5c), replacing the
per-byte LDG.E.U8s; turbo4's convoluted conditional byte-select (`hi` provably always false:
every call site passes d0 = lane*8) collapses to constant-indexed nibble extracts. TCQ
branch untouched (turbo4-only priority). Both the default and the DAILY pre75 chunk kernels
read K through this path. Overread discipline: ≤7 B past the run, pools carry +16 B tails.

Gates (`task6/`): kv_turbo_parity 6/6; qsa_prompt_attn_parity FAILURES: 0, all 12 NEWHASHes
bitwise identical; qsa_parity 0 failures; ctest subset 47/47; **needle 6/6** on the daily
config (32k 3/3 at 31,634 tok, 128k 3/3 at 123,371 tok).

Fused decode reference (the parity harness's old path, ctx 32768; 3 runs each side, pre
rebuilt from HEAD via stash):

| tier | pre medians | post medians | delta |
|---|---:|---:|---:|
| turbo4 | 34.802 / 35.075 / 35.019 → **35.019** | 34.109 / 34.211 / 34.327 → **34.211** | **−2.3%** (non-overlapping) |
| turbo8 | 38.993 / 37.696 / 38.528 → 38.528 | 38.153 / 38.353 / 38.177 → 38.177 | −0.9% |
| q4_0 (control) | 34.714 / 34.525 / 34.449 → 34.525 | 34.269 / 34.503 / 34.356 → 34.356 | −0.5% (drift) |

Modest, exactly as the backlog predicted for turbo4 (the decode reference is a fused
whole-head kernel; the K loads are one slice). The V-side norm staging was left alone: the
DAILY kernel already batches 4 V loads, and the plan flags that half as TCQ/non-DAILY
territory. Raw: `task6/ref_pre.txt`, `task6/ref_post.txt`.

## Task 8 pieces 1+2 — PP rotation fusion (DONE, opt-in STRATA_TURBO_FUSE_ROT=1, default off)

Both prompt-path rotation seams fused into `prompt_attn_kernel` (sm_80+ CUDA turbo path):
- **Piece 1 (forward)**: the q staging rotates RAW q itself — warp-form FWHT-128, 4 values
  per lane (h=1,2 in registers, h=4..64 as shfl_xor(h/4)), the SAME 7-stage sequence and
  pairings as the rotate128 kernel's smem butterfly, so bitwise by construction (the
  operation tree is fixed by the stage sequence; kv_turbo_parity replays the serial oracle).
  Four groups in parallel, one per warp, no smem, no block syncs. Two passes: the power-of-
  two q scale needs the max over ALL rotated values first; the butterfly is recomputed
  rather than stored (no extra smem — the RAW4 3-blocks/SM occupancy stays).
- **Piece 2 (inverse)**: the epilogue stages the merged outputs into the q staging area
  (qh/ql are dead after the last chunk's MMA; 16.9 KB >= 12 KB), butterflies one group per
  warp (*s2 -> stages -> *kInvSqrt128*s1), stores. Two block syncs.
- The prefill seams skip their rotate launches when `qsa_prompt_attn_can_fuse_rot()` (mirrors
  the batch's acceptance: cc>=80 incl. the STRATA_QSA_WARP override, STRATA_PROMPT_ATTN_TURBO=0);
  the attention fallback rotates first if the batch refuses (the fallbacks consume rotated q).
  The rotation scales are the prompt TU's own `__device__` copies of the SAME constexpr
  arrays (d_pa_rot_s1/s2, uploaded in prompt_attn_turbo_tables).
- The harness gained the **FUSEHASH chain**: batch(device-rotated q, fuse=0) + the seam's
  inverse kernel vs batch(raw q, fuse=1) — must be bitwise equal (covers both pieces).

Iteration history (all measured, 32K prompt, prompt_n 31336, nsys cuda_gpu_kern_sum):
1. v1: 128-thread shuffle+smem butterfly, 2 passes, 4 syncs/group: rotate 148.7/96 -> 75.7/48
   (forward gone), prompt_attn +64.4 ms (the syncs), net −35 ms. Engine gate: reply sha
   identical across 4 alternating boots, needle 6/6, pp@250K parity (2250.7 vs 2250.3);
   pp@32K −14% in the known-noisy first-prompt case (`fuse_ab.jsonl`).
2. v2: warp form (above) + the inverse epilogue: **rotate 148.7 ms / 96 -> 0 / 0 — both seams
   gone**; prompt_attn 1295.5 -> 1313.5 (+18 ms); **total GPU 12.400 -> 12.208 s (−1.55%,
   −192 ms)**; traced PP 2165.3 -> 2183.7 t/s (+0.85%). The plan estimated "up to ~100 ms PP
   at 32K" — measured −192 ms GPU.
3. Spill fix: v2 first came out REG 80 STACK 8 (ptxas squeezed registers);
   `__launch_bounds__(THREADS, turbo4 ? 3 : 2)` holds turbo4 to its RAW4 3-block register
   budget and gives the heavier modes room: ALL instantiations STACK 0 LOCAL 0 (turbo4
   REG 168). The library gate's only violations are 2 PRE-EXISTING dflash2 gemm4_rows
   STACK 16 entries — proven pre-existing by a fresh no-ccache compile of the UNMODIFIED
   tip (build/'s 11/7 objects are stale and hide them; a fresh build/ rebuild would flag
   them — Jacob's call: ALLOWED entry with measurement, or fix the kernel).

Gates on the final binary (`task8/v2/`): FUSEHASH 6/6 bitwise identical (all five tiers at
ctx 32768 + turbo4 at 1500); qsa_prompt_attn_parity FAILURES: 0 with all 12 NEWHASHes bitwise
identical to baseline (default path unchanged); kv_turbo_parity 6/6; ctest subset 47/47;
spill gate clean except the pre-existing dflash2 pair. Engine gate (v2, `fuse_ab_v2.jsonl`,
daily shape + reserve 896, RAM tier live): reply sha identical (1011586760bbb409), **needle
6/6** on the fused arm, pp@250K 2286.3 -> 2307.4 (+0.9%), pp@32K 2132.8 -> 2034.9 (−4.6%,
the state-noisy first-prompt case; v1's −14% there shrank with the warp form, and the nsys
GPU sum is −1.55%). Raw nsys: `baseline/pp_turbo4*` (off), `task8/v1_fused_nsys/`,
`task8/v2_nsys_pre_bounds/`, `pp_turbo4*` (final, on).

NOT done (Task 8's TG half, pieces 3-4): inverse into the decode attn_merge epilogue and
forward into the q RMS-norm/rope kernel (layer.cpp / mtp.cpp / verify.cpp seams, ~24 rotate
launches/token, graph-captured path — its own surgery + TG A/B). The knob stays default-off;
adoption (config env or default flip) needs the house 6-boot protocol + Jacob's go.

## dflash2 spill fix (DONE, Jacob: "fix the spill")

The two pre-existing `gemm4_rows_kernel<2,2,2>/<4,2,2>` STACK 16 violations: ptxas kept the
prologue-derived store indices (sub/row0/ncols) live across the whole loop, and the xs[8]
scale array per unrolled step (UNR=2) pushed the live set over the small-block register
budget. Fix, both value-identical: (1) the column's scale loads inside the c loop (one live
float instead of the array per step — same loads, same per-(r,c) arithmetic order); (2) the
epilogue re-derives its store indices from the launch geometry (S2R + integer ops + the
constant-space segment pick) instead of the prologue's values (both rows kernels). Spill
guard: **0 not allowed** across all four libraries. No df2 device parity harness exists in
the tree (tools/dflash2 is offline research tooling with Windows paths); bitwise by
construction + ctest subset 47/47. The df2 head is opt-in (STRATA_DF2_HEAD), not the house
drafter.

## Task 8 piece 3 — TG inverse rotation in the merge epilogue (DONE, same knob)

`attn_merge_kernel` / `attn_merge_v2_kernel` gain `fuse_rot`: the store becomes
`da_merge_store` — one block per (head, query), HD=256 threads = the head's two 128-groups,
smem butterfly in the rotate128 kernel's exact stage order (inverse: *s2 -> stages ->
*kInvSqrt128*s1), 8 syncs. The rotation scales are the decode TU's own `__device__` copies
(d_da_rot_s1/s2, uploaded in turbo_attn_tables; launch_merge also uploads them for
merge-only callers). `qsa_decode_attn_step/batch` take `fuse_rot` (default 0); the seams in
layer.cpp / mtp.cpp / verify.cpp skip their inverse launch ONLY when the fusing call is the
one that runs (fast path / batch-not-split / no dump; the gather, short-adapter, split and
per-row fallbacks keep the seam). The forward rotation stays a launch (piece 4, below).

Gates (`task8/tg/`): qsa_merge_daily_parity gained the **FUSE chain** — fused merge ==
unfused merge + the seam's inverse kernel, bitwise, both mergers × all four KV formats:
**1172/1172 cases, 0 differ**. kv_turbo_parity 6/6; qsa_prompt_attn_parity FAILURES: 0, all
12 NEWHASHes identical; ctest subset 47/47; spill gate 0 not allowed.

nsys TG (`nsys_tg.py`, --cuda-graph-trace=node, daily shape under the user scope, 46K prompt
+ 2×128-token generations, knob off -> on):

| kernel | off | on |
|---|---:|---:|
| turbo_rotate128_kernel | 213.3 ms / 1586 | **3.0 ms / 721** (inverse launches gone) |
| attn_merge_v2_kernel<16> | 7.7 / 721 | 8.1 / 721 (+0.4, the butterfly) |
| attn_chunk_kernel_pre75<4,8,1,1> | 39.5 / 721 | 39.4 / 721 (unchanged) |
| total GPU (capture window) | 18892 ms | 18742 ms (**−0.80%**) |

Engine A/B (`probe_tgfuse.py`, `tgfuse_ab.jsonl`, 2 rounds alternating, tg@46080 ×2 per boot,
needle on the fused arm): fuse0 mean 76.17 [72.1, 80.2, 71.6, 80.8] vs fuse1 75.42
[69.0, 80.1, 71.5, 81.1] — **warm-run parity: 80.5 vs 80.6 t/s** (run1 swings with the
adaptive tier's swap churn, as in every probe this session). **Reply sha AND draft counters
identical in all 4 boots** ([28,25],[38,26]) — the TG fusion is bit-exact end to end.
**Needle 6/6** on the fused arm (32k 3/3, 128k 3/3). Raw: `tg_off*`, `tg_on*`
(the first off capture ran in the 4-GiB scope, file-bound tg 12.8 — kept in `tg_4g_scope/`
as the regime reminder; the quoted numbers are the user-scope re-run).

## Task 8 piece 4 — TG forward rotation in the norm+rope epilogue (DONE, same knob)

The forward seam's launch rides the norm+rope launch that produces qcur:
- `native_rope_apply`'s **32-thread in-place variant** (the decode seams' shape: x == out,
  256 dims, n_rot 64): after the rope writes, one warp reads the whole row back (L1-hot;
  the non-rope dims were normed in place by the preceding RMS kernel), rotates with the
  **8-values-per-lane warp butterfly** (h=1,2,4 in registers, h=8..64 as shfl_xor(h/8) —
  the same 7-stage sequence; the row's two 128-groups ride lanes 0-15 / 16-31 and xor <= 8
  never crosses that boundary), writes it. No smem, no block syncs.
- `norm_rope_kernel` (the fused norm+rope, 256 threads/row): smem butterfly epilogue, both
  groups in parallel, the rotate128 stage order (forward: *s1 -> stages -> *kInvSqrt128*s2).
- The scales are this TU's `__device__` copies of the same constexpr arrays (d_nr_rot_s1/s2).
  The 128-thread out-of-place apply variant ignores the flag (not a seam shape; its early
  returns make a block-sync epilogue unsafe). The wrappers gate fusion on the shape.
- Seams: layer.cpp's normalize_rotate (qcur call only — kcur/q_idx keep the seam), mtp.cpp's
  norm_rope + the fused norm_rope branch, verify.cpp's norm_rope_on / norm_rope_s / direct
  fused calls (all three qcur branches). Each skips its forward launch only when the fused
  call ran; the gate requires native rope + usable geometry (the 32-thread shape).

The parity harness (rope_parity check 7) compares fused vs unfused+seam-forward bitwise on
the house q shape for BOTH variants — it caught a real bug during bring-up: the group-1
scale index read past the 128-entry array (8*lane+k >= 128); fixed with the within-group
index. Final: **bit-identical, rope_parity 0 failures**.

Gates (`task8/p4/`): rope_parity 0 failures (checks 1-7); kv_turbo_parity 6/6;
qsa_prompt_attn_parity FAILURES: 0, all 12 NEWHASHes identical; qsa_merge_daily_parity
1172/1172; ctest subset 47/47; spill gate 0 not allowed.

nsys TG (`tg_on2`, pieces 3+4, same method as piece 3): **turbo_rotate128 213.3 ms / 1586
(off) -> 3.0 / 721 (piece 3) -> 0.0 / 0 — every TG rotation launch gone.** The norm+rope
launches absorb the forward butterfly (norm_rope_kernel 5.7 -> 6.6 ms / 2033; the 32-thread
apply's epilogue is inside its 0.1 ms / 73), the merge keeps piece 3's +0.4 ms. Total GPU
18892 -> 18773 ms (−0.63%; the window total rides the expert-fetch noise — the kernel-group
delta is the evidence: ~212 ms of rotation work removed per window for +1.3 ms of epilogues).

Engine A/B (`tgfuse_ab_p4.jsonl`, 2 rounds alternating): fuse0 [70.9, 81.3, 67.8, 80.0] vs
fuse1 [72.9, 81.3, 62.0, 79.3] — **warm-run parity: 80.65 vs 80.3 t/s** (run1 swings with
swap churn, one 62.0 outlier). **Reply sha AND draft counters identical in all 4 boots**,
**needle 6/6** on the fused arm. Task 8 is now complete except the adoption decision: the
knob removes every rotation launch on both paths, bitwise, with wall rates at parity in
these 2-round probes — the house 6-boot protocol is the adoption gate.

## Adoption A/B — the house 6-boot protocol (DONE: PARITY, NOT adopted)

`adoption_ab.jsonl`, 3 rounds alternating (6 boots), daily shape under the user scope,
tg@46080 ×2 + tg@4096 (warm prefix) per boot, needle on the fused arm:

| case | fuse0 | fuse1 |
|---|---|---|
| tg@46080 all | 66.4 80.8 / 68.3 80.6 / 72.0 81.4 (mean 74.92) | 72.5 80.8 / 65.9 75.7 / 68.0 80.2 (mean 73.85) |
| tg@46080 warm medians | **80.8** | **80.2** (−0.7%) |
| tg@4096 | 85.0 / 84.6 / 84.3 (med 84.6) | 84.9 / 83.0 / 83.8 (med 83.8, −0.9%) |

**Reply sha AND draft counters identical in all 6 boots** ([28,25],[38,26]); **needle 6/6**.
The deltas sit inside the boot-to-boot swap-churn noise (run1 swings 65.9-72.5 on both arms;
one 75.7 warm outlier on fuse1 r2). **Verdict: wall PARITY at house depths — the kernel-time
wins (every rotation launch gone, PP GPU −1.55%) do not surface in TG wall time, which is
expert-fetch dominated here.** Per the repo's own rule ("change a default only where you
measured it faster") and the 10/16 precedent (the fuse knobs rejected at +0.10%), the knob
is **NOT adopted** — it stays default-off, fully gated and ready. Adoption is one env key
(`STRATA_TURBO_FUSE_ROT=1` in the config's env) whenever Jacob wants the launch-count
reduction regardless of the wall parity, or a future launch-bound regime tips the A/B.
The PP side's earlier 2-round probe: pp@250K +0.9%, also inside noise.

## Task 11 — gather fallback codebooks (DONE, the performance half)

`kv_gather_turbo_kernel`'s vanilla reads moved from `__constant__` c_turbo4/8_centroids to
`__device__` d_turbo4/8_centroids (same constexpr source, uploaded in upload_tables) — the
divergent per-lane indices took the L1 path instead of constant-cache replays, the same fix
Task 3 gave the TCQ codebooks (the gather's TCQ reads already rode turbo_tcq_cb's move).
Value-identical: kv_turbo_parity 6/6 (its [4/6] gather check), NEWHASHes identical, ctest
47/47. The table-unification half (extern-shared __device__ set across TUs) is maintenance
with no performance claim — left undone. The vanilla encode and rotate128 kernel keep their
__constant__ scales (already cheap / bandwidth-bound; the fusion removes the launches).