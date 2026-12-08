# AIMD-lookup port — Phase 1/2 receipts (2026-12-07 night, branch aimd-lookup)

**Verdict: the verify-window CAP is the binding constraint, not the width policy.**
lookup-max-t 12→16 buys **+19%** on sustained edit (350.3→416.9 tg, same-session baseline).
The ported q4f AIMD fast-ramp adds ~nothing at cap 16 (+1.7%, noise) because strata's
cost-learning policy ALREADY rides ~14.4 drafts/window there. The remaining 2.5× to
q4f's 1050 tg lives in wide-T verify kernels (T=32/64/128) — next sprint, scoped below.

## What was ported (commit 004e14b2b, worktree ~/strata-aimd, branch aimd-lookup off tq/0228)

`STRATA_LOOKUP_RAMP=1` (opt-in, off = zero behavior change): q4f's AIMD verbatim fast-ramp
(engine_iq.cu:1888-1991) into DraftPolicy — on match≥8 && proposal≥8 ride the widest allowed
window; full accept restores/doubles, under-half accept halves (floor 8). Hooks choose() +
observe() + observe_committed() so both serve loops get it. 7 new unit checks in
draft_policy_test (all PASS, existing checks unchanged). Build: build-aimd, house flags +
q4_lite geometry + ccache, STRATA_VERIFY_MAX_T=8 confirmed in the compile line.

## Phase 1 — config arms (house binary, port 8091, matched battery, greedy)

large-edit = 1581-tok prompt → 1486-tok double-rename (q4f battery task); tg tok/s:

| arm | prose OFF | code OFF | json OFF | edit OFF | edit ON | large-edit | drafts acc/total |
|---|---:|---:|---:|---:|---:|---:|---:|
| base s4/l12 (house) | 199.6 | 244.6 | 243.8 | 284.1 | 270.9 | **350.3** | 1218/1281 |
| s4/l16 | 201.6 | 237.0 | 261.9 | 306.7 | 281.4 | **416.9** | 1342/1415 |
| s8/l16 | 199.2 | 224.0 | 230.5 | 328.2 | 292.8 | 384.7 | 1266/1340 |
| s16/l16 | 192.0 | 219.6 | 224.7 | 352.3 | 293.6 | 385.9 | 1264/1331 |

- Wide MTP (spec 8/16) helps SHORT edits (352 vs 284) but hurts the long one (chain draft
  cost + acceptance decay). spec 4 + lookup 16 is the sweet spot.
- Boot noise: house baseline re-ran 350.3 vs 378.9 earlier tonight (±8%, the documented
  same-binary floor) — comparisons are same-session.

## Phase 2 — code arms (build-aimd binary, + needle-64k)

| arm | large-edit tg | drafts | suffix windows | needle-64k pp / tg | needle drafts |
|---|---:|---:|---|---:|---:|
| ctrl s4/l16 (ramp off) | 413.4 | 1349/1457 | 94 windows, 1271/1350 (14.4/win) | 5187.4 / 164.0 | 12/30 |
| ramp s4/l16 | 420.5 | 1347/1412 | — | 5171.0 / 223.1 | 13/18 |

- Build equivalence: ctrl 413.4 ≈ house-binary 416.9 ✓.
- Ramp ≈ neutral on the edit (+1.7%): the cost policy already picks ~14-15-row windows at
  cap 16; the geometric-q underpricing q4f's AIMD fixes only bites when the cap is far above
  the proposal-driven optimum. Needle quote-answer: ramp accepted 13/18 vs 12/30 — directionally
  right for quote-heavy deep answers, but 39 tokens is too small to claim (one boot).
- Needle recall: check content_head in receipts-*.jsonl (both arms answered the passkey).

## Why the cap is everything (the arithmetic)

strata @cap16: ~137 rounds for 1486 tokens ≈ 10.8 tok/round, ~26 ms/round → 413 tg.
q4f @T≤128: ~40 verifies, accept 37 avg, T=64 verify 38.9 ms / T=128 73.7 ms (sublinear!)
→ 1050 tg. Same model, same GPU, same copier idea — the window width is the whole gap.

## Next sprint: wide-T verify kernels (the real 2.5×)

1. `STRATA_VERIFY_MAX_T` 8 → 32/64 (window_limits.hpp static_assert {8,12,16} today;
   kVerifyLongT=16): verify-kernel row buffers, window CUDA graphs (VRAM per size — reserve
   budget; the no-vision receipt showed graphs die at reserve 0), PW/pl_sbuf arrays (2*S).
2. GDN speculative expand/compress + checkpoint commit at wide T (q4f: chunk-64 WY +
   commit[1..8] graphs; strata has WY prefill + CheckpointPool to build on).
3. Attention verify + KV append + Philox/rejection batching at 32-128 rows (sampled
   losslessness is the gate — strata's verify is distribution-preserving, keep it so).
4. DraftPolicy::kMaxT 16→64/128 + kShape/CostLearner arrays; the ramp controller ported
   tonight is exactly the width scheduler wide windows need.
5. Gates: kernel parity ctest, temp-0 battery, needles 262k/1M, KL panel, 6-boot alternating
   A/B, live-traffic check. Target 600-1000 tg on copy-heavy edits (1.5-2.4× over 413).

## Phase 3 — wide-T sprint session 1 (22:37-23:25): the grouping A/B + the wall

Zero-code experiment: `-DSTRATA_WINDOW_MAX_T=16` build (build-aimd16, supported CMake option;
house CUDA auto = 8-row, so lookup-16 runs as TWO pipelined groups of 8 with CPU-expert
overlap; the 16-build runs it as ONE group of 16). Same battery, + needle-64k each arm:

| arm | large-edit tg | drafts | needle pp / tg |
|---|---:|---:|---:|
| ctrl8-l16 (house bin, 2×8 groups) | 414.7 | 1344/1424 | 5173 / 199.0 |
| w16-l16 (1×16 group) | 431.1 | 1345/1460 | 5180 / 196.8 |
| **w16-l16-ramp** | **436.9** | 1344/1438 | 5178 / 188.2 |
| costs8 (STRATA_SPEC_COST=1) | 425.2 | 1347/1395 | 5177 / 170.0 |
| prof16 (ramp + VERIFY_PROFILE) | 427.6 | 1348/1413 | 5182 / 174.3 |

**Finding 1 — grouping overhead is small (+4%), so per-token verify cost is ~flat in T.**
The 2-group CPU/GPU overlap pipeline already hides most split cost. Round cost ≈ T·c + fixed
with c ≈ 2.0-2.2 ms/token (26 ms/round at ~10.4 drafts).

**Finding 2 — flat cost kills naive wide windows.** Verbatim runs on the rename edit are
~40 tokens; acceptance saturates there. Projection: T=32 → ~25-30 acc / ~68 ms ≈ 400 tg;
T=64 → ~40 acc / ~135 ms ≈ 300 tg; T=128 → ~40 acc / ~260 ms ≈ 155 tg. All BELOW the 437
already banked at T≤16. Wider windows also touch more experts per round (T×8 draws/layer):
the 99.7% decode hit rate degrades toward prefill-level coverage → CPU/PCIe waits grow.
q4f's 1050 comes from per-token cost FALLING with T (1.24→0.58 ms/token, T8→128): expert-major
INT8-TC work-tiles + one megagraph + 100% VRAM experts. That kernel architecture — not the
window width — is the remaining 2.4×.

**Finding 3 — "wide verify = mini-prefill" is not free either.** Prefill is expert-major at
~0.2 ms/token for big chunks, but warm small-chunk prefill carries ~130 ms fixed overhead
(pp284 warm = 1470 t/s → 193 ms vs ~57 ms compute; pp1581 = 3700 → 427 ms ≈ 316 + 110).
A 64-token verify chunk paying that → ~300 tg. The fixed overhead must be identified and
removed first (STRATA_PREFILL_TIMING=1 phase breakdown is task 1 of the next session).

**Sprint verdict (session 1):** the width lever is exhausted at 16 on the current verify
architecture. Banked, verified gains: lookup-16 (+19%), 16-row build (+4%), ramp (+1.4%) —
stacked **+24.7%** vs same-session house baseline (436.9 vs 350.3). The kernel project
continues only behind a go/no-go probe: warm 64-token expert-major pass ≤ 25-30 ms
(ceiling ≥ 1300 tg) → GO; else close and adopt the +24.7%.

**Adoption candidates (Jacob's call):**
1. NOW, one line: house config `--lookup-max-t 16` (+19%, needle-64k clean, reversible).
2. AFTER standard gates (parity ctest, needles 262k/1M, KL, 6-boot, live traffic):
   house build → STRATA_WINDOW_MAX_T=16 (build-aimd16 binary banked) + STRATA_LOOKUP_RAMP=1.
3. Next-session probe: STRATA_PREFILL_TIMING=1 on warm 64/128-token chunks → identify the
   ~130 ms fixed cost → go/no-go on the expert-major wide-verify kernel port.

## ADOPTED (12/07 ~23:10, Jacob: "House is going to be this port if all goes well")

All gates green → house switched to the port:
- **Parity ctest 6/6** on build-aimd16 (kv_turbo, qsa_prompt_attn, qsa_merge_daily ×2, rope, window_limits).
- **PP regression: NONE** (2 alternating rounds, house vs port): pp2048-cold 0.966 (boot-noise
  band), pp2048-warm 1.004, pp8192 1.004, pp32768 1.000, pp60037 1.002, large-edit 1.012,
  board-edit 0.986. Deep PP unchanged — Jacob's no-backslide requirement verified.
- **tg +10.5%** on sustained edit, 2-round alternating means: house 395.9/397.1 → port
  438.6/437.8. **Greedy output BYTE-IDENTICAL** (5526 chars, full-text diff empty).
  CORRECTION: the earlier "+19%/+24.7%" headlines were vs a single slow house boot (350.3);
  the disciplined 2-round baseline is ~396. Port absolute tg (437-438) was stable across
  every session; house l12 boots vary 350-397. Honest claim: **+10.5%**, not +24.7%.
- **Needles: 64k / 262k / 1M all recall PASS** on the port (262k pp 4461 tg 165.4;
  1M pp 2620 tg 113.5 TTFT 370s — house parity).
- Live probes post-swap: text correct (0.26s), vision reads the probe PNG exactly
  ("HELLO 1728 / PROBE 1M R0") — serve tree self-contained.

House now: tree ~/strata-aimd (branch aimd-lookup), exe build-aimd16/strata
(STRATA_WINDOW_MAX_T=16), config + run script relocated (untracked, house convention),
--lookup-max-t 16, env STRATA_LOOKUP_RAMP=1 + STRATA_ENGINE_NICE=0, model_name unchanged
(qwen4-orca-1m-gpu), 9555 slots (−1 vs 9556: the 16-row window graphs), engine 0.1.75.0,
screen strata, systemd unit strata-house. ROLLBACK: ~/strata-0226-tq untouched
(run-qwen4-orca-1m-gpu.sh there boots the old house as-was).

## Go/no-go probe result (STRATA_PREFILL_TIMING, warm small chunks, house binary)

The ~130ms "fixed overhead" is **GPU-side, not host**: host chunk setup/wait/PLE ≈ 0-3ms.
GPU timeline: 123 tok → 94ms (gemm gate/up 45ms = 48%, indexer gemms 12ms); 279 → 116ms
(gate/up 56ms); 1019 → 246ms (94ms); 2043 → 392ms (125ms + qsa attn 40 + gdn 50).
Small-chunk MoE gemm is weight-read + small-M bound (~0.37 ms/tok at 123 vs 0.061 at 2043).
**Naive "wide verify = mini-prefill" reuse: NO-GO** (a 64-row verify would pay ~60-90ms →
~450-600 tg ceiling, barely above the adopted 438). The kernel project that reaches q4f's
950-1050 needs the expert-major INT8-TC work-tile verify path (weights read once per round,
TC compute, megagraph) — q4f demonstrated 38.9ms@T64 / 73.7ms@T128 on this GPU with a
LARGER expert slab. Scoped for the next session: new wide-verify kernel reusing strata's
s8tc/MQQ dequant + the existing verify/commit GDN split (n_keep from device, graph-capturable),
gated by the same battery + PP regression + needles.

## Adoption recommendation (Jacob's call)

- **Now, free:** house config `--lookup-max-t 16` (+19% sustained edit, short edits +8%,
  prose/code/json flat-to-noise; needle-64k clean on the ctrl arm). One-line config change,
  reversible; house was RESTORED AS-WAS (l12 default) pending his go.
- **Keep:** aimd-lookup branch + STRATA_LOOKUP_RAMP (correct, tested, opt-in) — it becomes
  the width controller when wide-T lands.
- **Don't adopt** spec 8/16 (long-edit regression).

House serve restored as-was after the battery: :9000, qwen4-orca-1m-gpu, 1M native, GPU
vision, 9556 slots, engine 0.1.75.0, screen strata, systemd unit strata-house.
