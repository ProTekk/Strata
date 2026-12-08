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

## Adoption recommendation (Jacob's call)

- **Now, free:** house config `--lookup-max-t 16` (+19% sustained edit, short edits +8%,
  prose/code/json flat-to-noise; needle-64k clean on the ctrl arm). One-line config change,
  reversible; house was RESTORED AS-WAS (l12 default) pending his go.
- **Keep:** aimd-lookup branch + STRATA_LOOKUP_RAMP (correct, tested, opt-in) — it becomes
  the width controller when wide-T lands.
- **Don't adopt** spec 8/16 (long-edit regression).

House serve restored as-was after the battery: :9000, qwen4-orca-1m-gpu, 1M native, GPU
vision, 9556 slots, engine 0.1.75.0, screen strata, systemd unit strata-house.
