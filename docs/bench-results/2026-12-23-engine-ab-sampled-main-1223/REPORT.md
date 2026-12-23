# Sampled engine A/B + attribution + isolation (main-1223 rebase, house sampling)

Date: 2026-12-23. Verdict: **the new engine's sampled prose-decode deficit (-4-5%) is caused
by the 13 NEW sm_86 default switches, not the base engine code and not the dflash2 window
clamp.** With those switches off, the new engine matches/beats the old at sampled decode —
but the PP gains (+13-16% shallow) come from the same switches. Quality is distribution-level
parity (KL panel: ../2026-12-23-engine-kl-main1223/). Adoption is a PP-vs-prose-tg trade,
bisectable.

## Battery (house sampling: temp 1.0 / top_p 0.95 / top_k 20 / min_p 0, thinking ON)

tools_aimd/engine_ab_sampled_main1223.py — matched 12/20 case sequence, 2 alternating rounds,
2 samples per tg case (4/arm), generous caps (4096 tg / 8192 needle), same post-rebase
server.py both arms, kvr32k knobs, reuse-gated PP. Receipts JSONL + ANALYSIS.txt.

| case | old 0.1.80 | new 0.1.92 | Δ |
|---|---|---|---|
| pp4096 | 5155 | 5893 | +14.3% |
| pp32768 | 6044 | 6280 | +3.9% |
| pp131072 (r1) | 5272 | 5540 | +5.1% |
| tg4096prose | 220.5 [215-224] | 209.1 [206-212] | -5.2% |
| tg46080prose | 209.8 [204-214] | 200.7 [195-205] | -4.3% |
| tg46080code | 258.3 [241-291] | 254.8 [251-259] | -1.3% (noise) |
| tg131072prose (r1) | 192.3 [188-197] | 186.2 [179-193] | -3.2% (noisy) |
| needles 46K/131K | 3/3 | 3/3 | clean |

Acceptance identical (53.7% both @4K prose), KV-hit identical (99.9/99.5%), boots/fill
identical (24 s, 10240 slots; new leaves 1305 MiB free vs 1573).

## Finding 1: dflash2 window clamp (small cost)

New engine boot: "DFlash2 takes 8 rows per round: --lookup-max-t 16 is clamped to 8".
Upstream crash fix (lookup_default.hpp: a window past the drafter's 8-row tap buffer ended
requests with "dflash2: draft rows out of range", HTTP 400). Old engine has no clamp; house
runs windows up to 16. Attribution probe (engine_ab_w8_attribution.py, old engine forced to
lookup-8, matched r1 sequence): old-8 ≈ old-16 (4096prose 216.3 vs 220.5; 46080prose 209.3
vs 209.8) — the clamp costs ~0-2% sampled prose, NOT the main deficit.
Escape hatch upstream: BwDeepSpec adaptive controller (T=5-17, renewal-reward) on a
STRATA_WINDOW_MAX_T>=17 build (static_assert now allows 32/64/128) — the wide-T recovery
experiment for a next sprint.

## Finding 2: the 13 new sm_86 switches (the actual cause)

New engine defaults 32 switches vs old's 19. Added: RTX30_Q4 KQP_CUDA KQP_CUDA_FAST
HC_BF16TC K256_CPASYNC PF_GEMM_W8A8 PA_I8_TR DQ_FAST Q8_V70 MMVQ_IL_86Q ATTN_PF UC_SWZ
VHEAD_BITPLANE. Isolation probe (engine_ab_newstack_off.py, new engine + all 13 set 0,
boot line confirms the 19-switch stack):

| tg mean | old-16 | old-8 | new-8 | new-8-stackoff |
|---|---|---|---|---|
| 4096prose | 220.5 | 216.3 | 209.1 | **216.6** |
| 46080prose | 209.8 | 209.3 | 200.7 | **212.4** |
| 46080code | 258.3 | 253.6 | 254.8 | **267.0** |
| pp4096 | 5155 | 5105 | 5893 | **5084** |
| pp32768 | 6044 | 6057 | 6280 | **6017** |

Stack-off restores sampled prose/code decode to old-engine level (46K prose +1.2%) AND
removes the PP gains — the same switches give PP and cost prose tg. Base engine code is
exonerated (matches old at matched switches + matched windows).

## Quality gate (KL panel, banked separately)

KL(old||new) 0.015-0.077 nats/tok, dPPL ≤ 0.004, top-1 92.9-98.5% — at/below the adopted
fp16-GDN precedent band (0.036-0.254 / ≤0.04). The deterministic greedy divergence is
near-tie argmax flips on a tiny distribution shift. Quality parity.

## Adoption read

As-is: PP +14% shallow / +4-5% deep, sampled prose tg -4-5%, code flat, quality parity.
Agent workloads (prefill-heavy) likely net-win; long-prose generation pays a little.
Next levers, in order: (1) drop-one bisect of the 13 switches (keep PP winners, drop the
prose-tg coster — candidates HC_BF16TC/Q8_V70/DQ_FAST/VHEAD_BITPLANE/UC_SWZ/MMVQ_IL_86Q),
(2) WINDOW_MAX_T=32 build + BwDeepSpec for adaptive wide windows (parity + battery first),
(3) upstream int8 merge discrepancy report (vanilla receipt in the rebase folder).

## Reproduce

House down; the three harnesses in tools_aimd/ (sampled battery, w8 attribution,
newstack-off isolation) + engine_kl_main1223.py; each boots on 8091 with GPU gates.
Restore: ./house.sh up.
