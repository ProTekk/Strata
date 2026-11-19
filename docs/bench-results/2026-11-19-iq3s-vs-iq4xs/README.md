# IQ3_S vs IQ4_XS model A/B (2026-11-19)

Huihui-Qwen3.8-Flash-Next-abliterated-v2 IQ3_S (Swift GSQ-RCO) vs
UD-IQ4_XS-abliterated, both turbo4 KV. Same engine (build/strata 0.1.62+TQ),
same terminal/serve/server.py, configs mirrored this morning (spec 6,
kv-resident 32768, resident-budget 46, pool-workers 15, hardened env set,
vram_elastic false, vram-reserve 896, pcie-frac 0, spec-min-p 0.70).
2 alternating rounds (r1: iq4,iq3; r2: iq3,iq4). Per boot: warm, tg@4096(128),
tg@46080(128), pp@32K(1), needle@32k depths 10/50/90. Harness: model_ab.py.

## Speed (prompt_n identical across arms: 3973 / 44041)

| case | metric | iq4 r1 | iq4 r2 | iq3 r1 | iq3 r2 | iq3 mean delta |
|------|--------|--------|--------|--------|--------|----------------|
| tg@4096  | pp  | 1440.2 | 1548.1 | 1820.4 | 1797.4 | +21% |
| tg@4096  | tg  |   54.0 |   58.5 |   68.3 |   65.8 | +19% |
| tg@46080 | pp  | 2726.5 | 2737.5 | 2926.8 | 2924.2 | +7.1% |
| tg@46080 | tg  |   76.3 |   82.2 |   84.3 |   84.0 | +6.2% |
| draft accept @46K | | 64% | 64% | 55% | 55% | -9pp |
| draft accept @4K  | | 40% | 40% | 37% | 37% | -3pp |
| needle@32k | | 3/3 | 3/3 | 3/3 | 3/3 | parity |
| boot | s | 82.1 | 58.0 | 50.0 | 52.0 | ~-25% |

## Boot receipts

| | iq4 (UD IQ4_XS) | iq3 (huihui IQ3_S) |
|---|---|---|
| expert cache auto | 6043 uniform slots | 6683 uniform slots |
| expert cache fill (real) | **7075 experts, 16.13 GiB** | **8736 experts, 16.57 GiB** (+23.5%) |
| resident RAM | 45.18 GiB of 56.2 GiB experts (file tier holds the rest) | **39.90 GiB = whole model pinned, zero file reads** |
| decode hit rates (same stages) | 63-95% | 71-97.5% (higher throughout) |
| PLE | shard 4, 125392 rows/s (fine) | shard 1, 103794 rows/s (fine) — shard 1 DOES hold the 320M-row table |
| auto prompt chunk | 16384 | 32768 (auto-tuning sees more free page cache) |

## Findings

1. IQ3_S wins on speed everywhere: +6.2% deep tg, +19% shallow tg, +7.1%
   deep pp, +21% shallow pp, ~25% faster boot — despite 9pp LOWER draft
   acceptance (the rt MTP drafter matches the huihui v2 fine-tune less well).
2. Mechanism: smaller IQ3_S blobs fit +1661 experts in the same VRAM
   (8736 vs 7075), and the whole 39.9 GiB expert set pins into the 46 GiB
   RAM budget — no file tier at all. Hit rates higher at every stage.
3. needle@32k 3/3 on all four boots: retrieval intact at 32K on IQ3_S.
   NOT a full quality gate — KL/perplexity vs IQ4_XS unmeasured; the quant
   fidelity trade (upstream QUANTS ladder) is the open question for agent work.
4. pp@32K case NOT comparable across arms: conversation-cache reuse differs
   (prompt_n 1980 iq4 vs 9319 iq3 — checkpoint granularity, auto chunk
   16384 vs 32768). Excluded from the comparison.
5. The mirrored config's --ple-gguf=shard1 is correct for the huihui pack
   (the PLE table lives there; probe fine).

House serve restored on iq4 after the run (7075 experts, health ok).


## Live agent traffic at 200K+ (2026-11-19 ~11:12 EST, post-switch)

Hermes agent session on the switched serve, real tool-call work (web_search,
fact_store), 199,655-token cold prompt growing to 207,647 over four turns:

| turn | prompt | reused | new read | gen tok/s | drafts accepted | hit |
|------|--------|--------|----------|-----------|-----------------|-----|
| 1 (cold) | 199,655 | 0 | 76 s (~2627 t/s) | ~84 (gen only) | - | 83.5% |
| 2 | 204,671 | 200,492 | 4,179 in 2.8 s | 93.2 | 642/951 = 67.5% | 92.7% |
| 3 | 206,217 | 204,666 | 1,551 in 1.7 s | 93.6 | 493/755 = 65.3% | 94.1% |
| 4 | 207,647 | 206,212 | 1,435 in 1.7 s | 91.2 | 207/300 = 69.0% | - |

1. Steady-state 91-94 tok/s at 206-207K context, 92-94% expert hit — the
   whole-model-pinned config holding up at extreme depth.
2. Draft acceptance 65-69% LIVE at 200K+ — better than the A/B's 55% @46K
   (repetitive synthetic lighthouse text) and better than IQ4_XS's 64% deep
   synthetic. The acceptance concern from the switch does not materialize
   in real agent work; suffix drafts (tool-call echo windows) accept ~45-50%.
3. Conversation cache reuse: turn 2 resumed 200,492 tokens and read only the
   4,179-token suffix; later turns read ~1.5K in ~1.7 s. A 200K conversation
   costs ~2 s per turn, not a 76 s re-read. 6 checkpoints per turn.
4. Console progress doubles (same count ~10 s apart) are the server's 10 s
   quiet heartbeat between ~12 s chunks (auto picked ~30.6K chunks for the
   200K prompt), not stalls.
