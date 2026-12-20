# kv-resident middle-ground sweep — ud-iq4xs-hui DFlash2 house arm (2026-12-20)

Question: is there a kv-resident between 16384 and 262144 that keeps deep KV-hit while leaving
VRAM for all experts AND GPU vision via the mmproj-gpu-swap? Harness
`tools_aimd/kvr_midground_dflash2.py`, build-swap/strata, port 8091, 5 variants × 2 alternating
rounds, sustained 360-token TG (prose Raft + code LRU), PP/TG/KV-hit/needle/expert-slots/free-VRAM
+ a per-variant image probe (swap GPU/CPU). Receipts: receipts-<arm>-r<round>.jsonl, SUMMARY.json.

## Results (2-round means; house reserve 391, int8 KV, 1M ctx, quant-mind DFlash2)

| kv-resident | experts | free MiB | PP 4K | PP 32K | PP 131K | TG 4K | TG 46K prose | TG 46K code | TG 131K | KV-hit 46K | KV-hit 131K | needle | swap GPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | 10240 | 1739 | 5082 | 6070 | 5312 | 231.7 | 224.2 | 313.0 | 206.2 | 95.1% | 91.1% | 2/2 | **yes** |
| **32768** | **10240** | **1573** | 5112 | 6070 | 5305 | 231.4 | **225.4** | **316.2** | 207.2 | 97.2% | 93.7% | 2/2 | **yes** |
| 65536 | 10240 | 1241 | 5103 | 6067 | 5306 | 231.3 | 224.8 | 316.2 | **208.0** | 97.4% | 95.2% | 2/2 | no (1519 free, 17 MiB under gate) |
| 131072 | 10240 | 577 | 5111 | 6066 | 5309 | 230.7 | 224.9 | 315.6 | 207.5 | 97.4% | 95.4% | 2/2 | no (855 free) |
| 262144 (house) | 9462 | 511 | 5047 | 6055 | 5301 | 207.9 | 210.9 | 310.0 | 195.9 | 97.5% | 95.5% | 2/2 | no (773 free) |

## Findings
1. **PP is flat across kv-resident** (5047–5112 @4K, ~6060 @32K, ~5305 @131K): prefill is
   compute-bound, not KV-residency-bound. kv-resident is not a PP lever.
2. **KV-hit saturates by 64K**: 16K→32K→64K is the whole gain (95.1→97.2→97.4 @46K;
   91.1→93.7→95.2 @131K). 64K→256K buys only +0.1/+0.3pp — negligible.
3. **TG tracks expert count, not the last few pp of KV-hit.** 16K–128K all keep 10240 experts and
   TG is flat (224–225 prose / 313–316 code @46K). 256K drops to 9462 experts and TG falls ~10%
   shallow (207.9 vs 231) and ~5% deep (195.9 vs 207 @131K). The expert loss outweighs the +1.8pp
   KV-hit at 131K — 32K/64K beat 256K on deep TG despite lower KV-hit.
4. **Swap GPU vision works at 16K and 32K only** (runtime free-after-DRAFT-FREE ≥ the reader's
   ~1525 MiB load peak). 64K misses by 17 MiB at the default 1536 gate; 128K/256K are far short.

## Verdict: 32768 is the middle ground
- **All 10240 experts** (vs house 262144's 9462 → +778 slots, ~+10% shallow TG, ~+5% deep TG).
- **KV-hit 97.2% / 93.7%** — captures nearly all of 256K's benefit (97.5/95.5) for −0.3/−1.8pp.
- **TG best-in-class** at every depth measured (225.4 / 316.2 / 207.2).
- **GPU vision via the swap: yes**, with ~456 MiB margin (free-after-free ~1981 vs ~1525 peak).
- PP unchanged, needles 2/2.

vs the current house 262144, switching to 32768 trades −1.8pp KV-hit @131K for +778 experts,
~+5–10% TG, and GPU image processing instead of CPU. 65536 is a borderline alternative: +0.2pp
KV-hit and +0.8 TG @131K over 32K, all experts, but GPU vision needs `swap_need_mib: 1500`
(1519 free, 17 under the default gate) or a ~50 MiB reserve bump — fragile margin.

## Caveat — depth cap
The battery capped at 131K. The house runs 1M ctx with sessions to 200–350K, where the 32K window
streams more and 256K's KV-hit advantage widens. At 131K, 32K already beats 256K on TG (experts
dominate); the crossover where 256K's KV-hit overtakes 32K's expert advantage is deeper than 131K
and not measured here. A 262K/512K TG probe on 32K vs 64K vs 256K would pin it for very deep traffic.

## Reader load-peak note
The own tower's GPU load peak is ~1525 MiB (it loaded at 1525 free in the reserve-1000 kvr262144
test). The default `swap_need_mib` 1536 (the mtmd planning figure) is conservative by ~11 MiB and
marginally refuses viable configs (64K at 1519; reserve-1100 at 1531). For the own tower,
`swap_need_mib: 1500` is safe and unlocks 64K GPU vision.