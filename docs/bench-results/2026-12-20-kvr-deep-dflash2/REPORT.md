# Deep kv-resident probe — ud-iq4xs-hui DFlash2 arm (2026-12-20)

Follow-up to the midground sweep: does the adopted kv-resident 32768 hold at house depths
(200–350K+) vs 128K/256K, where the bigger KV window's hit-rate edge widens? Harness
`tools_aimd/kvr_deep_dflash2.py`, archived feature binary (engine 0.1.80 + mmproj-gpu-swap),
port 8091, 3 arms × 2 alternating rounds, sustained 360-token TG (prose Raft + code LRU) at
262144 and 524288, KV-hit, needle 262K, expert slots, free VRAM, swap GPU/CPU. Shallow TG/PP
from the midground sweep (2026-12-20-kvr-midground-dflash2). Receipts: receipts-<arm>-r<round>.jsonl.

## Results (2-round means; reserve 391, int8 KV, 1M ctx, quant-mind DFlash2)

| kv-resident | experts | free MiB | TG 4K | TG 46K p/c | TG 262K p/c | TG 512K p | KV-hit 262K | KV-hit 512K | needle | swap GPU |
|---|---|---|---|---|---|---|---|---|---|---|
| **32768** | **10240** | 1573 | 231.4 | 225.4 / 316.2 | 189.7 / 254.5 | 167.2 | 93.8% | 93.6% | 2/2 | **yes** |
| 131072 | 10240 | 577 | 230.7 | 224.9 / 315.6 | 189.8 / 255.4 | 168.2 | 95.2% | 96.2% | 2/2 | no |
| 262144 | 9462 | 511 | 207.9 | 210.9 / 310.0 | 179.3 / 240.6 | 170.1 | 95.0% | 96.2% | 2/2 | no |

## Verdict: 32768 is the TG-optimal middle ground (ADOPTED)
- **KV-hit does not buy TG here.** 128K's KV-hit is +1.4/+2.6pp over 32K (262K/512K) yet TG is
  TIED at every depth (189.8 vs 189.7 @262K prose; 168.2 vs 167.2 @512K). Decode is expert-
  residency-bound, not KV-bound: both keep all 10240 experts, so the extra KV-hit is wasted VRAM.
  Paying for KV-hit with VRAM is pure loss — exactly the "sacrifice TG for KV" trap to avoid.
- **256K actively sacrifices TG for KV-hit**: −11% shallow (208 vs 231), −6% @262K (179/241 vs
  190/255), winning only +1.7% @512K (170 vs 167) — and it drops 778 experts (9462) and GPU vision.
- **32K never trades TG for KV**: best TG shallow through 262K, within ~1.7% at 512K, all experts,
  GPU vision via the swap, +1000 MiB free VRAM headroom over 128K. PP flat across all (compute-bound).
- The crossover where 256K's KV-hit finally pays TG is ~512K, beyond typical house traffic (200–350K).

## Adoption
strata-qwen4-ud-iq4xs-hui-kvr32k.json + run-qwen4-ud-iq4xs-hui-kvr32k.sh, archived binary
~/Strata-data/binaries/strata-0180-mmproj-gpu-swap-872838881/strata, vision.gpu_swap true,
model_name qwen4-ud-iq4xs-hui (gateway match). Verified boot: PLE locked in RAM, 10240 slots,
DFlash2 on, own tower on GPU (~2 s warm image). House launch (systemd scope for the 20.3 GiB PLE
memlock + screen to monitor):
  systemd-run --user --unit=strata-house --collect -p MemoryMax=infinity -p LimitMEMLOCK=infinity \
    screen -D -mS strata sh /home/jacob/strata-aimd/run-qwen4-ud-iq4xs-hui-kvr32k.sh

## Context
The pre-adoption house (build-aimd16 + kvr262144 + RESIDENT vision reader) ran ~8650 experts
(fact #1764) — the resident reader's ~951 MiB on top of kvr262144 was the ~150 t/s TG floor.
32K + the lazy swap reader = 10240 experts → ~230 t/s shallow TG, PP unchanged, GPU vision.