# Stock Q8_0 vs house Mix-33G abliterated (2026-12-05)

Question (Jacob): "what do we lose besides abliteration" by running the house Mix-33G instead of
the stock Q8_0. Both arms on the SAME tq/0228 engine (0.1.75.0), same server.py, same house
regime: 1M native ctx, turbo4 KV, kv-resident 32768, reserve 391, expert-cache auto, GPU vision
(same mmproj-F16 + eager reader), spec 4 min-p 0.35, sampling = Qwen4 card thinking set,
STRATA_ENGINE_NICE=0. Arms differ in weights only: house = orca abliterated Mix-33G trunk40 pack
(24 layers IQ4_XS gu + Q4_K down, 16 layers Q4_K gu + Q5_K down; BF16 dense; unsloth Q8_0 engram
PLE; orca-rt-q4_0-dvocab MTP) vs stock Q8_0 (all 40 layers Q8_0/Q8_0 experts; BF16 dense;
own Q8_0 n-gram shard; qwen4-rt MTP).

## Pack rebuild (the 12/04 Q8 pack does not load on 0228)
The old qwen4-q8_0 pack left dense tensors in GGUF form; the 0228 engine's weights.cpp rejects
shape-only rows ("this pack holds the tensor only in its GGUF form"). Rebuilt with the current
tools: qwen4_split_gguf.py (unsloth merged-tensor layout -> trunk view, byte-exact slices,
37.3 GB q8-trunk40.gguf) then iq_pack.py --compat-bf16 -> packs/qwen4-q8_0-0228 (303 dense
tensors Q8_0->BF16, 0.65 GiB, max |err| 0.00781; experts + PLE bytes unchanged; 80 exact).
Same dense treatment as the orca pack -> apples-to-apples. Q8 arm deviations (RAM-forced,
documented): --resident-budget-gib 44 kept from the 12/04 test; no --ple-io ram (PLE mmap'd,
21.8 GB reclaimable, vs house PLE pinned) — pinned experts ~25 GB + KV 5.16 GiB would not fit
with PLE also pinned on 61 GiB.

## Speed (hq_bench_ab.py, 2 rounds alternating, medians; tg/predicted, pp/prompt tok/s)
| case | house tg | q8 tg | Δtg | house pp | q8 pp |
|---|---|---|---|---|---|
| shallow4K | 178.7 | 142.4 | -20% | 4386 | 3839 |
| deep46K | 166.9 | 130.3 | -22% | 5183 | 5306 |
| vdeep100K | 178.5 | 130.7 | -27% | 5063 | 5165 |
| code | 237.7 | 153.4 | -35% | 193 | 134 |
| reproduce25K | 332.1 | 272.5 | -18% | 5045 | 5209 |

Boots: house 20-22 s, q8 44-50 s. Expert fill: house 9556 slots / 15.86 GiB (all on card),
q8 4961 / 15.44 (52% on card, rest streams from RAM — the decode tax is swap/VRAM-bound,
replicating the 12/04 finding on the new engine). Deep PP +2% for Q8 (simpler dequant in MMVQ).
prompt_n verified IDENTICAL across arms per case/round (template md5s differ cosmetically;
rendering converges) — speed comparison fair. Needles 32K: 3/3 both arms both rounds.

## Quality probes (quality_probe.py; thinking ON, temp 0, graded)
| probe | house | q8 |
|---|---|---|
| math (8 graded word problems) | 8/8 | 8/8 |
| code (4 tasks, unit tests executed) | 4/4 | 4/4 |
| needle 262K depth 50 | 1/1 | 1/1 |
| reproduce 25K strict verbatim | 60/60 | 0/60 |
| reproduce 25K prefix-tolerant | 60/60 | 60/60 |

The reproduce asterisk: Q8 reproduced all 60 entries with exact text and numbering but dropped
the requested "Line NNN:" prefix — formatting compliance, not recall loss (same prompt ids in).
Stock-vs-abliterated behavior difference; cannot attribute to quant vs abliteration without a
BF16 arm.

## KL panel (kl_panel.py, teacher-forced top-20, REF=house; fixed 4000 slots both arms,
adapt off, prompt-cache off, ROUTE_RESIDENT=0, pcie-frac 0; tokenizers md5-identical)
| text | top-1 agree | KL(house||q8) nats/tok | PPL house | PPL q8 | dPPL |
|---|---|---|---|---|---|
| code (512) | 94.1% | 0.06663 | 3.208 | 3.227 | +0.006 |
| doc (1024) | 83.4% | 0.16691 | 10.317 | 10.212 | -0.010 |
| chat (1024) | 98.7% | 0.03072 | 1.329 | 1.330 | +0.001 |
| doc8k (8192) | 87.4% | 0.15548 | 7.870 | 7.791 | -0.010 |

The TOTAL house-vs-Q8 gap (quant + abliteration combined) is 0.03-0.17 nats/tok with PPL deltas
at noise level — smaller than the IQ3_S-vs-IQ4_XS Flash-Next step adopted 11/19 (KL 0.18-0.80).
Consistent with the vendor's Mix-33G-vs-abliterated-BF16 numbers (KLD 0.080, top-1 91.5%).

## Verdict
What we lose running house Mix-33G instead of stock Q8, besides abliteration: very little
measurable fidelity — KL <= 0.17 nats/tok, PPL deltas +-0.01, every graded task gate tied
(math, code, 262K needle, reproduce content). What Q8 costs: 18-35% decode (streaming-bound,
half the experts off-card), 2.3x boot, shallow PP -12%. The house trade (speed + residency for
a small distribution-level tax) is validated. Limits: KL corpora are 512-8K tokens; the probe
battery is narrow; quant-vs-abliteration attribution needs a BF16 reference arm (BF16 source
safetensors exist at ~/models/qwen4-abli/src/, no GGUF — a conversion job if ever wanted).
House serve restored after the chain: loaded ~25 s, probe ok. Files: receipts.jsonl,
quality.jsonl, needle*/math-*/code-*/reproduce-* texts, kl-console.log, kl-compare.log,
cfg-*.json (as-booted), server-*.log, this README.
