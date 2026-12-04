# Vision CPU vs GPU at 256K native ctx (2026-12-04, tq/0226 engine, orca abliterated Mix-33G)

Jacob: "set back to 256k ctx and bench between cpu and gpu for vision... pp, tg, and time for
image processing on both as well as expert count."

## Design
- Both arms: --max-context 262144, yarn flags DROPPED (native trained ctx); everything else
  house-identical (turbo4 KV, kv-resident 32768, spec 4 dvocab MTP, prefill auto, engram Q8_0,
  vram-reserve 64, vram_elastic false, STRATA_ENGINE_NICE=0).
- cpu arm: vision.gpu false, CPU reader (build-vision/bin/strata-vision), --expert-cache 10240.
- gpu arm: vision.gpu true + vision.elastic false (EAGER load so the fill line honestly prices
  the encoder), CUDA reader (build-vision-gpu/bin/strata-vision, sm_86), --expert-cache auto.
- vision_bench.py (imports hq_bench_ab machinery): 2 rounds, alternating boot order, GPU-free
  gates, warm chat + warm image discarded, DISTINCT image variants per round (suffix reuse
  would fake image times). Cases: shallow4K, deep46K, code (PP/TG) + img-small (640x360,
  261 prompt tok) + img-large (1280x720 grid, 961 prompt tok after the 1024 vision clamp).
  Image metric = TTFT/wall on identical content; encode estimate = TTFT - prompt_n/pp.

## Results (medians over 2 rounds; zero case failures)
| case | cpu tg | gpu tg | cpu pp | gpu pp | cpu ttft | gpu ttft | cpu wall | gpu wall |
|---|---|---|---|---|---|---|---|---|
| shallow4K | 215.6 | 215.1 | 3831 | 3809 | 1.05 | 1.06 | 1.31 | 1.32 |
| deep46K | 194.2 | 196.1 | 4207 | 4204 | 11.22 | 11.23 | 11.58 | 11.59 |
| code | 249.7 | 252.6 | 260 | 278 | 0.19 | 0.18 | 2.25 | 2.21 |
| img-small | 250.3 | 247.2 | 1456 | 1416 | **0.74** | **0.23** | 1.70 | 1.19 |
| img-large | 239.2 | 242.3 | 2837 | 2874 | **3.31** | **0.56** | 4.56 | 1.80 |

Encode estimates: img-small 0.56 s CPU -> 0.04 s GPU; img-large 2.98 s CPU -> 0.23 s GPU (~13x).

## Expert count / VRAM (the headline)
- BOTH arms: expert cache **10240 slots / 17.00 GiB — ZERO expert loss** on GPU vision.
- GPU reader: "warmed up at 1024 image tokens in 0.4 s, **951 MiB of GPU memory**".
- Total VRAM: cpu 22333 MiB vs gpu 23653 MiB (+1320 MiB incl. warm-up activations);
  923 MiB headroom left on the 24576 MiB card. Boot 10.0 s both. Text PP/TG identical.

## Bonus observation: 256K native vs 512K yarn (cross-bench, same topics/prompt_n/pack/engine)
vs the earlier same-day A/B house arm (512K yarn): shallow4K tg 215.6 vs 192.1 (**+12.2%**),
deep46K 194.2 vs 179.5 (**+8.2%**), code 249.7 vs 255.1 (-2.1%, noise). Dropping the yarn
extension appears to cost nothing and buy decode speed — cross-bench signal, not a controlled
A/B (different boot sessions); a same-session 256K-vs-512K round would confirm.

## Verdict
GPU vision is a free win on this rig: 3.2x / 5.9x faster image TTFT (small/large), 2.5x faster
large-image wall, ~13x faster encode, ZERO expert cost (951 MiB fits the headroom), text speed
untouched. Recommend switching the house vision block to gpu:true + the CUDA reader. The 256K
native ctx also looks faster than 512K yarn for decode; house restored to the adopted state
(512K yarn + CPU vision) pending Jacob's call on both switches.

Files: receipts.jsonl, cfg-cpu.json, cfg-gpu.json, vision_bench.py, small/large-r{0,1}.png,
warm.png, server-{cpu,gpu}.log (this dir).
