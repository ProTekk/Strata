# Vision CPU vs GPU at 512K yarn ctx (2026-12-04, tq/0226 engine, orca abliterated Mix-33G)

Follow-up to the 256K bench (../2026-12-04-vision-cpu-vs-gpu-256k/): same harness, same day,
fresh image variants + model names (no conversation-cache resume). Three arms:
- cpu: house vision (CPU reader), --expert-cache 10240, reserve 64.
- gpu-naive: CUDA reader EAGER + expert-cache auto, reserve 64 (house value).
- gpu-fix: same + --vram-reserve-mib 391 (the engine's own recommended value, see below).
All arms: --max-context 524288 --rope-scaling yarn --rope-scale 2, turbo4 KV, spec 4 MTP.

## Results (medians over 2 rounds)
| arm | experts | VRAM MiB | shallow tg | deep46K tg | code tg | imgS ttft | imgL ttft | imgL wall |
|---|---|---|---|---|---|---|---|---|
| cpu | 10240 / 17.00 GiB | 22729 | 196.4 | 177.5 | 246.8 | 0.71 s | 3.33 s | 4.58 s |
| gpu-naive | 10213 / 16.95 GiB | 24021 | 182.6 | **FAILED both rounds** | **FAILED** | **9.23 s stall** | 0.56 s | 1.91 s |
| gpu-fix | **10021 / 16.63 GiB** | 23695 | 197.0 | 172.4 | 236.5 | **0.22 s** | **0.57 s** | 1.89 s |

PP identical everywhere (shallow ~3790, deep ~4210, imgL ~2860-2920). Boots 12 s all arms.

## The failure mode (gpu-naive)
Engine boot warning: "strata serve: 185 MiB of VRAM free with everything loaded - LOW:
requests may stall; add --vram-reserve-mib 391 to the config's args (or lower --max-context)".
deep46K and code returned empty/failed streams (0.4-0.9 s wall) in BOTH rounds; the next
image stalled ~9.2 s (recovery) then img-large ran fine. At 512K the indexer/KV footprint
grows ~500 MiB vs 256K, so the 951 MiB eager encoder + 64 MiB reserve leaves no prefill
headroom. With reserve 391 (gpu-fix) everything is stable: the encoder's true price at 512K
is **219 expert slots (10240 -> 10021, -2.1%)**, and deep46K tg 172.4 vs cpu 177.5 (-2.9%,
within acceptance noise / slightly lower residency). Image speed advantage unchanged:
3.2x / 5.8x TTFT (small/large), 2.4x large wall.

## Same-session 256K-native vs 512K-yarn (cpu arms, same harness/topics/day)
shallow4K tg 215.6 vs 196.4 (**+9.8% for 256K**), deep46K 194.2 vs 177.5 (**+9.4%**),
code +1.2% (noise), image cases flat, PP flat (3831/3790 shallow, 4207/4208 deep).
CONFIRMS the cross-bench observation: the yarn 2x extension costs ~9-10% decode at
shallow/mid depth. If >256K context is not needed, native 256K is the faster house.

## Side finding: the MTP draft vocab is NOT installed
Every log (house since morning, both benches, all arms) carries: "strata mtp: --mtp-q4
head/all has no effect: ... rt/draft_vocab.bin ... absent ... drafting runs over the full
head". The rt dir ~/Strata-data/mtp/orca-rt-q4_0-dvocab contains only dense/experts .bin/.txt —
NO draft_vocab.bin despite the name. Symmetric across arms (comparisons valid), but the
house has been drafting over the full head all along; Alexey's 288.8/319.6 references ran
WITH the 40.5K EN subset. Installing it (tools/draft_vocab.py or an rt rebuild) is an
unclaimed speed lead — separate task.

## Verdict / options for the house
- 256K native + GPU vision: images 3-6x faster at ZERO expert cost, +~10% decode vs 512K.
- 512K yarn + GPU vision: needs reserve 391, costs 219 experts (-2.1%), images 3-6x faster,
  text ~parity. Only worth it if >256K context is actually used.
- 512K yarn + CPU vision (current house): max experts, slow images.
House restored to the adopted state (512K yarn + CPU vision) pending Jacob's call.

Files: receipts.jsonl (cpu/gpu-naive), receipts-gpufix.jsonl, cfg-{cpu,gpu,gpu-fix}.json,
vision_bench.py, small/large-r{0,1}.png, warm.png, server-{cpu,gpu,gpufix}.log (this dir).
