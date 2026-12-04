# 1M-context stress: native 1M, vision CPU vs GPU (2026-12-04, tq/0226 engine, orca abliterated Mix-33G)

Jacob: "one last stress test... can we benchmark 1m and then show the table of all the configs".
Both arms: --max-context 1048576, NO rope flags (native, per upstream v0.2.26's 1M menu claim).
cpu: CPU reader, --expert-cache 10240, reserve 64. gpu: CUDA reader EAGER, expert-cache auto,
reserve 391. 2 rounds alternating; cases shallow4K/deep46K/vdeep200K/code/img-small/img-large;
needles 262k x 10/50/90 every round + 1000k (~1,003,520 tok) x depth 50 in round 0.
Fresh images + model names (no cache resume). Zero case failures, all boots 12-14 s.

## Headline: native 1M WORKS on the abliterated pack
- Boots fine (KV pinned RAM ~5.16 GiB; host RAM OK under systemd MemoryMax=infinity).
- Needles: 262k 3/3 on ALL FOUR boots; ~1M depth-50 FOUND on BOTH arms (cpu pp 3019, gpu 3020).
  Upstream's vanilla-quant 1M claim replicates on orca abliterated, no rope scaling.
- Engine still prints the trained-context WARNING (cosmetic given the needles; full quality
  beyond retrieval is untested — needle is a retrieval proxy).
- 1M prefill ~3019 tok/s -> a full 1M prompt is ~5.5 min TTFT. 200K prompt: ~47-53 s TTFT.

## Results (medians over 2 rounds)
| arm | experts | VRAM MiB | shallow tg | deep46K tg | vdeep200K tg | code tg | imgS ttft | imgL ttft |
|---|---|---|---|---|---|---|---|---|
| cpu | 10240 / 17.00 GiB | 23523 | 212.4 | 199.4 | 167.1 | 249.4 | 0.70 s | 3.4 s |
| gpu | 9557 / 15.87 GiB (-683) | 23699 | 193.8 | 183.4 | 160.7 | 240.1 | 0.24 s | 0.62 s |

PP identical (shallow ~3715, deep ~4190, 200K ~3855, imgL ~2430). vdeep200K paired rounds:
r0 -12.3% / r1 +6.5% (acceptance 76.4/69.1 then 54.5/63.2) — the 200K delta is acceptance
noise straddling zero, median -3.8%. GPU arm's consistent cost is shallow/deep ~-8%.

## Cross-context picture (cpu arms, same harness/day)
shallow tg: 256K native 215.6 | 512K yarn 196.4 | 1M native 212.4
deep46K tg: 256K native 194.2 | 512K yarn 177.5 | 1M native 199.4
=> The ~10% tax is YARN-specific, not context-size-specific. Native 1M DOMINATES 512K yarn:
longer AND faster. GPU-vision expert cost scales with ctx: 0 (256K) -> 219 (512K) -> 683 (1M);
at 1M it also costs ~8% shallow/deep tg. Image speed advantage (3-6x) holds at every ctx.

## Config verdicts
- 1M native + CPU vision: max experts (10240), full length, no yarn tax, top text speed;
  images slow (0.7/3.4 s). The best all-round house if images are occasional.
- 256K native + GPU vision: same text speed, images 3-6x faster, zero expert cost; ctx capped.
- 1M native + GPU vision (reserve 391): both length and fast images, pay 683 experts + ~8% tg.
- 512K yarn (either vision): dominated by native 1M — no reason to keep yarn on this pack.
House restored to the adopted state (512K yarn + CPU vision) pending Jacob's pick.

## ADOPTED (12/04 ~14:40, Jacob: "im good with the 1m + gpu, i want to play around with it in real world")
House :9000 now runs THIS config: --max-context 1048576, NO rope flags, --expert-cache auto
(9557 slots / 15.87 GiB), --vram-reserve-mib 391, GPU reader eager (951 MiB, warm 0.4 s).
model_name changed to qwen4-orca-1m-gpu — a FRESH conversation namespace on purpose: parked
512K-yarn KV snapshots carry yarn rotations and must not resume into a no-rope-scaling serve.
Verified: /health max_context 1048576 + images:true, fill 9557/15.87, no LOW warning, text
probe 1728, image probe accurate (tg 233.6). Rollback chain: config .bak-512k-cpu (tq engine,
512K yarn + CPU vision) and .bak-0225 (old 0.1.73 engine); binary banked
~/Strata-data/binaries/strata-0225-qwen4-99c4933ca. Real-world notes: full 1M prompt ~5.5 min
TTFT, 200K ~50 s; watch live-traffic draft acceptance (the known cross-base shift class).

Files: receipts.jsonl, cfg-{cpu,gpu}.json, vision_1m_bench.py, needles-*.json, images,
server-{cpu,gpu}.log (this dir).
