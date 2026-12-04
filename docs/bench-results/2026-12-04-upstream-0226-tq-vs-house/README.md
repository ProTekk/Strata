# Upstream v0.2.26 + TQ port vs the house merged engine (2026-12-04)

Question (Jacob): is upstream's official Qwen4-35B-A3B implementation better than ours?
Design: hold the turbo-KV layer constant — port our TQ commits onto official v0.2.26, then A/B
that engine against the house engine on the SAME orca abliterated Mix-33G pack, config, server.py
and venv. GPU handoff: Jacob switched the agent to a cloud model; house serve stopped for the
receipts and RESTORED afterward on the unchanged house engine (adoption is Jacob's call).

## The port (branch tq/0226, tree ~/strata-0226-tq, engine 0.1.74)
- Base: Niko1221/Strata v0.2.26 (119f81f2e), fresh clone ~/strata-0226-vanilla (pristine control).
- 60 TQ commits picked (52 clean, 8 conflict stops). Dropped as superseded: Alexey's raw qwen4-opt
  0d42d69f1 + his README (upstream ships the fenced STRATA_Q4_OPT port a389331b9), the old merge
  receipts 99c4933ca. Skipped (not turbo-KV): HyperQwen fp16-GDN ports, temporary chat, IQ3_S model
  A/B docs, old rebase receipts, tuning/yarn test docs (15).
- Conflict resolutions (all additive upstream-vs-TQ):
  - generate.cpp / conversation_snapshot.cpp: kv_fp8.hpp + kv_turbo.hpp includes; --kv validation
    accepts fp8 AND turbo tiers; snapshot format word carries fp8 (+32) AND turbo (+32+64*tier)
    tags — mutually exclusive states, restore compares the whole word (equality, not bit tests).
  - qsa_prompt_attn.cu KV_MODE 5 double-booking: upstream fp8 and TQ turbo both own mode 5.
    Resolution: shared mode-5 gather with runtime qsa_pools_fp8(p) dispatch; fp8 launches with a
    TIER=-1 sentinel so RAW4/RAW8 (keyed on TIER 1/0) stay off and Smem keeps half rows; the fp8
    body is guarded `if constexpr (!Smem<...>::RAW)`; rows are S.kv.k/S.kv.v (Rows accessor).
    Launch dispatch already keys turbo on pools.k_turbo vs fp8 on the flag — never mixed.
  - qsa_prompt_attn_parity.cpp: upstream non-finite guard AND our FUSEHASH bitwise chain both kept.
  - [Layout] ba886efa8 completed (NOT superseded): moves TQ receipts bench/results -> docs/bench-results
    and fixes the four harness tools' paths; 4 rename/delete files from the skipped v0.1.45 receipts
    commit dropped.
- Build: house flags (Release, sm_86, q4_lite, NATIVE_EXPERTS=ON, PORTABLE=OFF, WERROR=OFF, ccache).
  One compile fix after the picks: the RAW8 pick (b7780e94a) made TIER=0 raw too — hence the sentinel.
- Parity 5/5: kv_turbo_parity, qsa_prompt_attn_parity (incl FUSEHASH), qsa_merge_daily_parity
  default+daily, rope_parity.

## A/B method
hq_bench_ab.py (tools/hq_bench.py parameterized to the house server.py/venv): 2 rounds, arms
alternating boot order (r0 house->upstream, r1 upstream->house), port 8091, GPU-free gates,
distinct topic per (case,round), warm throwaway per boot, engine timings + draft counters,
needle_bench 32K depths 10/50/90 per boot. Config identical both arms: turbo4 KV, kv-resident
32768, 512K yarn, expert-cache 10240 all-on-card, MTP orca-rt-q4_0-dvocab spec 4 min-p 0.35,
prefill auto, engram Q8_0 PLE-only, env STRATA_ENGINE_NICE=0.

## Results (medians over rounds; tg/predicted tok/s, pp/prompt tok/s)
| case | house tg | upstream tg | Δtg | house pp | upstream pp | Δpp | accept h/u |
|---|---|---|---|---|---|---|---|
| shallow4K | 192.1 | 195.6 | +1.8% | 3779 | 3743 | -1.0% | 55.0/57.7 |
| deep46K | 179.5 | 177.2 | -1.3% | 4200 | 4202 | +0.0% | 55.8/60.0 |
| vdeep100K | 182.8 | 183.5 | +0.4% | 4104 | 4107 | +0.1% | 72.8/74.0 |
| code | 255.1 | 244.6 | -4.1% | 216 | 213 | -1.6% | 70.0/68.7 |
| reproduce25K | 355.9 | 338.2 | -5.0% | 4168 | 4165 | -0.1% | 93.2/86.3 |

Paired rounds (same topic): deep46K r0 -8.6% / r1 +5.3%; reproduce25K r0 +6.5% / r1 -15.8% —
the swings track draft-acceptance shifts (e.g. reproduce r1 accept 94.0 house vs 82.7 upstream),
the known residency-coupled FP-rounding acceptance class, not a systematic engine speed delta.
TTFT identical (1.06/1.07 shallow, 11.24/11.24 deep, 22.21/22.20 vdeep). Boots 10-12 s both,
expert fill 10240 slots / 17.0 GiB both. Needles 12/12 (both arms, both rounds, depths 10/50/90).
No case failures.

## Verdict
Upstream v0.2.26 + TQ is at SPEED PARITY with the house merged engine on the house pack/config —
no systematic advantage either way; deep PP, vdeep, TTFT, boot and residency are identical.
Upstream's edge is engineering/breadth (fenced STRATA_Q4_OPT + runtime A/B switch, Loop 2-pass,
--elastic, 1M context menu on vanilla quants, packaging, tested tooling), not decode speed.
The README-vs-house "237 vs 288.8" gap from the desk comparison is conditions (synthetic vs real
traffic, 256K int8 vs 512K yarn turbo4, vanilla vs abliterated pack), confirmed not an engine deficit.
Acceptance shifts between bases are topic/round-dependent; per house discipline, validate on live
traffic before calling any quality concern real. Adoption of tq/0226 is pending Jacob's call.

House serve restored: strata-house.service, /health loaded:true, expert cache 10240 slots 17.00 GiB,
probe 144*12=1728. Files: receipts.jsonl, needles-*.json, cfg-*.json, hq_bench_ab.py, build.log,
server-*.log (this dir).

## ADOPTED (12/04 ~13:40 EST, Jacob's call: "lets stick to the new official with our turbo commits")
House :9000 now runs THIS branch's engine: strata-qwen4-merged-turbo4.json exe/cwd swapped to
~/strata-0226-tq/build/strata (0.1.74); run script, server.py (strata-rebase-0225) and venv
unchanged — the exact arm-U combination the A/B validated. model_name kept (qwen4-orca-merged-tq)
for conversation-spill continuity (turbo4 snapshot format identical, parity bit-exact).
Adoption boot verified: engine process path = tq build, "session is up (engine 0.1.74)",
expert cache 10240 slots 17.00 GiB, verify windows captured no-error, probe 144*12=1728
(tg 193.1, drafts 2/4). Rollback: config .bak-0225 + binary banked at
~/Strata-data/binaries/strata-0225-qwen4-99c4933ca (0.1.73) — revert exe/cwd, restart strata-house.
Post-swap watch item: live-traffic draft acceptance (the A/B showed topic-dependent acceptance
shifts between bases; rollback trigger = sustained acceptance/tg degradation on real chats).

## Vision added (12/04 ~13:42, Jacob: "did we grab the vision files yet?")
mmproj-F16.gguf from unsloth/Qwen4-35B-A3B-GGUF @85a51187d9 (899,283,200 B; sha256
3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6 = HF LFS oid; GGUF arch clip,
type mmproj) hardlinked to ~/Strata-data/models/mmproj-Qwen4-35B-A3B-F16.gguf. CPU strata-vision
built from THIS tree (terminal/tools/vision, STRATA_VISION_CUDA=OFF default):
build-vision/bin/strata-vision — qwen3vl_merger tower, 27 layers, width 1152, 16 threads,
0 MiB VRAM, loads in 0.6 s. Config vision block gpu:false (exe/mmproj/model=orca trunk/
max_tokens 1024). Restart verified: /health images:true, expert fill UNCHANGED 10240 slots /
17.00 GiB, --vision in engine argv, conversation-cache-mib auto-adjusted 13056->12288 by
server.py. Image probe accurate (red circle + black outline, blue rectangle, text placement),
tg 257.8 @ 261 prompt tokens. Cache-layout note: hub-root blob basename is NOT the content
hash — verify against the per-repo blob symlink name or HF lfs.oid (hf-download skill patched).
