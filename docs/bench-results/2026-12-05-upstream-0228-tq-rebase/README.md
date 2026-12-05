# Upstream v0.2.28 rebase of the TQ fork (2026-12-05)

Question (Jacob): update the house rebase (~/strata-0226-tq, tq/0226 = v0.2.26 + 69 picks) to the
latest upstream. v0.2.27/v0.2.28 tagged since the 12/04 port; v0.2.28 = 221 commits over v0.2.26,
81 engine files touched, Control 0.1.74 -> 0.1.75.0 (mostly app/Terminal/downloads/Qwen4-install
work, plus q4lite HIP spec-round and engine-head gating changes).

## The rebase (branch tq/0228, tip 31f7feff9, tree ~/strata-0226-tq)
- Worktree ~/strata-rebase-0228 off v0.2.28 (house checkout untouched while serve up).
- git cherry -v v0.2.28 tq/0226: 69 "+" picks, 0 absorbed upstream. File-overlap pre-check:
  only engine/src/program/generate.cpp shared between our delta and upstream's.
- ALL 69 picked CLEAN (zero conflicts, zero empty skips) — generate.cpp auto-merged.
- Zero drift, both gates: range-diff shows only the -x annotations; diff-of-diffs
  (v0.2.26..tq/0226 vs v0.2.28..tq/0228, -U0 +/- lines) = 0 lines.
- Serve layer on the rebased tree: unittest 79/79 (incl. the 3 forget cases), web tests 6/6.
- Vision reader: terminal/tools/vision unchanged v0.2.26..v0.2.28 -> build-vision-gpu binary kept.
- Build: incremental cmake --build build + build-tests -j24 (systemd scope), zero errors.
- Parity 5/5: kv_turbo_parity, qsa_prompt_attn_parity (incl FUSEHASH), qsa_merge_daily_parity
  default+daily, rope_parity (17.35 s total).

## A/B method
hq_bench_ab.py (copy of the 12/04 harness; R/SERVER/needle paths repointed to the house tree,
boot stderr captured to server-<arm>-stderr.log). 2 rounds, arms alternating boot order
(r0 old->new, r1 new->old), port 8091, GPU-free gates, distinct topic per (case,round), warm
throwaway per boot, engine timings + draft counters, needle_bench 32K depths 10/50/90 per boot.
Arms: old = banked strata-0226-aab90765d (the adopted 12/04 engine + FORGET pick), new = the
0228 rebuild. SAME house config both arms (1M native, turbo4 KV, kv-resident 32768, reserve 391,
expert-cache auto, MTP orca-rt-q4_0-dvocab spec 4 min-p 0.35, prefill auto, engram Q8_0 PLE-only,
GPU vision, STRATA_ENGINE_NICE=0), same server.py (0228 + FORGET) and venv.
Harness gotcha fixed: --out/--arm must be ABSOLUTE paths — boot() derives the arm cfg path from
Path(--out).parent and launches server.py with cwd=tree root, so a relative --out makes server.py
exit 1 on a missing relative cfg (cost two false starts; stderr capture added to the copy).

## Results (medians over rounds; tg/predicted tok/s, pp/prompt tok/s)
| case | old tg | new tg | Δtg | old pp | new pp | Δpp | accept o/n | ttft o/n |
|---|---|---|---|---|---|---|---|---|
| shallow4K | 196.7 | 187.2 | -4.8% | 3690 | 4413 | +19.6% | 64.5/63.2 | 1.09/0.92 |
| deep46K | 175.6 | 172.9 | -1.5% | 4209 | 5191 | +23.3% | 68.2/60.6 | 11.22/9.11 |
| vdeep100K | 177.4 | 172.2 | -2.9% | 4122 | 5055 | +22.6% | 65.5/62.9 | 22.13/18.07 |
| code | 236.0 | 243.0 | +3.0% | 202 | 200 | -1.0% | 69.9/72.9 | 0.25/0.26 |
| reproduce25K | 325.0 | 327.8 | +0.8% | 4159 | 5156 | +24.0% | 94.2/86.5 | 5.97/4.82 |

PP is a SYSTEMATIC +20-24% on every deep case (both rounds), TTFT down ~19% deep / ~18% vdeep.
TG medians are within the known acceptance-coupled noise class: paired rounds flip sign tracking
draft acceptance (shallow r0 -17.6% @ accept 67.3->46.9, r1 +9.4% @ 61.7->79.5; reproduce r0
+17.4%, r1 -13.4%; deep r0 +11.1%, r1 -12.2%) — the same residency-coupled FP-rounding pattern
documented in the 12/04 receipts, not a systematic decode delta. Code +3% both rounds with
acceptance up both rounds. Boots 14.0 s all four, expert fill 9557 slots / 15.87 GiB all four.
Needles 12/12 (both arms, both rounds, depths 10/50/90). No case failures.

## Verdict + ADOPTED (12/05 ~12:20 EST)
v0.2.28 + TQ is a clear win: deep prompt +20-24%, TTFT ~-19%, decode at parity, correctness
gates all green. House :9000 restarted on the rebuilt binary in place (same tree
~/strata-0226-tq — directory name is historical — branch tq/0228, engine 0.1.75.0, config
strata-qwen4-orca-1m-gpu.json unchanged, model_name kept for conversation-spill continuity).
Adoption boot: loaded ~20 s, "session is up (engine 0.1.75.0)", expert cache 9556 slots /
15.86 GiB (1 slot / 0.01 GiB under the A/B boots — boot-time free-VRAM noise in the auto
sizer, not a residency change), probe 144*12=1728 (tg 234.5), FORGET probe
{"status":"forgot","parked":0,"files":0}. Pushed ProTekk/tq/0228 = 31f7feff9.
Rollback: banked binary ~/Strata-data/binaries/strata-0226-aab90765d + config
strata-qwen4-orca-1m-gpu.json.bak-0226 + branch tq/0226 (ProTekk) — revert exe to the banked
binary, restart strata-house. Post-swap watch item: live-traffic draft acceptance (same as 12/04).
Files: receipts.jsonl, needles-*.json, cfg-*.json (as-booted, hq-* namespaces), hq_bench_ab.py,
ab-console.log, server-*.log, server-*-stderr.log (this dir).
