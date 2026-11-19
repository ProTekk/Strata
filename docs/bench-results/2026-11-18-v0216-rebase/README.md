# v0.2.16 rebase receipts (2026-11-18/19)

Rebase of the TurboQuant fork onto upstream v0.2.16 (engine 0.1.61 -> 0.1.62).
Upstream removed llama.cpp's MMQ prompt kernels entirely (3e26b4e15) and moved
the top-level layout (4058aa782). 59 of 60 custom commits replayed; the JCAP
commit (0afeb0ec9) dropped - its only target, src/prefill/moe_mmq.cu, is gone
and the knob was measured negative, never adopted. Range-diff: zero code drift
except the verify.cpp conflict resolution (upstream STRATA_BATCH_SLOT_RUNS
loop kept intact; the turbo append branch stays per-row, outside the gate).

## Parity gates (new build, GPU): 5/5

qsa_prompt_attn_parity 18.0s, kv_turbo_parity 1.6s,
qsa_merge_daily_parity_default 1.6s, qsa_merge_daily_parity_daily 1.5s,
rope_parity 0.15s. See ctest-parity.log.

## Same-night engine A/B (provisional - 2 alternating rounds, not the 6-boot protocol)

Old arm: cca42f772 build (0.1.61+TQ) through the old serve/server.py
(git worktree strata-0215-arm). New arm: b556e5194 build (0.1.62+TQ) through
terminal/serve/server.py. House config both arms: turbo4, --kv-resident 32768,
--resident-budget-gib 46, spec 6, vram-reserve 896, pcie-frac 0, pool-workers 15,
env HC_Q8=1 ROUTE_RESIDENT=0.25 ATTN_DAILY=1 ROUTE_PRIOR=0 KVA=0
ROUTE_TAIL_SKIP=0 PREFILL_CPU_SHARE=0, vram_elastic false.
Per boot: warm (8 tok), tg@4096 (128), tg@46080 (128), pp@32K (1).
Harness: engine_ab.py; raw records: ab.jsonl.

| case        | metric | old r1 | old r2 | new r1 | new r2 |
|-------------|--------|--------|--------|--------|--------|
| tg@4096     | pp     | 1516.4 |  809.3 | 1053.0 | 1557.1 |
| tg@4096     | tg     |   57.5 |   56.5 |   51.1 |   56.1 |
| tg@46080    | pp     | 2736.1 | 2734.4 | 2718.6 | 2739.4 |
| tg@46080    | tg     |   77.5 |   77.3 |   79.8 |   82.3 |
| pp@32K      | pp     |  918.4 |  904.6 |  920.5 |  925.4 |
| boot        | s      |   76.1 |   58.0 |   70.0 |   60.0 |

Draft acceptance @46K: old 57% / 57%, new 64% / 64% (both rounds).

### Findings

1. Deep prompt PP at parity (2735 vs 2729 mean, -0.2%): the MMQ removal did
   not hurt the house deep-prompt path on the 3090 (experts resident-cached).
2. tg@46K +4.7% mean (77.4 -> 81.1) with draft acceptance +7pp, consistent
   across rounds - upstream's verify/mtp changes (chain_extend, #879 logits
   row, batch-slot groundwork) look like the cause. Not yet isolated.
3. The shallow pp@4K spread is BOOT-ORDER machine state, not the engine:
   whichever arm booted first in the session scored ~1500 t/s, the second
   ~800-1050 (old r2 809, new r1 1053). Symmetric across engines; round-mean
   pp@4K: old 1163, new 1305. Do not read a single shallow boot as a verdict.
4. pp@32K here is the conversation-cache SUFFIX case (prompt_n=1980 after the
   46K conversation shares the lighthouse prefix), not raw 32K PP - same for
   both arms, comparable, but not the JCAP-probe-style cold number.
5. Boot: 6043 expert slots (old 6044), 896 MiB reserve held (vram_elastic
   false), 45.18 GiB resident RAM page-locked, no VRAM warning on the new
   arm (the old arm logged the 497 MiB free warning once).
6. New upstream default: the conversation cache's SSD tier is ON
   (~/Strata-data/conversation-spill/, up to 32 GiB) - parked conversations
   spill there instead of dropping.

## Adoption

House serve restored on the new stack 2026-11-19 00:18 EST (screen strata):
build/strata (0.1.62+TQ, tests OFF) + terminal/serve/server.py + fresh vision
reader build-vision-0216 (terminal/tools/vision). Health ok; text probe pass
(spec 11 drafts / 6 accepted); image probe pass (red64.png -> "Red", own tower
qwen3vl_merger loaded 0.6s). Layout fixes the config needed: --expert-profile
-> terminal/data/expert-profile.bin; run script -> terminal/serve/server.py.
Old binary kept at build-0215-baseline; old-layout fallback worktree
~/strata-0215-arm (backup/clean-main-tq-0215) symlinks it.
