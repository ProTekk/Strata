# v0.2.19 rebase receipts (2026-11-22)

## Rebase
- Old base: v0.2.17 + 3 post-tag upstream fixes (3142b66b9, engine 0.1.63) — the v0.2.17 rebase had landed on origin/main's tip, which carried the Docker-ignore, Windows-CRLF and comment-path fixes past the tag. Those three are IN v0.2.19, so they drop out of the fork delta (not losses).
- New base: v0.2.19 tag (c6f6427d9 = origin/main tip, engine 0.1.65). 282 upstream commits since v0.2.17: the inkling2 standalone engine (CUDA/HIP/Metal/SYCL backends), hy4flash, RDNA3 waves, and the sm_120/89/86 Flash-Next optimization wave.
- hyperqwen-ports: 68 custom commits re-picked with -x onto v0.2.19 (branch rebase/0219). 68/68 applied, 0 drops, 0 empty skips. 1 pick conflict (dflash2, below) + 1 post-pick semantic adaptation (verify.cpp megakernel seam, below) + 1 spill-guard allowance update.
- Backups: backup/hyperqwen-ports-0217 (7954d5bb8). Old-arm worktree ~/strata-0217-arm kept for the A/B (mirrors ~/strata-0215-arm).
- Serve was DOWN (Jacob's graceful ^C, screen strata idle); cloud-model agent, GPU free — full gate open. Worked in the house checkout directly (no live serve to protect).

## Conflict (1 pick) + adaptations (2 commits)
1. e9acea358 (dflash2 gemm4_rows spill fix, STACK 16 -> 0) vs upstream's DFlash2 TC wave (+975 lines): upstream refactored all four GEMM epilogues into df2_reduce_store_cols<R>() and added the INT8 TC gemm_tc_kernel. Our xs[8] -> xc scalar-scale loop fix auto-merged; the epilogue re-derivation conflicted. Resolution: keep upstream's helper + TC kernels, re-derive the store geometry at the helper call site (epilogue-only, same indices/stores) so the small-block instantiations still don't keep sub/row0 live across the loop. Value-identical by construction; spill guard confirms (below).
2. 4e5b44b8f [Engine] adapt the fp16 GDN state port to 0.2.19's GDN megakernel seam: upstream's new use_mk/MkGdnArgs block reads state/hist as float*; our HyperQwen port's gdn_row/gdn_conv_row return void* (half storage under --gdn-state-fp16). Auto-merge does not compile. Fix: gate use_mk on !gdn_state16_enabled() + casts. g_megakernel() is HIP-only (false on CUDA), so the house path is untouched either way; HIP+fp16 now falls back to the regular fp32-math path instead of misreading half storage.
3. 8a63fe321 toolchain gates: upstream's own sm_86 wave grew gr_write_norm_rs_kernel STACK 40 -> 96 (REG 37 -> 40) on the house CUDA 13.5 toolchain; their ALLOWED entry still says 40. Updated to the measured 96 with a re-measure note (precedent: a3cd33006 for v0.2.12's MMQ kernel).

## Verification
- diff-of-diffs (diff-of-diffs.txt): `git diff -U0 3142b66b9..backup/hyperqwen-ports-0217` vs `git diff -U0 v0.2.19..rebase/0219`, +/- lines only: 58 drift lines, ALL in the three documented adaptations above (dflash2 epilogue x2, verify.cpp megakernel gate/casts/include, spill-guard entry). The other 67 commits' deltas are preserved line-for-line.
- range-diff (range-diff.txt): 68 pairs, all `!` from the added -x annotation (expected); the only interdiff code lines are the dflash2 adaptation.
- Parity gate (GPU free, serve down, 12:47): 6/6 — qsa_prompt_attn_parity 18.24s, kv_turbo_parity 1.64s, qsa_merge_daily_parity_default 1.58s, qsa_merge_daily_parity_daily 1.46s, gdn_state16_parity 0.27s, rope_parity 0.15s (ctest-parity.log).
- Spill guard: libstrata_kernels 2641 kernels / 431 stack users / 0 not allowed; core, pf_own (5 baseline-known), qwen35 clean; prefill clean after the gr_write_norm_rs allowance update. quant/spec/pf_fp4 carry no device code in this sm_86 config.

## Builds
- Production: build/, house flags (TESTS=OFF, NATIVE_EXPERTS=ON, sm_86, Release, Ninja, CUDA 13.5), incremental + ccache over the 0217 object cache — build/strata 76,420,152 bytes (0217: 73,928,616; growth = upstream's new kernels).
- Parity: build-tests/ (TESTS=ON), 657 targets — success.
- Vision reader: terminal/tools/vision has ZERO upstream changes v0.2.17..v0.2.19 — build-vision-0216/bin/strata-vision kept (source-identical). The stale build-vision/ cache predates the 0.2.16 layout move and cannot reconfigure in place; left alone.
- Old engine binary banked: ~/Strata-data/binaries/strata-0217-7954d5bb8.

## Upstream defaults that touch the house (0.2.19 sm_86 wave)
- Six new bit-exact default switches on sm_86 (STRATA_SM86_PERF=0 / STRATA_DEFAULTS=026 turns the set off; a switch you set is kept): DEQUANT_SIDE, QFUSE, LFUSE, PLE_COMPACT, PLE_COPY_STREAM, PF_FUSED_KQ. The last one is a NEW fused K-quant prompt path — the house IQ4_XS prompt path changes at adoption, hence the A/B below.
- STRATA_VERIFY_DEVICE_HITS=1 default on cards > 16 GiB (the 3090 qualifies): on-device verify hit planning.
- STRATA_HC_Q8 stays opt-in (168dcb093) — the house sets it explicitly, unchanged.
- STRATA_POOL_DEP (0.2.17's one house default change) still on; house --pool-workers 15.
- ADAPT_FETCH=2 / PCIe CPU-share rules: cc 12.x only, inert on the 3090.
- GDN megakernel: HIP opt-in only, false on CUDA — inert on the house (and gated off under fp16 state by adaptation 2).

## Engine A/B (0217 vs 0219, house IQ4_XS, 2 alternating rounds, 12:52-13:05)
Old arm: ~/strata-0217-arm worktree (backup/hyperqwen-ports-0217) + banked 0217 prod binary, own-era server.py. New arm: build/strata (0219). House config verbatim (turbo4, fp16 GDN, rt-hq995, env knobs), reasoning budget 512, temp 0. Round means:

| case | old 0217 | new 0219 | delta |
|---|---|---|---|
| tg@4096 | 71.4 (71.1/71.7) | 71.9 (69.5/74.3) | +0.7% (boot-order noise) |
| pp@4K | 1377 (1306/1449) | 1538 (1544/1531) | **+11.6%** |
| tg@46080 | 91.45 (91.9/91.0) | 85.6 (84.3/86.9) | **-6.4%** |
| pp@46K | 2713 (2715/2711) | 2716 (2713/2720) | flat |
| pp@32K suffix | 778 (866/690) | 851 (853/849) | suffix case, old r2 outlier — not comparable |
| drafts@46K | 21/23 both rounds | 19/23 both rounds | deterministic, see probes |
| drafts@4K | 20/35 both | 20/35 both | identical |
| expert cache | 7171 slots | 7169 slots | auto line 6123 -> 6121 (~10 MiB more pre-cache alloc in 0219) |
| 46K expert hit rate | 85.8% (18528/21600) | 84.2% (18182/21600) | deterministic both rounds |

Boot sets: old = 7 exact sm_86 switches (0217 table); new = 13 (adds DEQUANT_SIDE QFUSE LFUSE PLE_COMPACT PLE_COPY_STREAM VERIFY_DEVICE_HITS). PF_FUSED_KQ is in the source table but NOT applied on this pack (native IQ4_XS, not K-quants). Draft head 27110 tokens both arms; prefill chunk 16384 both.

## Isolation probes (new binary, one boot each, same cases; probes.jsonl)
| probe | override | slots | 46K hits | tg@46K | drafts |
|---|---|---|---|---|---|
| A | VERIFY_DEVICE_HITS=0 | 7169 | 84.2% | 86.5 | 19/23 |
| B | all 6 new switches=0 | 7170 | 84.6% | 90.0 | 20/26 |
| C | --expert-cache 7171 (explicit pricing -> 7307 actual) | 7307 | 85.8% | 95.2 | 20/26 |
| D | --expert-cache 6123 (-> 7171 actual, old count) | 7171 | 84.2% | 86.1 | 19/23 |
| E | D + VERIFY_DEVICE_HITS=0 | 7171 | 84.2% | 87.1 | 19/23 |
| F | D + all 6 new=0 | 7171 | 84.6% | 91.3 | 20/26 |
| G | QFUSE=0 LFUSE=0 (rest default) | 7169 | 85.0% | **92.5** | 20/27 |
| H | DEQUANT_SIDE=0 (rest default) | 7170 | — | 87.7 | 19/23 |
| I | PLE_COMPACT=0 PLE_COPY_STREAM=0 | 7169 | 84.2% | 87.0 | 19/23 |

Findings:
- Slot count is NOT the cause: D pins the old 7171 exactly and stays at 86.1/84.2%; C's accidental 7307 slots scores 95.2 (more residency = more speed, as expected).
- VERIFY_DEVICE_HITS is NOT the cause: A/E identical hit pattern to default (with --pcie-frac 0 the device plan is inert: "no plan/PCIe flag waits").
- **QFUSE/LFUSE (the GR-path quant fusions) are the cause**: G restores tg@46K to 92.5 (old: 91.45) and the hit rate to 85.0%, while KEEPING the shallow PP gain (1510 vs old 1377, +10%). H/I show DEQUANT_SIDE and PLE_* are deep-neutral. The fusions change the expert access/eviction sequence at depth (21600 lookups, 18182 vs 18528 hits) — numerically "exact" per upstream, but residency-pattern-changing on this pack.
- Draft acceptance rates are not comparable across different draft_n (spec chain dynamics); tg is the integrating metric. The 19/23 vs 21/23 split is the same residency-coupled class documented in 244c82d91.
- Explicit --expert-cache N does NOT mean N actual slots: 7171 -> 7307, 6123 -> 7171 (different pricing path than auto). Don't pin by guess.

## Vanilla control (Jacob's call: rule out the fork's own work)
Fresh clones at the tags, ZERO fork commits: ~/strata-0219-vanilla (c6f6427d9) + ~/strata-0217-vanilla worktree (12d491da4). Same house pack/knobs, --kv q4_0 (upstream's rotated 4-bit KV, ~turbo4 footprint; vanilla cannot run turbo4), no --gdn-state-fp16 (fork-only). House env knobs kept. One boot per arm (vanilla.jsonl, vanilla.out):

| arm | slots | tg@46K | pp@4K | 46K hits | drafts@46K |
|---|---|---|---|---|---|
| v0217 vanilla (7 switches) | 7135 | 83.8 | 1512 | 87.1% (22582/25920) | 20/30 |
| v0219 vanilla (13 switches) | 7134 | 78.3 (**-6.6%**) | 1604 (+6%) | 85.6% (23001/26880) | 17/28 |
| v0219 + QFUSE=0 LFUSE=0 (11) | 7134 | **83.0 (restored)** | 1603 (gain kept) | 85.7% (21803/25440) | 19/27 |

**The fork is exonerated**: vanilla 0219 reproduces the same -6.5% class deep-tg drop vs vanilla 0217 on the same pack, and the same two switches restore it while keeping the shallow PP gain. The regression is upstream's QFUSE/LFUSE default (GR-path quant fusions change the expert access/eviction sequence at depth), not the rebase, not the HyperQwen ports, not the megakernel adaptation. Vanilla absolute tg sits below the fork's (83.8 vs 91.45 at 0217) — the fork's fp16 GDN state (+26 slots) and turbo4 KV footprint buy the difference; vanilla runs fp32 GDN state and q4_0 KV.

## Adoption (13:35, house IQ4_XS pack, screen strata, port 9000)
- House env gains **STRATA_QFUSE=0, STRATA_LFUSE=0** (both turbo4 configs: IQ4_XS adopted, IQ3_S mirrored untested). "A switch you set is kept" — the other 11 sm_86 defaults stay on. Way back: remove the two env lines.
- loaded:true in ~75 s. Fill line: **expert cache 7169 slots, 16.34 GiB** (auto 6121; the 0219 pre-cache allocation costs 2 slots vs 0217's 7171 — probe D showed the count itself is speed-neutral at fixed policy).
- Boot verified: 11 exact speed switches (ADAPT_LAG CPU_IQ_ALL_EXACT1 SIDE_MIXER GR_UP75 GU_SWIGLU QSA_ROWS B6_MMVQ_ROWS DEQUANT_SIDE PLE_COMPACT PLE_COPY_STREAM VERIFY_DEVICE_HITS); --kv turbo4 --kv-resident 32768 --resident-budget-gib 46 --vram-reserve-mib 896 --spec 6 --mtp rt-hq995 --gdn-state-fp16 --pool-workers 15; draft head 27110 tokens; prefill chunk 16384; conversation cache SSD tier ON.
- Text probe: "REBASE-0219-OK" exact, finish stop (shallow single-shot tg 65.6 — boot-order caveats, not a speed claim).
- Expected house effect vs 0217: shallow PP +10-12%, deep PP flat, deep tg at parity (probe G 92.5 vs old 91.45), 2 fewer expert slots. Live-traffic acceptance check happens as the house uses it (serve log per-turn drafts/hit rate).
- Kept for future controls: ~/strata-0219-vanilla + ~/strata-0217-vanilla (tag builds, house-flag parity with the fork build), ~/strata-0217-arm (old fork arm), ~/Strata-data/binaries/strata-0217-7954d5bb8.
