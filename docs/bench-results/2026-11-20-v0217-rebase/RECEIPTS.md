# v0.2.17 rebase receipts (2026-11-20)

## Rebase
- Old base: v0.2.16 (64524fb9f, engine 0.1.62). New base: origin/main 3142b66b9 = v0.2.17 tag (12d491da4, engine 0.1.63) + 4 post-tag fixes (PLE make_room file-cache fix, Docker ignore, Windows CRLF tests, comment paths).
- clean/main-tq: 65 custom commits re-picked with -x onto the new base -> tip 5e01e30a3. All 65 applied; 1 content conflict, 0 drops, 0 empty skips.
- hyperqwen-ports: +2 commits (930bff2cc WIP, 7fcff0e4a adopted) re-picked clean on top -> tip 7fcff0e4a.
- Backups: backup/clean-main-tq-0216 (3b5ceffdb), backup/hyperqwen-ports-0216 (c106455fc).
- Worked in a separate worktree (~/strata-rebase-0217) so the house checkout was untouched while the serve was still up; branch refs moved after verification.

## Conflict (1)
- tools/check_cuda_spills.py at 6dbe0f8db (toolchain gates): upstream's new i8_kernel sm_86 ALLOWED entry (fc00ff5e5) landed in the same dict spot as our kv_append_turbo_kernel entry. Additive on both sides -> kept both. Resolved commit's diff verified byte-identical to the original pick's diff.

## Verification
- diff-of-diffs: `git diff -U0 64524fb9f..backup/clean-main-tq-0216` vs `git diff -U0 origin/main..rebase/0217-tq`, +/- lines only: **0 drift lines**. Same check for the hyperqwen delta: **0 drift lines**. The fork's entire code delta is preserved line-for-line.
- range-diff (range-diff.txt): all 65 pairs `!` from the added -x annotation lines (expected); the only non-context interdiff changes are *.log/*.logpos gitignore lines shifting between receipt commits. Context shifts from upstream's verify.cpp refactor (gdn_groups_on static lambda -> g_batch_gdn_groups macro, f653fe948) — our seams do not reference the old name; syntax checks confirm.
- CPU syntax checks (-fsyntax-only, sequential): verify.cpp, mtp.cpp, prefill.cpp, generate.cpp, layer.cpp, session.cpp, conversation_state.cpp — all OK.
- cmake configure (engine root, CUDA 13.5 nvcc, sm_86, TESTS=ON): clean.

## Parity gate (GPU free, serve down, 09:34)
```
1/6 Test  #69: qsa_prompt_attn_parity ...........   Passed  18.19 sec
2/6 Test  #70: kv_turbo_parity ..................   Passed   1.65 sec
3/6 Test  #75: qsa_merge_daily_parity_default ...   Passed   1.59 sec
4/6 Test  #76: qsa_merge_daily_parity_daily .....   Passed   1.48 sec
5/6 Test  #99: gdn_state16_parity ...............   Passed   0.27 sec
6/6 Test #144: rope_parity ......................   Passed   0.16 sec
100% tests passed, 0 tests failed out of 6
```
(A later ctest re-run with the house serve back up failed qsa_prompt_attn_parity with "malloc fuse: out of memory" — VRAM contention, not a code regression; the gate above is the valid run.)

## Builds
- Production: main repo build/, house flags (TESTS=OFF, NATIVE_EXPERTS=ON, sm_86, Release, Ninja), incremental over the v0.2.16 object cache — success, build/strata 73,928,616 bytes.
- Parity: worktree build-check (TESTS=ON), strata + the 5 parity targets — success.
- Vision reader: terminal/tools/vision has ZERO upstream changes v0.2.16..v0.2.17 — existing build-vision-0216 binary kept (source-identical).
- Old engine binary banked: ~/Strata-data/binaries/strata-0216-e8f38d6a0 (for an A/B if wanted).

## Adoption boot (09:37, house IQ4_XS pack, screen strata)
- Jacob stopped the house serve himself at 09:20 (graceful ^C in screen) — GPU handoff for this rebase. Restored on the new build after the gate.
- loaded:true in ~66 s. Fill line: **expert cache 7171 slots, 16.35 GiB** — exactly the HyperQwen-adopted count (7075 base + 26 fp16-GDN + 68 draft-vocab + 2). Auto line: 17.54 GiB free, 896 MiB reserved -> 6123 (conservative uniform-max sizing, as documented).
- Boot args verified: --kv turbo4 --kv-resident 32768 --resident-budget-gib 46 --vram-reserve-mib 896 --spec 6 --mtp rt-hq995 --gdn-state-fp16; draft head over 27110 tokens (the recalibrated vocab); prefill plan chunk 16384; conversation cache SSD tier ON (32 GiB cap).
- Text probe: "REBASE-0217-OK" exact, finish stop, tg 93.3 tok/s (shallow, boot-order caveats apply), drafts 26/37 accepted.

## Upstream defaults that touch the house (watch items)
- STRATA_POOL_DEP now ON by default (902ea2328): per-expert dependency queue in the CPU pool's native layer calls. The house runs --pool-workers 15, so this is the one default change in the decode path. No A/B run yet — parity + probe only. STRATA_POOL_DEP=0 is the way back if a regression shows.
- STRATA_ADAPT_FETCH=2 default (cc 12.x ≤16 GiB) and the PCIe-link CPU prompt share rule (cc 12.0): NOT applicable to the house 3090 (sm_86, 24 GiB).
- f32->bf16 NaN preservation (fda204b5c): affects NaN inputs only; no house impact expected.
- Everything else new in 0.1.63 is opt-in (STRATA_ROUTE_WIN, STRATA_SLOT_READ_WIDE/AHEAD, STRATA_P2P_HANDOFF/DECODE_SCATTER, STRATA_TQP_AVX2_FAST, ...) — off unless named.
