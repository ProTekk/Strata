# Upstream main-1223 rebase (Niko1221/Strata @ 112694e6c, v0.2.40+44, engine 0.1.92)

Date: 2026-12-23. Tree: ~/strata-rebase-0237 worktree, branch rebase/0240-main → mmproj-gpu-swap.
Resumes the 12/21 session (v0.2.37 rebase completed git-side, never built; push halted on personal data).

## Rebase

- Base: origin/main 112694e6c (159 commits past the 0237 base 7c98495a3; tags v0.2.38/39/40 landed since).
- 95 picks (git cherry: 95 `+`, 0 patch-equivalent), scripted loop, `-x`. 2 conflicts:
  1. `engine/src/kernels/cpu/native_expert.cpp` — kept the fork's mixed gate/up activation-format guard,
     took upstream's rewritten whole-block geometry check (richer error diagnostics). Both semantics preserved.
  2. `docs/bench-results/README.md` — auto-generated index, regenerated with tools/bench_results_index.py.
- Zero code drift: diff-of-diffs (7c98495a3..d8176b961 vs origin/main..new-tip, -U0 +/- lines) identical for
  every file except the regenerated index. `git rev-list --count origin/main..HEAD` = 95 (no silent drops).

## Build fixes (three seams — all latent in the never-built 0237 rebase)

The 0237 rebase was git-verified but never compiled; the first build here surfaced three broken seams,
fixed in the "[Engine] build fixes" commit on this branch:

1. `verify_kernels.cu` — duplicated `gdn_commit_layers` signature: the fp16 port's `void*` replacement line
     landed WITHOUT deleting the old `float*` line (lost-deletion pick artifact). Header declares `void*`;
     removed the stale line.
2. `prefill.cpp` — `fuse_rot` declaration sat inside upstream's NEW terminal-prune guard
     `if (!(prune_all && l==39))` (absent in the pre-0237 base), closing scope before the attention seams
     that read it. Hoisted the pure predicate above the guard; the fallback rotation stays inside (rotate
     only staged q).
3. `prefill.cpp` — the suffix-slice GDN path (new upstream code in the 0237 batch) still did `float*`
     arithmetic on `SessionState::gdn_state` (void* since the fp16 port). Applied the port's established
     pattern: `core::gdn_row` + `pf_gdn_state32_scratch` expand → float kernels → `gdn_state_compress` back.

## Gates

- Parity ctest (build-main1223, house flags + q4_lite + WINDOW_MAX_T=16, TESTS=ON):
  PASS kv_turbo_parity, qsa_prompt_attn_parity, rope_parity, gdn_state16_parity, draft_policy_test (aimd unit checks).
  SKIP tq_cpu_parity ×2 (CPU-feature gate).
  FAIL qsa_merge_daily_parity_default/daily + cvec_parity — **VANILLA CONTROL EXONERATES THE FORK**:
  a fresh worktree at origin/main (zero fork commits), same flags/geometry, fails all three with
  byte-identical signatures (int8 237/294 cases differ, 14173368 nonzero; cvec pending-write max |err| 6.21).
  Receipts: parity-ctest.log, vanilla-control-ctest.log. Upstream regression introduced somewhere after
  v0.2.28 (the 12/07 gate passed qsa_merge_daily ×2 on the old fork); cvec was not in that gate.
  WATCH: house runs --kv int8; the merge discrepancy is production-entry vs reference-merge, not a
  correctness proof either way — investigate before adopting the new engine as house.
- Serve layer (merged server.py): 80/80 unittest (test_slots, test_security, test_session_save_retry),
  7/7 node web tests.
- Arm A — NEW server.py + ARCHIVED 0.1.80 engine (the house-restore combo), port 8091:
  boot 28 s, PLE locked, expert cache 10240 slots / 16.25 GiB (= house fill), text tg 207→257,
  vision reads the swap-probe fixture ("STRATA SWAP"), drafter restored after the image turn,
  FORGET → {"status":"forgot"}. Receipts: t1223a.log, probe-arm-a.json.
- Arm B — NEW engine 0.1.92 (build-main1223/strata) + new server.py, port 8091:
  boot 24 s, PLE locked, 10240 slots / 16.25 GiB, text tg 261/259 (serve-side 285.6/281.4),
  vision + drafter-restore + FORGET clean. Draft acceptance 55%/54% (dflash2 arm's live class).
  Receipts: t1223b.log, probe-arm-b.json.
- House restored AS-WAS afterward (archived 0.1.80 exe + kvr32k config, model_name unchanged);
  the new engine is staged at ~/Strata-data/binaries/ for a later adoption decision (needs the int8
  merge question answered + an A/B first).

## Push state

NOT pushed. The 12/21 blocker stands: docs/bench-results/2026-11-19-hyperqwen-ports-iq4xs/real_prompts.json
contains Jacob's personal chat messages and ProTekk/Strata is public (the file is already on the fork's
hyperqwen-ports / tq/0228 / tq/0226 branches). Scrub-vs-push is Jacob's call.

## Rollback

- backup/mmproj-pre-1223 = d8176b961 (the 0237 tip); backup/mmproj-pre-0237 = e887078e3 (pre-0237).
- House engine binary unchanged (archived strata-0180-mmproj-gpu-swap-872838881); config untouched.
- New binary archived: ~/Strata-data/binaries/strata-0192-main-1223-37f8d24b9/strata (code sha; tip f25b7d03b adds receipts only).
