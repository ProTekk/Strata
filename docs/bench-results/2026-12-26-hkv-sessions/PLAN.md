# HKV → strata session layer: plan & findings (2026-12-26)

Branch: `feat/hkv-sessions` (worktree ~/strata-hkv), base = house tip `mmproj-gpu-swap` 2432dcec8
(engine 0.1.92, main-1223 rebase, binary strata-0192-main-1223-37f8d24b9).

## What HKV (github.com/ashhart/HKV) offers vs what strata already has

Deep dive of HKV v0.2.0 (cloned ~/HKV, 36 tests pass on Linux, 610K bench reproduced,
CUDA smoke-tested on the 3090). Its three portable ideas, mapped onto strata:

| HKV mechanism | strata status |
|---|---|
| Persistent cold sessions surviving process restart (meta.json + block files, ~17 ms open) | **ALREADY BUILT**: `--conversation-spill-persist` (upstream #6538 via 0f1738e61, extended 642d27b6a). Stable `fp-<model fingerprint>` folder, `.meta` index adoption at boot, idle writes (`--conversation-spill-idle-s`, default 20 s), graceful-stop flush, peer sharing. **House config does not enable it** → PID-keyed default → restart orphans every park (50–80 s cold re-prefill at 200–350K). |
| Oversized snapshots spill to disk instead of dropping | **ALREADY BUILT** on the persist path: `disk_only` / `spill_direct` — "snapshot N MiB exceeds the RAM budget; writing it to the SSD tier". Without persist the same snapshot is DROPPED ("skip parking ... exceeds available budget" — the ~6 GiB house failure). |
| O(1) VRAM KV via NVMe cold tier + DC-Box block pruning | strata already has O(1)-VRAM KV (`--kv-resident` hot ring → pinned RAM, kv_auto_spill planner) and Qwen4's QSAIndexer does the semantic block selection HKV's qwen4_hkv.py leans on. Full 1M KV ≈ 5.16 GiB pinned RAM — trivial on this 61 GiB box. An NVMe KV tier would save RAM strata doesn't need; DC-Box adds nothing over the trained indexer. **Not worth porting.** |

Identity safety (verified in source, generate.cpp session_identity): model fingerprint hashes
every pack/shard/PLE/MTP input file; config fingerprint covers engine version, backend, **kv mode**,
kv-resident, max-context, rope, cvec digest and ~24 native switches. Mismatched entries are deleted
at adoption → cross-quant / cross-KV-mode resume cannot corrupt (the SWAP-KV.md hazard is gated).

## Conclusion

The valuable 80/20 of the "HKV port" is **enable + verify the existing persistent spill**, not new
engine code. This battery verifies it end-to-end on the house pack and receipts the result; any gap
found gets fixed on this branch. Phase-2 candidates (only if Jacob asks): incremental block-append
parks (HKV-style, avoids the 6–8 GB whole-snapshot copy), selective page-in restore.

## Test battery (GPU free, house down, agent on OpenRouter — binary rule satisfied)

Test port 8091, test spill dir ~/Strata-data/conversation-spill-hkvtest (never the house dir),
house binary as-is (no rebuild needed for phase 1).

- **Arm A — adoption candidate**: house config + `--conversation-spill-persist`
  + `--conversation-spill-dir <test>` + `--conversation-spill-idle-s 10`.
  1. boot → warm-up → ~120K-token needle conversation (distinct topic, planted code).
  2. idle ≥10 s → verify fp- folder + conv-N.session + .meta written (idle persist of live conv).
  3. stop → GPU gate → reboot same config → verify adoption log line.
  4. follow-up turn (same prefix + new question) → expect `prompt N = R reused + S read` with
     R ≈ N (full prefix reuse from the adopted entry), TTFT seconds not 50–80 s; needle answer correct.
- **Arm B — oversized path**: same + `--conversation-cache-mib 1024` → ~120K snapshot (>1 GiB)
  must take the `disk_only` direct-to-SSD path (log: "exceeds the RAM budget; writing it to the
  SSD tier"), then restart-resume as in A.
- **Arm C — identity gate**: same spill dir, `--kv turbo4` (different config fingerprint) →
  adoption must reject/delete the int8 entries (0 adopted), no cross-mode resume.
- Receipts: JSONL per step (boot_s, ttft_s, prompt_n, reused, read, spill files/bytes, log excerpts)
  + REPORT.md verdict. House restored as-was after the window closes (house.sh up).

## Out of scope (deliberately)

- NVMe KV cold tier / DC-Box decode paging (no house benefit; QSA already selects).
- Whole-snapshot → incremental park rewrite (phase 2, needs session-format work + Jacob's go).
- House config adoption itself: Jacob's call after receipts (config edit + restart).