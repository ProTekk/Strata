# Incremental parks — Phase 1 verified (streaming disk_only spill)

Flag: `STRATA_PARK_STREAM_DISK=1` (default OFF). On-disk format unchanged (v1). Single-stage only;
layer split or any streaming failure falls back to the capture path. House unaffected until adopted.

## Change
- `ConversationSpill::put_streaming(meta, sources, ...)` — mirrors put(), writes via the streaming
  `session_file_write(meta, sources)` overload; budget = meta + summed KV part sizes.
- generate.cpp: `park_stream_disk_env()`; for a `disk_only` park with the flag on, the RAM gate
  admits the small streaming peak (`session_save_peak_bytes`: state + deepest checkpoint + 16 MiB
  buffer) instead of the full KV capture estimate, and the park streams K/V device->disk via
  `conversation_snapshot_sources` + `put_streaming` (no host capture). Both the main admit lambda
  and the SSD-fallback gate use the streaming peak for disk_only (the first revision missed the
  idle-write case where disk_only is true from the start — fixed).

## Verification (build-fix/strata, tools_hkv/fix_verify_p1.py, port 8093, isolated spill dir)

Part A — streaming + restore:
- 330,465-token chat: **`streamed ... to the SSD tier in 1136.7 ms (no host capture; peak 210 MiB)`**
  — vs a ~3.8 GiB full host capture. Snapshot 3860 MiB.
- Restart adopted it (1 conv, 3860 MiB); restored output **identical** (same_text true).
  (resume `reused:0` is the test sending a prompt shorter than the parked live state — the
  checkpoint-alignment artifact; identical-request resume is bit-perfect per the accuracy battery.)

Part B — RAM-pressure root cause (ballast to ~5 GiB free, min-free-mib 100000):
- 55K chat streams (315 ms, peak 206 MiB).
- Extended to ~994,821 tokens: the per-turn RAM-park attempt skips (huge floor), but the idle
  write **streams the 11.1 GiB snapshot to SSD** (`conv-2.session`, 11367 MiB) — small peak admits
  where a full capture could not.
- Restart **adopted 1 conv, 11367 MiB**. `ROOT_CAUSE_FIXED: true`. Before the fix this skipped and
  the SSD was left empty (the durability bug's root cause).

## Status
Phase 1 committed on feat/hkv-sessions, verified, flag default OFF. NOT adopted to the live house
(house runs the durability-fix binary strata-0192-hkvfix-0f9fcd9d2). Phase 2 (base+delta append
format) and Phase 3 (adoption gate: park-cost A/B + KL + needles + live traffic) remain.