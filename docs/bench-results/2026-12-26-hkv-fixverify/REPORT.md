# Durability fix — verified (2026-12-26)

**Fix:** removed the premature serve-loop `spill.drop_superseded()` in
`engine/src/program/generate.cpp` (~19068). The old SSD snapshot is no longer deleted at the
START of a park attempt; `ConversationSpill::put()` drops superseded entries AFTER a successful
write (every spill path goes through it), and the idle writer / LRU clean the rest. A failed park
now keeps the old SSD snapshot, so a restart resumes stale-by-delta instead of losing the chat.

**Binary:** `build-fix/strata` (q4_lite, CUDA 86, native experts, tests ON; house flags).

## Verification (tools_hkv/fix_verify.py, port 8092, isolated spill dir)

Part A — happy path:
- Premature `dropped superseded snapshot` SSD-delete log line: **count 0** (gone).
- Restart adopted the snapshot: **1 conversation, 996 MiB**.

Part B — the bug case (RAM-ballast to ~5.5 GiB free, min-free-mib 100000 so RAM parking refuses
and parks take the SSD fallback; ballast makes the big capture fail):
- turn 1: 55K chat spilled to SSD, **conv-1.session 811 MiB**.
- turn 2: extended to ~995K tokens; replacement park **refused**:
  `skip parking (physical RAM admission; need 11697 MiB plus 100000 MiB floor, 4833 MiB available)`.
- **`B_OLD_SNAPSHOT_SURVIVED: true`** — conv-1.session (811 MiB) still on SSD after the refusal.
- Restart **adopted it: 1 conversation, 811 MiB** (the bug gave 0 adopted / empty SSD).
- Ballast stayed alive (no oomd kill); refusal genuine.

Unit: `conversation_spill_test` **Passed** (spill class intact).

Note: the A/B resume turns show `reused: 0` because the test re-sent a prompt SHORTER than the
parked live state (no checkpoint matches a shorter request) — a test-shape artifact, not a
regression. The accuracy battery proved identical-request resume is bit-perfect (KL 0.0).

## Status

Fix committed on `feat/hkv-sessions`, verified. NOT yet adopted to the live house (house restored
on the release binary + persist config). Adoption = swap the house exe to a release build of this
branch + restart; Jacob's go.