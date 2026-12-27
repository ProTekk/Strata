# Incremental parks — design (feat/hkv-sessions, phase 2)

Goal: stop rewriting the whole conversation snapshot on every park. Append only the new
tokens' K/V (+ the small updated running state/checkpoint) so a deep chat's park cost scales
with the *delta*, not the whole context. Today a 460K park is a 6–8 GiB whole-file copy
(~4.7–5.0 s on the critical path).

## What exists to reuse (do not reinvent)

- `conversation_kv_save(..., unchanged_tokens, reused_bytes)` already retains the leading KV
  from a restored image and copies only new cells from the device. `ConversationKvReuse`
  carries the retained buffers + `captured_tokens`/`unchanged_tokens` + the source ids.
- `conversation_snapshot_sources(meta, sources, ...)` + `session_file_write(path, meta,
  sources, ...)` stream KV device→disk with NO host capture (the SAVE verb uses this,
  generate.cpp ~27224). `SessionKvSource.read(part, offset, dst, n)` reads a layer's k/v/
  k_scale/v_scale/pooled straight from where it lives.
- The durability fix (drop-deferral, adopted) keeps the old SSD snapshot on a failed park.

## Why a format change is unavoidable for true append

The v1 file is one payload-hashed blob rewritten atomically (temp→flush→rename→dirflush).
KV is per-layer, cells-first; growing it inserts bytes mid-file, not at the end. So append
needs a new on-disk shape. Two candidate designs:

### Design A — base + delta sidecar (recommended)
- `conv-N.session` stays a v1 BASE (running state + deepest checkpoint + KV up to base_tokens).
- `conv-N.delta` is an append-only log of records: each record = {identity, base_tokens→new_tokens,
  per-layer KV delta segments (cells [base_tokens, new_tokens)), updated running state, new
  deepest checkpoint, payload hash}. A park appends ONE record (the delta since the last record).
- Restore: read base, then apply delta records in order (KV cells append; running state/checkpoint
  take the latest). `conversation_kv_restore_prefix`/cells-first layout makes KV append natural.
- Compaction: when delta records exceed a threshold (count or bytes), merge into a fresh base
  (whole write, amortized) and truncate the delta. Bounds restore cost.
- Identity: each delta record carries the same SessionFileIdentity; a mismatch refuses the chain.
- Superseded/branch: a delta only extends a matching prefix; a rewritten tail (reply_branch) forces
  a new base (the old chain is superseded). Reuse the existing superseded_by logic.

### Design B — per-layer KV sidecar files
- Main file = running state + checkpoint + per-layer KV offsets (small, rewritten each park).
- `conv-N.kv<L>` per layer, append-only cells. Park appends new cells to each layer file.
- More files (fd pressure: layers × conversations), but each append is a pure end-append.
- Rejected vs A: more fds, more rename/atomicity surface, harder compaction.

## Phased plan (flag-gated: --conversation-spill-incremental / STRATA_PARK_INCREMENTAL, default OFF)

Phase 1 — streaming disk_only spill (foundation, no format change):
  Wire conversation_snapshot_sources + session_file_write(meta, sources) into the disk_only
  spill path so oversized/RAM-short parks write KV device→disk WITHOUT host capture. Fixes the
  durability ROOT cause (deep snapshots spill even when RAM can't hold a capture) and cuts the
  host-alloc/copy cost. Entry tracking uses meta + summed source sizes. Format stays v1.
  Verify: park RAM footprint drops, restore bit-perfect (KL 0), restart resume, RAM-pressure case
  now spills instead of skipping.

Phase 2 — delta sidecar format (Design A):
  - delta record write (capture only new cells via unchanged_tokens; stream via sources).
  - delta read + apply on restore (base + records → full state).
  - spill logic: track base_tokens per conversation; extend (append record) vs new base.
  - compaction (merge records → base, truncate).
  - identity/limits/read-order for the chain; fail-closed on any mismatch.
  Verify: park cost scales with delta (measure ms vs whole), restore KL 0 + needles at depth,
  restart resume across a compaction boundary, branch/reply-replaced forces new base, the
  RAM-pressure case, layer-split + checkpoint-chain parity (ctest conversation_spill + snapshot).

Phase 3 — adoption gate: matched A/B park-cost + deep tg + KL panel + live traffic, then adopt.

## Risks / invariants to hold
- Restore must reconstruct EXACTLY (KL 0 vs whole-snapshot restore) — the oracle, not byte-hash
  (prefill chunk-boundary rounding can differ; KV bytes must match).
- Atomicity: a torn delta record must not corrupt the base; fail-closed read refuses a partial
  trailing record (the base + complete records still restore).
- Identity per record; cross-mode/quant chains refused.
- Compaction must be crash-safe (write new base atomically, then truncate delta).
- Layer splits / draft layer / checkpoint chain: delta carries the same carve; reuse the
  split/merge helpers, don't bypass them.

## Test matrix
- unit: delta write/read/apply round-trip; compaction; torn-record refusal; identity mismatch.
- ctest: conversation_spill_test, snapshot tests, layer-split parity.
- live: park-cost ms (whole vs incremental) at 100K/300K/600K; restore KL 0 + needles 5/50/95%;
  restart resume across compaction; RAM-pressure spill; branch forces new base.
```