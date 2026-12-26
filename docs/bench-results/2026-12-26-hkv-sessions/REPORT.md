# HKV session layer on strata — verification verdict (2026-12-26)

**VERDICT: PASS on all three arms. The HKV-style restart-surviving session layer needs NO new
engine code — `--conversation-spill-persist` (already in the house engine 0.1.92) delivers it.
Adoption = one config line, Jacob's go.**

Setup: branch `feat/hkv-sessions` (base house tip 2432dcec8), house binary
`strata-0192-main-1223-37f8d24b9` as-is, test port 8091, isolated spill dir
`~/Strata-data/conversation-spill-hkvtest`, house pack qwen4-ud-iq4xs-hui (int8 KV,
kv-resident 32768, dflash2, 1M ctx). Battery: `tools_hkv/persist_battery.py`,
34 receipt records, zero exceptions. GPU free / house down / agent on OpenRouter
(binary rule satisfied).

## Arm A — adoption candidate (house config + persist + idle-s 10)

| step | result |
|---|---|
| turn 1, 134,887-tok needle conversation | cold prefill 20.9 s (6,467 tok/s), needle `7391-DELTA` correct |
| park | `spilled 134908 tokens to the SSD tier (direct) in 563.4 ms` + idle write 702 ms → fp-6ba312fa1797212c, 1,904 MiB |
| engine restart | boot 30 s; log: **`1 conversation adopted from the last run, 1904 MiB`** |
| turn 2 (same prefix + new question) | **wall 1.46 s**; SSD read-back 1,155 ms; checkpoint restore 65.5 ms; **`prompt 134917 = 134883 reused + 34 read`** (99.97% reuse); needle correct |

**The 50–80 s orphan re-prefill after a restart becomes ~1.5 s.** ~35–50× faster, KV intact.

## Arm B — oversized snapshot (RAM budget forced to 1024 MiB)

Direct-to-SSD path fired as designed (`spilled ... (direct) in 535.2 ms`, 1,906 MiB entry >
1 GiB RAM budget). Restart adopted 2 conversations (3,808 MiB); turn 2 wall **1.69 s**,
`134928 = 134894 reused + 34 read`, needle correct. **The "skip parking (snapshot exceeds
available budget)" drop is replaced by a disk write on the persist path.**

## Arm C — identity gate (turbo4 boot against int8 entries)

Boot log: **`0 conversations adopted from the last run, 0 MiB`**; spill folder went
4 files / 3,812 MiB → **0 files** (mismatched-identity entries deleted at adoption, per
`adopt_locked`). The turbo4 request ran fresh (`0 reused + 34911 read`), needle correct.
Cross-KV-mode / cross-quant resume cannot corrupt: the config fingerprint covers kv mode,
kv-resident, max-context, rope, cvec, engine version and the native-switch stack; the model
fingerprint covers every pack/shard/PLE/MTP file.

## Caveats / notes

- Arm C booted with reduced expert RAM residency (29.5 GiB available at that point in the
  battery → 7.91 GiB pinned complement instead of 44): consecutive-boot page-cache artifact,
  no bearing on the spill/identity conclusions (KV restore is independent of expert residency).
- First persist boot cleans the old PID-keyed folders (`clean_dead`): currently-parked house
  conversations are lost ONCE at adoption (they are already orphaned on every restart today).
- Idle writes persist the live conversation every `--conversation-spill-idle-s` (default 20 s)
  while idle — small background SSD traffic; graceful stop flushes the rest.
- Spill budget default min(32 GiB, 25% free disk) — 1.3 TiB free here → 32 GiB cap, ~16 deep
  sessions of 1.9 GiB each. LRU eviction + superseded-prefix replacement already handled.
- Restore reads the WHOLE entry back (1.15 s at 135K) then prefix-matches — selective page-in
  (HKV's DC-Box trick) is unnecessary at these sizes; strata's QSA indexer already selects
  blocks during decode, and full 1M KV ≈ 5.16 GiB pinned RAM is trivial on this box.

## Adoption proposal (Jacob's go required; not applied)

In `strata-qwen4-ud-iq4xs-hui-kvr32k.json` args, add:

```
"--conversation-spill-persist"
```

(optional: `"--conversation-spill-idle-s", "20"` is the default; no other change).
No rebuild, no model_name change, no gateway impact. Rollback = remove the line + restart.
Effect: parks survive restarts (≈1.5 s resume at 135K vs 50–80 s re-prefill), oversized
snapshots go to SSD instead of dropping, identity gate keeps quant/KV-mode swaps safe.

## Out of scope (deliberately, see PLAN.md)

HKV's NVMe cold-KV decode tier + DC-Box pruning (no house benefit over kv-resident + QSA);
incremental block-append parks (phase-2 candidate: avoids the whole-snapshot copy, needs
session-format work); house adoption itself.