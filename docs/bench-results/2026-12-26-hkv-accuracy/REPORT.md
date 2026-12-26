# HKV persist — accuracy / quality verdict (2026-12-26)

**VERDICT: PASS. Restoring a parked conversation from SSD is lossless — warm vs restored is
bit-identical (KL 0.0, 100% greedy-token agreement, zero logprob delta) at 8K and 120K.
No quality or accuracy cost. No implementation fix needed.**

## Method

Warm-vs-restored on the house pack (qwen4-ud-iq4xs-hui, int8 KV, engine 0.1.92
strata-0192-main-1223-37f8d24b9), test port 8091, isolated spill dir
`~/Strata-data/conversation-spill-acctest`. To isolate the KV-restore effect, routing is pinned
deterministic (`STRATA_ROUTE_RESIDENT=0`, `STRATA_LOOKUP_RAMP=0`, `--adapt-swaps 0 --adapt-every 0`,
`--pcie-frac 0`, uniform `--expert-cache 4000`) so warm and restored runs differ ONLY in whether
state was recomputed or restored. Conversation cache + `--conversation-spill-persist` ON (the
feature under test). Each test: warm turn → idle spill → engine restart → restored turn.

Harness v2 safeguards (after a v1 bug, below): clear spill dir per test; verify the snapshot's
live token count from its `.meta` (SPM1, offset 29); ASSERT the restored turn actually reused
prefix (`reused>0` → `VALID_RESUME`), so a cold re-prefill can't silently pass as a restore.

## Results

| Test | Depth | Resume | Fidelity / accuracy |
|---|---|---|---|
| Greedy + top-20 KL | 8K | 1.14 s, 10,095 reused, VALID | **100% token agreement, mean KL 0.0, max KL 0.0, logprob Δ 0.0** (96 pos) |
| Greedy + top-20 KL | 120K | 2.84 s vs 24.2 s cold, 144,083 reused, VALID | **100% token agreement, mean KL 0.0, max KL 0.0, logprob Δ 0.0** (123 pos) |
| Needle recall | 300K | BRAVO 10.8 s (327K reused, VALID), CHARLIE 0.3 s | **3/3 secrets found** after restore (ALPHA warm, BRAVO+CHARLIE restored); snapshot 4.5 GiB |
| Long-gen coherence | 60K | 8.74 s, 72,010 reused, VALID | 1174 tokens, finish=stop, **zlib ratio 0.418** (healthy prose, not degenerate), **0 repeated lines**, draft acceptance **54.4%** (613/1126) |
| Reasoning-strip | 3K | adopted 180 MiB; follow-up cold-prefilled (0 reused, 0.9 s) | **correctness preserved** (codename BLUEHERON + deadline March 14 both correct); see nuance below |

Snapshot sizes scale correctly with depth (meta-verified): 8K→241 MiB/10,196 tok; 120K→2.0 GiB/144,211;
300K→4.5 GiB/359,710; 60K→1.08 GiB/73,188.

## Interpretation

- **Zero distribution shift on restore.** KL 0.0 and zero logprob delta mean the restored KV +
  recurrent (GDN) state reproduce the warm state exactly — the snapshot is a faithful copy of the
  whole model state (GDN running state + QSA KV + draft KV + checkpoints), not an approximation.
  This is the key difference from HKV's decode-time pruning, which IS lossy.
- **Retrieval intact at depth** (300K needles across a restart) and **long generation stays
  coherent** with healthy draft acceptance (the drafter agrees with the trunk → restored state
  consistent; drift would collapse acceptance).
- **No accuracy concern found.** The feature is safe to keep live.

## Harness bug found & fixed (test-side, not strata)

v1 `wait_spill` returned the first snapshot >1 MiB it found — a STALE 8K file — so the 120K/300K/60K
"restored" turns were actually cold re-prefills (24 s / 66 s walls), making those comparisons
cold-vs-cold (invalid). v2 clears the spill dir per test, matches the snapshot's meta token count
to the conversation, and asserts `reused>0`. The v1 8K result was genuine and already bit-perfect.

## Notes / by-design behaviors (not bugs)

- **Reasoning-strip nuance (the one watch-item):** a *single-turn* thinking-mode conversation
  parked after one turn carries only its live checkpoint (which includes the reasoning tokens).
  A client follow-up that strips `reasoning_content` (the normal Hermes/OWU pattern) diverges from
  that live state and has no user-turn-boundary checkpoint to match, so after a restart it
  cold-prefills (0 reused) instead of resuming. **Correctness is preserved** (the facts live in the
  user prompt, re-prefilled correctly). **Multi-turn thinking chats reuse normally** — the live
  581K house resume hit 99.99% reuse with 6 checkpoints. Possible future improvement: capture a
  user-turn-boundary checkpoint so single-turn stripped-reasoning follow-ups also resume. No
  accuracy cost; a minor first-follow-up latency edge after restart on single-turn thinking chats.
- Conversations below the spill-worth threshold are NOT spilled: the cost rule
  (`SpillCost.worth`) skips a park when re-reading the prompt is cheaper than the SSD round trip
  (a 49-token chat). The reasoning-strip test was padded to ~3K tokens to clear this threshold.
- First persist boot cleans old PID-keyed folders (one-time park loss at adoption).
- Identity fingerprint (model files + kv mode + config switches) rejects cross-mode resume.

Receipts: `receipts.jsonl` (v2 + rs2), `engine.log`, `cfg.json`/`run.sh`,
`tools_hkv/accuracy_battery.py` (v2) + `reasonstrip_redo.py`. Branch `feat/hkv-sessions`.

## Durability issue found (separate from accuracy — robustness under RAM pressure)

While restoring the house after the battery, the live 581K chat adopted **0** (its SSD snapshot
was gone). Log root cause:
1. A new turn extended the chat (581673→582725); the serve loop's premature
   `spill.drop_superseded()` (generate.cpp ~19072) deleted the old SSD snapshot at the START of
   the park attempt.
2. The replacement park hit `skip parking (physical RAM admission; need 7034 MiB + 2560 floor,
   7285 available)`. Even the SSD fallback (line ~19268, 512 MiB floor) needs the snapshot
   CAPTURED INTO HOST RAM first: 7034 + 512 = 7546 > 7285 available → can't capture → skip.
3. Old SSD snapshot already deleted, new one never written → SSD empty → restart adopts 0.

**Minimal fix (proposed, not yet applied):** remove the premature serve-loop
`spill.drop_superseded()`; `ConversationSpill::put()` already drops superseded entries AFTER a
successful write. Then a failed park leaves the old SSD snapshot intact → restart resumes from
it (stale by the delta, re-prefills only the new tokens) instead of losing the conversation.
Deeper fix (larger): streaming snapshot capture so deep snapshots spill even when RAM can't hold
the whole image. The house pins ~44 GiB experts + 20 GiB PLE, leaving ~7 GiB — a 7 GiB snapshot
is right at the capture limit, so this edge is reachable in normal house use.