# Two-slot concurrency test, huihui IQ3_S (2026-11-19)

Single 3090, engine 0.1.62+TQ, house iq3 config + "parallel": 2. Two boots:
with --batch-mtp (per-slot MTP proposals) and without. Per boot: solo 8K
baseline, concurrent 2x8K, mixed 46K+4K. A clean symmetric 2x8K re-run
(bmtp-clean) replaced the first dup8K (its stream 0 resumed the solo
conversation's cached prefix and stopped early — contaminated).
Harness: slot_test.py; raw: slots.jsonl.

## Cost of 2 slots (boot lines)

- Slot sessions: 1.51 GiB VRAM + 1.55 GiB pinned RAM EACH.
- --batch-mtp: 2 slot drafters, 35 MiB private state each (share solo weights).
- Expert cache: 8736 (single) -> **7210 (bmtp) / 7254 (nobmtp): -17.5%**.
- Boot WARNING: host RAM tight (46.8 GiB loads + 2x1.55 slot K/V on 61 GiB).
- bmtp resident expert RAM 38.23 GiB vs nobmtp 42.72 (slot K/V priority).

## Speed (tok/s; solo = one request on the batch-enabled engine)

| case | bmtp | nobmtp |
|------|------|--------|
| solo 8K | 90.4 (acc 31/39) | 90.9 (acc 31/43) |
| dup 8K clean, stream A | 52.9 (drafts 11, 5 acc) | - |
| dup 8K clean, stream B | 9.3 (**drafts 0**) | - |
| dup 8K clean, AGGREGATE | **62.2** (wall 8.0 s) | 62.1 (contaminated run) |
| mixed 46K stream | 84.0 (acc 15/22) | 17.7 (acc 12/18) |
| mixed 4K stream | 8.2 (drafts 0) | 4.5 (drafts 0) |
| mixed AGGREGATE | **92.2** (wall 20.3 s) | **22.2** (wall 22.7 s) |

Isolation: every stream's answer referenced its OWN topic (own_topic=True
on all); no cross-contamination, no crashes, all requests completed.

## Findings

1. Two concurrent prompts WORK, answers isolated. Solo speed unchanged by
   batch enablement (90.4/90.9), as upstream docs claim.
2. --batch-mtp is mandatory with spec: mixed aggregate 92.2 vs 22.2 without
   it (batch windows carry no proposals otherwise, and slot conversations
   cannot park draft K/V: "slot 0 not parked before its overwrite").
3. Concurrency is ASYMMETRIC: one slot speculates (drafts > 0), the other
   decodes at window rate with ZERO drafts (9.3 / 8.2 t/s), even with
   --batch-mtp and both slot drafters allocated. The short stream's latency
   suffers badly (a 3-second solo answer takes ~20 s riding along).
4. Aggregate throughput does NOT beat solo for two equal jobs: 62 vs 90
   (-31%). Batch windows slow down (two conversations' expert sets thrash
   the 17.5%-smaller cache: hit 67-77% concurrent vs 92%+ solo) and only one
   slot speculates. Two 256-token jobs: sequential FIFO ~5.7 s wall vs
   concurrent 8.0 s — FIFO finishes BOTH sooner.
5. Mixed long+short: aggregate ~ solo (92 vs 90) — the short stream rides
   nearly free on throughput, but at 8 t/s latency.

## Verdict

Confirms the 11/10 decision (fact #737) to run single-slot FIFO as the house
standard, now on IQ3_S: 2 slots costs 17.5% of the expert cache and 3.1 GiB
of pinned RAM, slows equal concurrent jobs below sequential, and starves the
non-speculating slot's latency. Worth it only for regularly co-equal streams
that value not waiting over finishing sooner — not this house's pattern.
House serve restored single-slot (8736 experts) after the test.
