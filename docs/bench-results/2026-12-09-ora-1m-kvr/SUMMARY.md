# Ora 3.5bpw 1M-context benchmark + promoted/cyber comparison (2026-12-09)

Engine: build-aimd16/strata (aimd-lookup port + v6 mixed-expert WIP + verify up_type fix).
All arms: kv int8, max-context 1048576, spec 4, lookup-max-t 16, STRATA_LOOKUP_RAMP=1, house knobs.
Sustained TG = 360-token generation (prose = Raft explanation; code = LRU-cache implementation).
PP = cold prompt read tok/s. TG = decode tok/s. 1 round per arm (kvr sweep had a partial 2nd).
Receipts: receipts-*.jsonl in this dir. Harness: tools_aimd/ora_1m_kvr_bench.py,
ora_promoted_bench.py, ora_cyber_code_bench.py.

## Arms / expert residency (24 GiB 3090)
- un-promoted Ora (v6 native mixed IQ2_XS/IQ2_S/IQ3_XXS): experts 11.28 GiB -> **10240/10240 on-card (all)**.
- promoted Ora (19 mixed layers gate/up->Q8_0, v3 uniform): experts 18.0 GiB -> 7884/10240 (77%).
- cyber Q4_K_M (uniform): experts 16.9 GiB -> 7883/10240 (77%).

## PP (tok/s), kvr256k
| depth | un-prom Ora | promoted Ora | cyber |
|---|---|---|---|
| 131072 | 5027 | 5099 | ~5000 |
| 524288 | 3667 | 3667 | 3157 |
| 983040 (~1M) | 2136 | 2141 | 1959 |

PP@1M ~2140 tok/s (~7.7 min full prompt). un-prom == promoted (prefill dequant path reads experts
regardless of residency); cyber ~9% slower @1M.

## Sustained prose TG (tok/s), kvr256k
| depth | un-prom Ora | promoted Ora | cyber |
|---|---|---|---|
| 131072 | **189.8** | 172.9 | 160.6 |
| 262144 | **186.3** | 174.9 | 158.7 |
| 524288 | **157.6** | 144.8 | 148.0 |

## Sustained CODE TG (tok/s), kvr256k
| depth | un-prom Ora | promoted Ora | cyber |
|---|---|---|---|
| 131072 | **238.8** | 223.5 | 217.0 |
| 262144 | **226.5** | 218.8 | 204.5 |
| 524288 | **206.0** | 194.8 | 192.5 |

Code TG > prose TG for every arm (MTP drafts accept code better). KV-hit 92-96% at depth (kvr256k).

## kv-resident A/B (un-promoted Ora, sustained prose TG)
| depth | kvr16384 | kvr262144 | delta |
|---|---|---|---|
| 131072 | 180.7 (hit 92.1%) | 183.9 (hit 96.0%) | +1.8% |
| 262144 | 169.7 (hit 91.7%) | 170.3 (hit 96.4%) | +0.4% |
| 524288 | 156.6 (hit 88.7%) | 158.2 (hit 93.5%) | +1.0% |

kvr262144 = trained-256K KV in VRAM, rest streams from pinned RAM (full 1M KV = 10.31 GiB RAM).
Costs ~2.4 GiB VRAM, keeps all 10240 experts, ~3 GiB free, verify graphs fine. Modest +1-2% TG /
+4-5pp KV-hit. Short (16-64 token) probes show NO kvr effect — only sustained decode exercises it.

## Verdict
- **Un-promoted (native mixed) Ora is the fastest arm**: +10-18% prose TG and +7-11% code TG vs
  promoted/cyber at depth, because all 10240 small IQ experts fit on-card (no expert streaming).
  Promoting gate/up to Q8_0 inflates experts 11.3->18 GiB, drops 23% off-card, and costs TG.
- The v6 mixed-expert WIP is correct (verify up_type fix) and NOT a speed bottleneck: at n_embd 2048
  the IQ types give 64 dots/row (!= the 80 the sub16 fast-path needs), so uniform AND mixed layers
  both use the full-warp loop — mixed kernel cost == uniform. No kernel optimization needed.
- kvr262144 is a small safe win; adopted in strata-qwen4-ora-3p5.json (backup .bak-kvr16384).
- Needle recall True at 256K/512K/~1M (correctness at depth verified).

## Caveats
- 1 round per arm; TG variance ~±5% between runs (warm-cache state). Deltas >10% are solid;
  the ~1-2% kvr delta is near noise but consistent in KV-hit (+4-5pp).
- Synthetic filler probes; live agent acceptance may differ (skill: synthetic understate live).
- longtg524288 cases were suffix-resumes of the pp524288 prefix (conversation cache); TG (decode)
  still valid, PP there is not a cold read.
