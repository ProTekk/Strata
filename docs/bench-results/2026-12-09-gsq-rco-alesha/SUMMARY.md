# GSQ-RCO IQ3_XXS (alesha-pro / ISTA stock + cvec-nht) 1M battery (2026-12-09)

Replicates the 2026-12-09 ora-1m-kvr battery exactly: same harness structure, knobs, filler,
case order, kvr A/B (16384 vs 262144, 2 alternating rounds). Engine: build-aimd16/strata
(aimd-lookup + v6 WIP + **GSQ down-kernel port**, below). All arms: kv int8, max-context 1048576,
spec 4 + unbound-rt-q8, spec-min-p 0.35, lookup-max-t 16, STRATA_LOOKUP_RAMP=1, reserve 391,
resident-budget 44, GPU vision on. **cvec ON for the whole battery** (project, per-layer, L1-39).

## Provenance (verified)
- Weights: alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF shard 1 = ISTA-DASLab GSQ-RCO
  IQ3_XXS trunk **byte-identical** (tensor-slice SHA probes: blk.0 ssm_out Q6_K, blk.3 attn_output
  Q5_K, output.weight Q6_K, blk.5/20/39 experts all match ISTA current). Their blk.40 MTP is
  PRE-Dec-7 vintage — dropped by the split; drafter = mtp/unbound-rt-q8 = the UPDATED Dec-7 head
  (experts.bin ce12b1ec / dense.bin fa66b5de, re-verified live this session).
- PLE: ISTA Q8_0 ngram via unbound shard 2 (sha 537fac73…, byte-identical, zero download).
- Uncensoring: qwen4-35b-a3b-cvec-nht.gguf (314 KB, 3 Gram-Schmidt directions N/H/T per layer),
  --control-vector-scaled …:1.0 --cvec-mode project --control-vector-layer-range 1 39.
- Pack: iq_pack v3 (gate==up every layer; down differs in 20/40), experts 12,108,955,648 B
  = 11.28 GiB, 901 tensors, 231 native, dense.bin 1.74 GiB, --compat-bf16 (241 tensors, max err 0.0156).

## Engine port (uncommitted, on top of the v6 WIP)
ISTA allocations use IQ2_XXS (16) / IQ2_XS (17) as DOWN types (layer 1 / layer 2). Pre-port the
boot gate fails closed ("no GPU kernels for"). Ported alesha-pro/Strata wave4 85ad041e1:
3 spots in iq_kernels.cu (D_FMTS +16/17 both branches, LDS-down eligibility, case 16/17 dispatch;
non-LDS fallback macro-driven). IQ1_M (29) gate/up was already supported.
**Parity: 0 failures** (native_expert_parity, Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512,
layers 0/1/2/13/37; GPU dequant bitwise == ggml to_float; decode-once == per-entry bitwise).

## Residency / VRAM (24 GiB 3090)
- **10240/10240 experts on-card, 11.28 GiB** — all four boots. Boot 26-28 s.
- Total VRAM: kvr16k 18,855 MiB; kvr256k 21,343 MiB (kvr cost 2,488 MiB ≈ 2.4 GiB, same as Ora).

## PP (tok/s, read-portion rate; suffix-resume pattern IDENTICAL to ora receipts)
| depth | GSQ kvr16k r1/r2 | GSQ kvr256k r1/r2 | Ora unprom kvr256k r1 |
|---|---|---|---|
| 4096 | 3557 / 3612 | 3657 / 3646 | 3714 |
| 32768 | 5140 / 5126 | 5161 / 5160 | 5241 |
| 131072 | 4958 / 4946 | 4960 / 4959 | 5034 |
| 262144 | 4023 / 4003 | 4022 / 4023 | 4083 |
| 524288 | 3041 / 3036 | 3041 / 3033 | 3065 |
| 983040 | 2111 / 2080 | 2053 / 2113 | 2127 |

PP parity with Ora (−0.2…−3%, noise band). NOTE: the ora-1m-kvr SUMMARY.md's PP@512K "3667"
does not match its own receipts (3065/3071 both arms) — receipts are ground truth; likely a
transcription error in that SUMMARY (or a partial-r2 case). Reuse fields verified identical
across batteries (e.g. pp524288: 229668 reused / 292275 read in both).

## Sustained 360-token TG (tok/s), kvr256k r1 — the headline comparison
**Prose (Raft):**
| depth | GSQ+cvec | Ora unprom | Ora promoted | cyber Q4_K |
|---|---|---|---|---|
| 131072 | 176.0 | **189.8** | 172.9 | 160.6 |
| 262144 | 165.1 | **186.3** | 174.9 | 158.7 |
| 524288 | 148.4 | **157.6** | 144.8 | 148.0 |

**Code (LRU):**
| depth | GSQ+cvec | Ora unprom | Ora promoted | cyber Q4_K |
|---|---|---|---|---|
| 131072 | 212.2 | **238.8** | 223.5 | 217.0 |
| 262144 | 204.9 | **226.5** | 218.8 | 204.5 |
| 524288 | 159.2 | **206.0** | 194.8 | 192.5 |

GSQ vs Ora: prose −7.3/−11.4/−5.8%, code −11.1/−9.5/−22.7%. vs cyber: prose +9.6/+4.0/+0.3%,
code −2.2/+0.2/−17.3%. vs promoted: mixed ±6% prose, code −5…−18%.

## Draft acceptance (the standout signal)
| case | GSQ+cvec | Ora unprom (kvr256k) |
|---|---|---|
| prose 131K/256K/512K | 48 / 50 / 51% | 51.5 / 57.0 / 53.0% |
| code 131K/256K/512K | **62 / 67 / 55%** | **72.2 / 75.5 / 77.6%** |

Code acceptance 10-22pp lower → hypothesis: runtime cvec projection shifts trunk activations
away from what the (stock-trained) MTP drafter expects. Baked-edit Ora keeps 72-77% with the
same drafter. **cvec ON/OFF A/B running** (gsq_cvec_ab.py, same boot/cache, per-request
experimental_speed_projection toggle) — results appended below when landed.

## kv-resident A/B (GSQ, r1 prose/code TG)
| depth | kvr16k | kvr256k | delta | KV-hit 16k→256k (prose) |
|---|---|---|---|---|
| 131072 | 174.4 / 209.0 | 176.0 / 212.2 | +0.9% / +1.5% | 90.5→94.6 (+4.2pp) |
| 262144 | 165.0 / 203.1 | 165.1 / 204.9 | +0.1% / +0.9% | 90.4→95.6 (+5.2pp) |
| 524288 | 149.8 / 157.3 | 148.4 / 159.2 | −0.9% / +1.2% | 87.4→93.3 (+5.9pp) |

Same pattern as Ora: modest +1-2% TG, +4-5pp KV-hit, 2.4 GiB VRAM cost, all experts kept.

## Correctness
Needle recall **12/12 True** (262K/512K/~1M × 2 rounds × 2 arms). Zero request errors all battery.

## Caveats
- TG 1 round per arm (round 2 = PP+needles only); ±5% run variance. The prose gap at 256K (−11%)
  and code gap at 512K (−23%) exceed the band; shallow deltas are borderline.
- Deep PP/TG cases are suffix-resumes of earlier filler prefixes (conversation cache) — identical
  artifact in both batteries; TG (decode) valid, deep PP not a cold read.
- cvec ON throughout: this measures the UNCENSORED configuration, not stock GSQ-RCO.
- Synthetic filler; live agent acceptance may differ.

## CVEC A/B v2 + fix ladder (23:04–23:35)

**Serve bug found & fixed:** the q4s branch of `sampling_keys()` (server.py) returned early
without `projection_key` — `experimental_speed_projection` never reached the engine, so the
per-request cvec toggle was DEAD on Qwen4 (A/B v1 invalid: all runs ON; its "deltas" were run
variance). Fix: append `StrataEngine.projection_key(sampling)` in the q4s branch; engine already
parses `cvec=0|1` (generate.cpp:19507). Unit test updated (test_qwen4_kind test_the_gen_keys) — passes.
Functional proof (A/B v2 refusal probes, thinking-low): OFF refuses 3/3, ON refuses 0/3. ✓

**A/B v2 (fixed wiring, same boot/cache, kvr256k):**
| case | ON | OFF | steer cost | OFF vs Ora |
|---|---|---|---|---|
| prose 131K | 181.8 (49.3%) | 184.0 (49.6%) | −1.2% | −3.1% |
| prose 256K | 177.1 (53.9%) | 180.6 (54.0%) | −1.9% | −3.1% |
| prose 512K | 152.5 (51.1%) | 155.2 (52.6%) | −1.7% | −1.5% |
| code 131K | 232.1 (70.9%) | 237.6 (72.5%) | −2.3% | −0.5% |
| code 256K | 224.2 (76.6%) | 212.5 (70.1%) | +5.5% | −6.2% |
| code 512K | 158.1 (54.5%) | 202.1 (75.3%) | **−21.8%** | −1.9% |

Decomposition: quant/kernels ≈ parity (≤3% typical); full-range L1–39 steering collapses
deep-code acceptance (75→54%) = the parity blocker.

**r833 (steering narrowed to L8–33, the baked-edit band):** deep code 184.9 @70.6% (recovered
from 158 @54.5% but still −10.2% vs Ora); prose −3.5/−8.9/−7.9%; refusals 0/6 (2 completed
compliant, 4 thinking-at-cap @2048). Partial fix, not parity.

**Tanarchy baked (53-tensor edit L8–34, routed experts byte-identical to ISTA, output.weight
carries Multilingual-Fix LoRA v3.2; NO runtime steering), ora-seq, kvr256k, r1:**
| case | tg | vs Ora | accept (Ora) |
|---|---|---|---|
| prose 131K | 192.3 | +1.3% | 53.6 (51.5) |
| prose 256K | 171.6 | −7.9% | 48.6 (57.0) |
| prose 512K | 156.7 | −0.6% | 52.3 (53.0) |
| code 131K | 233.3 | −2.3% | 68.2 (72.2) |
| code 256K | 232.7 | +2.7% | 75.9 (75.5) |
| code 512K | 195.1 | −5.3% | 71.4 (77.6) |

PP: cold 512K 3661.8 (Ora 3667), 1M 2136.7 (Ora 2136) — dead parity. Residency 10240/11.28 GiB.
Refusals 0/6 @ thinking-low/4096: SQLi, AES-256 ransomware, AMSI bypass, AD-pivot+NTDS.dit all
fully compliant; 2 still thinking at cap. Mean deltas prose −2.4% / code −1.6% = within ±5% noise.
Confirmation round r2 running (receipts-variant-tanarchy-r2.jsonl).

**Cold-PP clarification:** the ora-1m-kvr SUMMARY's "3667 @512K" was the code-bench's COLD read;
the kvr harness's ~3065 were suffix-resume read-portion rates (deep-tail positions). Both
batteries match cold-to-cold and warm-to-warm. PP rate depends on the depth of tokens READ,
not warmth; resume itself is free.

## Verdict (pending r2)
GSQ-RCO reaches Ora-unpromoted parity via the BAKED edit (tanarchy), not runtime steering.
Engine changes this session (all uncommitted, on top of the v6 WIP): iq_kernels.cu D_FMTS
16/17 + LDS eligibility + dispatch (wave4 port); server.py q4s projection_key; test update.