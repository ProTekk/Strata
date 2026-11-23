# Tuning validation: can the calibration + expert-profile tuning beat the manual house config? (2026-11-23)

**Result: no. Jacob's manual tuning wins. No change adopted.** GPU free, serve down, cloud model; house config + shipped profile left untouched (worked on copies in scratch). Serve restored on the manual config afterward.

## What was run
1. **Baseline** (shipped profile + manual knobs `--pcie-frac 0.00 --spec-min-p 0.70 --pool-workers 15`, QFUSE/LFUSE off): lighthouse tg@4K 72.1, tg@46K 91.1 (2 rounds).
2. **Hardware calibration** (`terminal/tools/calibrate.py`, full sweep, ~15 min): PCIe share, draft floor, CPU workers, adaptive tier.
3. **Expert-profile tuning**: 24 routing traces (`--dump-routing`, generated-text routing) conditioned on the REAL Hermes system prompt (from `~/.hermes` system_prompts) + 18 real local-session user turns (from `state.db`, the :9000 Flash-Next sessions) + 6 diverse coverage prompts; `make_profile_mix.py` weighted ~6:1 Hermes:coverage → `hermes-profile.bin` (21,639 pairs ranked from traces).
4. **Final A/B at `STRATA_ENGINE_NICE=0`** (Jacob's normal priority) on a **real Hermes-workload deep prompt** (43.8K tokens of actual session content, not the lighthouse synth): manual vs candidate (Hermes profile + `--adapt-every 1 --adapt-swaps 80 --adapt-decay 0.97`), 2 alternating rounds.

## Calibration findings (calibrate-report.json)
- **Draft floor `--spec-min-p 0.70` confirmed optimal**: 105.0 tok/s vs 96.8 (0.5) vs 87.3 (0.3). The manual value is the winner. (The script's apparent "gain" was against the engine's 0.5 internal default, which the manual config already overrides to 0.70 — no real change.)
- **PCIe share flat within noise**: 0.0→99.6, 0.55→101.0, 0.75→100.3, 1.0→95.7. Best 0.55 is +1.4% over 0.0, under the 3% keep-threshold. Manual 0.00 stands.
- **CPU workers flat**: 15→90.5, 8→92.6, 10→87.4, 4→88.3. 8 vs 15 is +2.3%, under threshold. Manual 15 stands.
- **Adaptive tier**: default 88.0, `1/80/0.97` 92.1, `1/160/0.97` 92.0 → +4.6% on the calibration's SHORT GENERIC prompts (merge-lists/refrigerator/capitals). The only candidate gain.

## Final A/B (NICE=0, real Hermes deep prompt; bench.jsonl)
| config | tg@4K (lighthouse) | tg@46K (Hermes content) |
|---|---|---|
| manual (shipped profile, adapt default) | **71.7** | **75.3** |
| candidate (Hermes profile + adapt 1/80/0.97) | 67.2 | 72.7 |

The candidate lost on both. The adaptive-tier gain on short generic decode did NOT carry to long Hermes context (net −3.5%); the Hermes profile lowered the deep hit rate (83.5% vs 86.5%).

## Lessons
- **The manual house tuning is near-optimal** for this rig; the calibration validates it rather than beating it.
- **Realistic agent content decodes slower than repetitive synth**: Hermes deep ~75 tok/s vs lighthouse deep ~91 (diverse expert access → lower hit rate → more PCIe fetches). Synthetic deep benches OVERSTATE speed for agent workloads; judge tuning on workload-realistic prompts.
- **Expert-profile traces must match the target routing regime**: traces of 250-token generations conditioned on a short user turn rank experts for short-generation routing, not long-context prefill/decode. The Hermes profile built that way displaced experts the deep workload needs and hurt hit rate. The shipped generic profile already ranks well, and the adaptive tier converges over a long session regardless of boot profile — so boot-profile tuning has limited upside for long Hermes sessions.
- **Adaptive-tier swap aggressiveness is workload-dependent**: more swaps (1/80) helps short generic decode (+4.6%) but churns the cache on long context (−3.5%). Not a universal win.
- `STRATA_ENGINE_NICE=0` is Jacob's normal setting (the +5 default protects the iGPU desktop); validation used it.

## Kept
scratch/tune-0219: bench.py, run_traces.py, run_calibrate.py, build_hermes_prompt.py, final_ab.py, corpus.json, traces/, hermes-profile.bin, calibrate-report.json, bench.jsonl. House config + terminal/data/expert-profile.bin unchanged.

## 512K context extension test (config-512k.json, needles-512k.json)
Jacob asked to try the 512K option. Config = house knobs + `--max-context 524288 --rope-scaling yarn --rope-scale 2`, NICE=0. House serve stopped for the test, restored after.
- Boot confirms YaRN engaged: `rope scaling yarn, factor 2 (freq_scale 0.5, base 1e7, mscale 1.069315)`, max_context 524288 vs trained 262144. KV arena **3.09 GiB** pinned RAM (2x the 1.55 GiB at 256K).
- **Cost: ~200 fewer expert slots** (6970 vs 7170) — the larger rope/page tables for 524288 positions eat ~440 MiB VRAM. Deep expert hit drops to ~75.7%, KV streaming hit 82-85% at depth. Prefill ~2300 tok/s (a 420K-token prompt reads in ~178 s).
- **Needle recall 6/6 FOUND** across 262K/393K/512K at depths 50/90% (deepest prompt 420,195 tokens, needle at ~378K position — far past trained). Exact code-word answers.
- Caveat: needle is an easy task (docs note the UNSCALED model also finds needles at 413K), so 6/6 proves retrieval works but not that quality matches trained context. YaRN's measured NLL improvement (-0.18 nats at 293K vs none/linear) is the stronger quality evidence; past 262K remains experimental extrapolation.
- Verdict: 512K works on this rig for long-context retrieval; RAM is no obstacle (3.09 GiB KV), the cost is ~200 expert slots + slower deep decode. Config kept ready; not adopted as house default (most Hermes sessions sit well under 256K).
