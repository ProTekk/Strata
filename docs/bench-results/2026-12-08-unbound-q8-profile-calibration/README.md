# Unbound Q8_0 expert-profile calibration (2026-12-08)

Question: the nokeep Qwen4-35B-A3B-Unbound Q8_0 arm pointed at the shared NEUTRAL
expert profile (expert-major ordering — zero routing signal, it only satisfies the
40×256 shape check). Does trace-based calibration move the coverage number, and
does the engine accept a freshly mixed 40×256 profile?

Method: `tools_aimd/calibrate_unbound_window.sh` (detached systemd unit,
self-restoring): stop house -> GPU gate -> 45-prompt `--dump-routing` collection
on the arm's own run config (`terminal/tools/collect_profile_traces.py --mode
routing`, ~45 s/prompt, resumable) -> `make_profile_mix` equal-weight per prompt
(`--n-layer 40 --n-expert 256`) -> coverage stats -> repoint arm config ->
verification boot on 8091 -> house restore via EXIT/TERM trap. Tool fix en
route: `make_profile_mix.py` was 48×512-only (commit edc08470e added --n-layer
+ a 40×256 shape test).

Timeline: launch 08:34:37 (grace 600 s) -> house down 08:44:37 (drained ~5 s)
-> collection 08:45:20–09:19:31 (45/45 traces) -> mix+stats 09:19:38 ->
verification boot + probe done 09:22:38 -> house restored+loaded ~09:24.
rc=0; house downtime ~39 min.

## Verdict: calibration is a large measured win — 47.09% -> 79.69% coverage @4961 slots (+32.6 pts)

- 5,039,680 routing records over 45 traces; 10,210 of 10,240 pairs routed at
  least once. Routing is flat at the very top (hottest 100 pairs = 4.83% of
  mass, ~5× uniform), but the frequency ordering still concentrates it: the
  neutral profile's top-4961 holds 47.09% — statistically the chance level for
  an arbitrary 48.4% subset — while the calibrated top-4961 holds 79.69%. The
  win is tail ordering across ~10k pairs, not a few hot experts.
- Profile: `/home/jacob/Strata-data/profiles/expert-profile-qwen4-unbound.bin`
  (10240 ranked pairs). Arm config repointed; the neutral stays in
  `strata-qwen4-unbound-q8.json.bak-neutral-profile`.

## Verification boot (calibrated profile, 8091, house down)

- Engine accepts the fresh mix: "profile …: 10240 ranked pairs, built for 10240 slots"
- Expert cache auto: 4960 slots / 15.44 GiB; "pre-filled 4960 of 4960 slots from
  the profile in 5.0 s (3286 MB/s); slot 0 verified"
- Probe (36-token prompt, 339 generated): decode expert-cache hit **94.4%**
  (148,694/157,440 lookups), 153.6 tok/s, drafts accepted 204/357, KV streaming
  99.63% VRAM, coherent one-sentence answer (verify-probe.txt)

## Caveats

- Coverage is in-sample (the profile was built FROM these traces); held-out
  generalization is unmeasured. The +32.6 pts over chance says real signal, but
  the honest validation is a live hit-rate/tg A/B when the arm is next served.
- Traces are 250-token generations over the generic corpus (code-heavy), not
  Hermes-agent-specific; the 11/23 lesson applies — boot-profile upside
  concentrates in cold-start/short decode, and the adaptive tier converges over
  long sessions regardless.
- The 94.4% hit is ONE short probe — a receipt, not a benchmark suite (no A/B
  rounds were run in this window, per scope).

Files: window.log, run.log, coverage-stats.{json,txt}, verify-boot.txt,
verify-probe.txt, verify-server.log. Traces kept at
`~/Strata-data/profiles/traces-unbound-q8/` (45 × ~1 MB — a resumable asset for
regime-matched re-calibration, e.g. an agent-traffic pass).