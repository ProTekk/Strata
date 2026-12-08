# Manual KV swap (turbo4 ⇄ int8) — qwen4-orca 1M port

House tree: `~/strata-aimd` (branch aimd-lookup, binary build-aimd16/strata).
All three configs are identical except KV mode + window + model_name/log. The
model_name differs per KV mode ON PURPOSE: parked KV snapshots are quant-specific,
so a turbo4-parked conversation must not resume into an int8 serve (and vice versa).
Each mode keeps its own conversation namespace.

## The configs
| script | KV | kv-resident | model_name | notes |
|---|---|---|---|---|
| `run-qwen4-orca-1m-gpu.sh` | turbo4 | 32768 | qwen4-orca-1m-gpu | current house, boots clean warm |
| `run-qwen4-orca-1m-int8.sh` | int8 | 16384 | qwen4-orca-1m-int8 | the A/B winner: VRAM-neutral (−15 slots), +8-10% deep PP |
| `run-qwen4-orca-1m-int8-r32k.sh` | int8 | 32768 | qwen4-orca-1m-int8-r32k | full window: −113 slots, may recover the −6% deep tg |

## Swap procedure
```sh
# stop whatever is running (graceful):
systemctl --user stop strata-house        # if it was launched as the systemd unit
#   ...or, if you started it in screen yourself:  screen -S strata -p 0 -X stuff $'\003'
# wait for the GPU to free (<200 MiB) before booting the next — never two engines at once:
nvidia-smi --query-gpu=memory.used --format=csv,noheader

# boot the variant you want (in screen so you can attach):
screen -dmS strata sh /home/jacob/strata-aimd/run-qwen4-orca-1m-int8.sh
screen -r strata          # attach; Ctrl-A d to detach (Ctrl-C kills the serve)
# poll until loaded (~20-60 s; int8 cold boot ~56 s):
curl -s http://localhost:9000/health
```
The agent launches house via systemd (`systemd-run --user --unit=strata-house ... screen -D -mS strata sh <script>`);
for manual testing plain `screen -dmS` is fine. To hand it back to the agent, stop your
screen serve and let the agent relaunch the systemd unit.

## Why the int8 scripts evict cache first
int8@1M pins 10.31 GiB of KV (vs turbo4's 5.16). On top of PLE (~20 GiB) + experts
(~21 GiB) + warm model-file page cache, the boot pinning spike trips **systemd-oomd**,
which killed the int8 boot twice during testing. `tools_aimd/evict_cache.py` runs
`posix_fadvise(DONTNEED)` on the big model/pack files before the engine starts, so
pinning begins from free RAM. Cost: int8 re-reads ~42 GiB from NVMe at boot (~56 s
cold, ~20 s warm). turbo4 does not need this and its script does not evict.
`--kv-grow` does NOT defer the arena pin — eviction is the fix.

If a boot still gets oomd-killed, lower the conversation cache: add
`"--conversation-cache-mib", "4096"` to the config args (the A/B used 4096).

## What the A/B showed (receipts: docs/bench-results/2026-12-07-kv-three-way/ + -kv-depth/)
- int8 deep PP: +7.9% @8K, +9.6% @32K, +10.2% @60K, +10% @17k, +8.6% @190k.
- int8 small-prompt PP: −10-18% @284-1581 tok (irrelevant above ~8K; Jacob's floor is 17k).
- tg @190k (64-tok sample): int8-r16k −6% (deterministic MTP acceptance shift 18/30→8/17);
  end-to-end break-even ~7.9k generated tokens. r32768 may recover it (untested).
- q4_0 ≈ turbo4 everywhere (the tax is the TCQ trellis decode, not the rotation).
- Recall PASS on all arms at 60K/190K. int8 quality > turbo4 (banked KL ladder).
- Open before adoption: longer-gen tg confirm, int8-r32768 arm, KL panel.

## Rollback
`run-qwen4-orca-1m-gpu.sh` (turbo4) is the known-good house. The old pre-port house
is untouched at `~/strata-0226-tq/run-qwen4-orca-1m-gpu.sh` if you ever need it.
