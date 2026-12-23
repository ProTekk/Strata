# ADOPTED 2026-12-23 15:30 EST — house :9000 on the main-1223 rebase engine

Jacob's go: "adopt the new engine, confirm mmproj gpu swap still works".

## Config change (strata-qwen4-ud-iq4xs-hui-kvr32k.json)

- exe → ~/Strata-data/binaries/strata-0192-main-1223-37f8d24b9/strata (engine 0.1.92,
  branch mmproj-gpu-swap tip 233f42203 = 95 picks + 3 seam fixes + receipts)
- env += STRATA_VHEAD_BITPLANE=0 (the confirmed pure-win config; ENGINE_NICE=0 and
  LOOKUP_RAMP=1 kept)
- model_name UNCHANGED (qwen4-ud-iq4xs-hui) — gateway rule; Marisa/OWU unaffected
- everything else as-was (kvr32k, int8, dflash2 conf 0.35, vision gpu+gpu_swap)
- Backup: strata-qwen4-ud-iq4xs-hui-kvr32k.json.bak-0180 (archived 0.1.80 exe).
  Run-script header updated with the adoption + rollback pointers.

## Verification (house.sh restart)

- loaded ~28 s; PLE table locked in RAM (4.3 s); expert cache 10240 slots / 16.25 GiB;
  1585 MiB free with everything loaded (VHEAD off frees the bitplane layout's VRAM)
- process env confirmed: STRATA_VHEAD_BITPLANE=0 / LOOKUP_RAMP=1 / ENGINE_NICE=0;
  VHEAD_BITPLANE absent from the boot default-on list (user setting kept)
- DFlash2 windows up to 8 (the upstream clamp — expected, ~0-2% cost, outweighed by VHEAD)
- text probe: 238 tokens tg~263 finish=stop; FORGET {"status":"forgot"}
- **mmproj-gpu-swap CONFIRMED**: image turn reads the fixture ("STRATA SWAP"), own tower
  loaded in 0.2 s ON THE GPU (951 MiB, warmup 0.4 s); drafter restored — image response
  drafts 37/56, following text turn 148/276, tg~257. Same verification pattern as the
  12/20 adoption (GPU-tower line + drafter-restored tg).
- Note: first turns after the restart cold-re-prefill (PID-keyed parks orphaned) — expected.

## Rollback

cp strata-qwen4-ud-iq4xs-hui-kvr32k.json.bak-0180 strata-qwen4-ud-iq4xs-hui-kvr32k.json
&& ./house.sh restart   (back to archived 0.1.80, windows up to 16)
