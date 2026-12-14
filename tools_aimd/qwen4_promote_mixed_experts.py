#!/usr/bin/env python3
"""tools_aimd/qwen4_promote_mixed_experts.py - fix mixed gate/up expert types for iq_pack.

nokeep's Q4_K_M quantizes some layers' routed experts with DIFFERENT types per
role (layers 0-9: gate Q4_K / up Q6_K; layer 39: gate Q6_K / up Q8_0). Strata's
native expert blob is [gate|up|down] with ONE gu_type per layer
(native_experts.txt), and iq_pack rejects gate != up ("gate and up differ in
type"). This tool promotes the mismatched layers' gate - and up when it is not
already the target - to Q8_0: finer than both Q4_K (4.5 bpw) and Q6_K (6.6 bpw),
so values are preserved to Q8_0 precision (measured rel err ~0.3% on a Q4_K
gate round-trip). Layers that already have gate == up are untouched; down is
untouched (d_type is a separate field).

    python tools_aimd/qwen4_promote_mixed_experts.py --gguf trunk40.gguf [--to Q8_0|BF16] [--dry-run]

Writes via temp file + atomic replace; logs every promoted tensor with byte
sizes. Idempotent: a second run finds gate == up everywhere and promotes nothing.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "terminal" / "tools"))
from _paths import gguf_lib  # noqa: E402
import strata_quants as SQ  # noqa: E402

gguf = gguf_lib()

ID2NAME = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
           8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
           14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
           19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
           29: "IQ1_M", 30: "BF16"}
NAME2ID = {"Q8_0": 8, "BF16": 30}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--to", default="Q8_0", choices=sorted(NAME2ID))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src = Path(a.gguf)
    to_id = NAME2ID[a.to]
    r = gguf.GGUFReader(str(src))

    exp: dict = {}
    for t in r.tensors:
        if ".ffn_" in t.name and t.name.endswith("_exps.weight"):
            b = int(t.name.split(".")[1])
            role = t.name.split(".")[2].split("_")[1]
            exp.setdefault(b, {})[role] = t

    promote: dict = {}   # tensor name -> (src_type_name, to_name, to_id)
    for b in sorted(exp):
        d = exp[b]
        if "gate" not in d or "up" not in d:
            print(f"layer {b}: no gate/up expert pair - skipped")
            continue
        g, u = d["gate"], d["up"]
        if g.tensor_type == u.tensor_type:
            continue
        gname = ID2NAME.get(g.tensor_type, str(g.tensor_type))
        uname = ID2NAME.get(u.tensor_type, str(u.tensor_type))
        print(f"layer {b}: gate={gname} up={uname} -> promote to {a.to}")
        promote[g.name] = (gname, a.to, to_id)
        if u.tensor_type != to_id:
            promote[u.name] = (uname, a.to, to_id)
        else:
            print(f"  up already {a.to} - left as-is")

    if a.dry_run:
        print(f"dry run: {len(promote)} tensors would be promoted")
        return 0

    if not promote:
        print("nothing to promote — gate == up everywhere; trunk left untouched")
        return 0

    tmp = src.with_name(src.name + ".promoting")
    w = gguf.GGUFWriter(str(tmp), arch="qwen4exp")
    w.data_alignment = r.alignment
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split."):
            continue
        vtype = gguf.GGUFValueType(f.types[0])
        subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), vtype, subtype)
    n = 0
    for t in r.tensors:
        if t.name in promote:
            src_name, to_name, tid = promote[t.name]
            f32 = SQ.dequantize(t.data, src_name)
            nb = SQ.quantize(f32, to_name)
            print(f"  wrote {t.name} {src_name}->{to_name} ({t.data.nbytes} -> {nb.nbytes} bytes)", flush=True)
            w.add_tensor(t.name, nb, raw_dtype=tid)
        else:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        n += 1
        if n % 128 == 0:
            print(f"{n} tensors", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, src)
    print(f"promoted {len(promote)} tensors in-place: {src} ({n} tensors total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())