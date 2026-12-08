"""tools_aimd/profile_calibration_stats.py - what each expert profile would actually
keep in cache, given real routing traces.

Reads --dump-routing trace files (the format terminal/tools/make_profile.read_trace
parses) plus one or more STRP v1 profiles, and reports for each profile the fraction
of total routed-expert mass that falls inside its top-N ranked pairs - i.e. the
predicted expert-cache hit rate if `--expert-cache auto` fills N VRAM slots in that
profile's order (4961 was the measured Q8-arm fill on the 12/05 rig). Pure CPU; it
also reports the mass concentration of the hottest 100 pairs, which says whether
calibration has headroom at all (near-uniform routing => neutral ~= calibrated).

    python tools_aimd/profile_calibration_stats.py --traces DIR \
        --profile neutral=/path/expert-profile-qwen4.bin \
        --profile calibrated=/path/expert-profile-qwen4-unbound.bin \
        --n-layer 40 --n-expert 256 --slots 4961 [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import make_profile as mp  # noqa: E402


def load_freq(trace_dir: Path, n_layer: int, n_expert: int):
    mp.N_LAYER = n_layer  # read_trace filters (layer, expert) on the module global
    freq: dict = defaultdict(int)
    files = sorted(trace_dir.glob("c*.trace"))
    records = 0
    for f in files:
        if f.stat().st_size == 0:
            continue
        counts = mp.read_trace(f, n_expert)
        records += sum(counts.values())
        for p, c in counts.items():
            freq[p] += c
    return freq, files, records


def profile_coverage(freq, profile_path, n_layer: int, n_expert: int, slots):
    mp.N_LAYER = n_layer
    ranked = mp.read_profile(profile_path, n_expert)  # validates magic + 40x256 shape
    rank_of = {p: i for i, p in enumerate(ranked)}
    total = sum(freq.values())
    cov = {}
    for n in slots:
        hit = sum(c for p, c in freq.items() if rank_of.get(p, 1 << 60) < n)
        cov[str(n)] = round(hit / total, 4) if total else None
    hottest = sorted(freq.values(), reverse=True)[:100]
    return {
        "path": str(profile_path),
        "ranked_pairs": len(ranked),
        "coverage_by_slots": cov,
        "top100_mass_fraction": round(sum(hottest) / total, 4) if total else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--traces", required=True, help="directory of c*.trace files")
    ap.add_argument("--profile", action="append", required=True, metavar="NAME=PATH",
                    help="repeatable; NAME shows up in the report")
    ap.add_argument("--n-layer", type=int, default=40)
    ap.add_argument("--n-expert", type=int, default=256)
    ap.add_argument("--slots", default="4961", help="comma-separated cache-fill sizes to score")
    ap.add_argument("--json", help="also write the report as JSON here")
    a = ap.parse_args()
    slots = [int(x) for x in a.slots.split(",")]
    freq, files, records = load_freq(Path(a.traces), a.n_layer, a.n_expert)
    if not freq:
        raise SystemExit(f"no routing mass in {a.traces} ({records} records from {len(files)} files)")
    report = {
        "trace_files": len(files),
        "trace_records": records,
        "distinct_pairs_routed": len(freq),
        "slots": slots,
        "profiles": {},
    }
    for spec in a.profile:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit(f"--profile wants NAME=PATH, got {spec!r}")
        report["profiles"][name] = profile_coverage(freq, path, a.n_layer, a.n_expert, slots)
    text = json.dumps(report, indent=1)
    print(text)
    if a.json:
        Path(a.json).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()