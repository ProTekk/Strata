#!/usr/bin/env python3
"""Isolation probe v2 (native pack requires --spec >= 2, so spec 0 is impossible):
- raw-decode-ish arms: --spec 2 --spec-min-p 1.0 gates out nearly all proposals
  (draft_n counters verify how few survive) -> tg comparison decoupled from acceptance.
- prefill-numerics check: byte-compare greedy text across arms on identical prompts.
- verify-preservation: new engine spec 4 vs spec 2 (both house min-p 0.35), same prompt;
  preserving verify must commit identical text at temp 0 regardless of draft width."""
import json, sys
from pathlib import Path
D = Path(__file__).parent
sys.path.insert(0, str(D))
import hq_bench_ab as H

HOUSE = json.loads(Path('/home/jacob/strata-0226-tq/strata-qwen4-orca-1m-gpu.json').read_text())
EXES = {'old': '/home/jacob/Strata-data/binaries/strata-0226-aab90765d',
        'new': '/home/jacob/strata-0226-tq/build/strata'}
CASES = [('shallow4K', 'light', 4000), ('deep46K', 'station', 46000), ('vdeep100K', 'bakery', 100000)]
out = []

def mkcfg(arm, spec, minp):
    c = json.loads(json.dumps(HOUSE))
    c['exe'] = EXES[arm]
    a = c['args']
    a[a.index('--spec') + 1] = str(spec)
    a[a.index('--spec-min-p') + 1] = str(minp)
    p = D / f'iso-cfg-{arm}-s{spec}-p{minp}.json'
    p.write_text(json.dumps(c, indent=1))
    return p

def run(label, arm, spec, minp, cases):
    proc, bt, log = H.boot(label, mkcfg(arm, spec, minp), D)
    print(f'boot {label}: {bt:.1f}s', flush=True)
    texts = {}
    for case, topic, tokens in cases:
        rec, ttft, text, wall = H.stream(H.req(H.prompt(topic, tokens), 256))
        row = {'arm': arm, 'label': label, 'spec': spec, 'min_p': minp, 'case': case,
               'tg': rec.get('predicted_per_second'), 'pp': rec.get('prompt_per_second'),
               'prompt_n': rec.get('prompt_n'), 'draft_n': rec.get('draft_n'),
               'draft_n_accepted': rec.get('draft_n_accepted'), 'predicted_n': rec.get('predicted_n'),
               'ttft_s': round(ttft, 2) if ttft else None}
        out.append(row)
        texts[case] = text
        (D / f'iso-text-{label}-{case}.txt').write_text(text)
        print(json.dumps(row), flush=True)
    H.stop(proc)
    return texts

t_old = run('s2g-old', 'old', 2, 1.0, CASES)
t_new = run('s2g-new', 'new', 2, 1.0, CASES)
t_s4 = run('s4new', 'new', 4, 0.35, [('deep46K', 'station', 46000)])
t_s2 = run('s2new', 'new', 2, 0.35, [('deep46K', 'station', 46000)])

with open(D / 'iso-probe.jsonl', 'w') as f:
    for r in out:
        f.write(json.dumps(r) + '\n')

print('\n=== COMPARISONS ===', flush=True)
for case, _, _ in CASES:
    ro = next(r for r in out if r['label'] == 's2g-old' and r['case'] == case)
    rn = next(r for r in out if r['label'] == 's2g-new' and r['case'] == case)
    dt = 100 * (rn['tg'] - ro['tg']) / ro['tg'] if ro['tg'] and rn['tg'] else None
    same = t_old[case] == t_new[case]
    print(f"gated {case:12s} text {'IDENTICAL' if same else 'DIFFERS'}  tg {ro['tg']:.1f} -> {rn['tg']:.1f} ({dt:+.1f}%)  drafts/token {ro['draft_n']/ro['predicted_n']:.2f}/{rn['draft_n']/rn['predicted_n']:.2f}  accept {ro['draft_n_accepted']}/{rn['draft_n_accepted']}", flush=True)
pres = t_s4['deep46K'] == t_s2['deep46K']
print(f"verify preserving on new engine: spec4 text {'IDENTICAL to' if pres else 'DIFFERS from'} spec2 (house min-p)", flush=True)
print('ISO_DONE', flush=True)
