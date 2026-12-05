#!/usr/bin/env python3
"""Isolation probe v3:
- no-MTP arms (drop --mtp/--mtp-hnorm/--mtp-q4; pack requires --spec>=2 but not --mtp):
  if the engine runs drafter-less, tg is pure target decode, zero acceptance coupling.
- old-engine preservation control: spec 4 vs spec 2 text on the OLD binary (is the
  width-dependent text divergence pre-existing rounding behavior or new in 0228?)."""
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

def mkcfg(arm, spec, minp, nomtp=False):
    c = json.loads(json.dumps(HOUSE))
    c['exe'] = EXES[arm]
    a = c['args']
    a[a.index('--spec') + 1] = str(spec)
    a[a.index('--spec-min-p') + 1] = str(minp)
    if nomtp:
        for flag in ('--mtp', '--mtp-hnorm', '--mtp-q4'):
            if flag in a:
                i = a.index(flag)
                del a[i:i + 2]
    p = D / f'iso2-cfg-{arm}-s{spec}-{"nomtp" if nomtp else "mtp"}.json'
    p.write_text(json.dumps(c, indent=1))
    return p

def run(label, arm, spec, minp, cases, nomtp=False):
    proc, bt, log = H.boot(label, mkcfg(arm, spec, minp, nomtp), D)
    print(f'boot {label}: {bt:.1f}s', flush=True)
    texts = {}
    for case, topic, tokens in cases:
        rec, ttft, text, wall = H.stream(H.req(H.prompt(topic, tokens), 256))
        row = {'arm': arm, 'label': label, 'spec': spec, 'min_p': minp, 'nomtp': nomtp, 'case': case,
               'tg': rec.get('predicted_per_second'), 'pp': rec.get('prompt_per_second'),
               'prompt_n': rec.get('prompt_n'), 'draft_n': rec.get('draft_n'),
               'draft_n_accepted': rec.get('draft_n_accepted'), 'predicted_n': rec.get('predicted_n'),
               'ttft_s': round(ttft, 2) if ttft else None}
        out.append(row)
        texts[case] = text
        (D / f'iso2-text-{label}-{case}.txt').write_text(text)
        print(json.dumps(row), flush=True)
    H.stop(proc)
    return texts

t_no_old = run('nomtp-old', 'old', 4, 0.35, CASES, nomtp=True)
t_no_new = run('nomtp-new', 'new', 4, 0.35, CASES, nomtp=True)
t_s4o = run('s4old', 'old', 4, 0.35, [('deep46K', 'station', 46000)])
t_s2o = run('s2old', 'old', 2, 0.35, [('deep46K', 'station', 46000)])

with open(D / 'iso2-probe.jsonl', 'w') as f:
    for r in out:
        f.write(json.dumps(r) + '\n')

print('\n=== COMPARISONS ===', flush=True)
for case, _, _ in CASES:
    ro = next(r for r in out if r['label'] == 'nomtp-old' and r['case'] == case)
    rn = next(r for r in out if r['label'] == 'nomtp-new' and r['case'] == case)
    dt = 100 * (rn['tg'] - ro['tg']) / ro['tg'] if ro['tg'] and rn['tg'] else None
    same = t_no_old[case] == t_no_new[case]
    print(f"noMTP {case:12s} text {'IDENTICAL' if same else 'DIFFERS'}  tg {ro['tg']:.1f} -> {rn['tg']:.1f} ({dt:+.1f}%)  drafts {ro['draft_n']}/{rn['draft_n']} accepted {ro['draft_n_accepted']}/{rn['draft_n_accepted']}", flush=True)
pres_old = t_s4o['deep46K'] == t_s2o['deep46K']
print(f"OLD engine spec4 vs spec2 text: {'IDENTICAL' if pres_old else 'DIFFERS'} (pre-existing width sensitivity: {not pres_old})", flush=True)
print('ISO2_DONE', flush=True)
