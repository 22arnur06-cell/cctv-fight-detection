"""Rebuild Tables II-V plus the earlier cutoff-transfer sensitivity analysis."""
import hashlib
import json
from pathlib import Path
import sys

import clip_sensitivity
import external
import rwf
import stream

root = Path(__file__).resolve().parent


def intervals(q):
    return '[' + ','.join(f'{v:.2f}' for v in q) + ']'


def build():
    a = json.loads((root/'clip_sensitivity.json').read_text())
    b = json.loads((root/'external.json').read_text())
    d = clip_sensitivity.checked('rwf_development')
    tables = {'II': [],'III': rwf.breakdown(d['label'],d['scores'],d['scene']),
              'IV': [],'V': [],'supplement_transfer': []}
    for name, metrics in a.items():
        row = [name]
        for key in ('Recall','AUROC'):
            z = metrics[key]
            row.extend([f"{z['delta_pp']:+.2f}",intervals(z['original_5000_95']),
                        intervals(z['bonferroni_six_20000'])])
        tables['II'].append(row)
    for name, label in zip(('all','fight_recordings','within'),
                            ('All 40 pooled','Fight videos pooled','Within recording')):
        z = b['ranking'][name]
        inc = z['delta_pp']
        tables['IV'].append([label, f"{z['Full224']['estimate']:.2f}", f"{z['A0']['estimate']:.2f}",
                             f"{inc['estimate']:+.2f} " + intervals(inc['ci95'])])
    boundaries=json.loads((root/"boundary.json").read_text())
    for k in ("2","3"):
        mask=boundaries[k]
        z=mask['within']
        inc=z['difference']
        tables['IV'].append([rf"Exclude $\pm{k}$ s ({mask['eligible']})".replace('$',''), f"{z['Full224']['estimate']:.2f}", f"{z['A0']['estimate']:.2f}",
                             f"{inc['estimate']:+.2f} "+intervals(inc['ci95'])])
    results = stream.reproduce(root/'data')
    for counts, context in zip(results['V'], results['VI']):
        tables['V'].append([context[0],counts[1].split()[0],context[1],
                            counts[2].split()[0],context[4],context[5]])
    tables['supplement_transfer'] = results['VII']
    return tables


def main():
    for path,digest in json.loads((root/'checksums.json').read_text()).items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Digest mismatch: '+path)
    if '--check-existing' not in sys.argv:
        import intervals
        intervals.main()
        clip_sensitivity.main()
        external.main()
    import boundary,replicate,influence
    boundary.run()
    replicate.run()
    influence.run()
    import effect
    effect.main()
    for name,digest in json.loads((root/'expected_extra.json').read_text()).items():
        if name.endswith('.csv'):
            # Eight-decimal output. Only tolerate last-digit numerical noise across numpy builds.
            import csv
            def parse(t):
                return list(csv.reader(t.splitlines()))
            a=parse((root/name).read_text(encoding='utf8'))
            b=parse((root/'expected_intervals.csv').read_text(encoding='utf8'))
            if len(a)!=len(b) or a[0]!=b[0]: raise ValueError('Interval file differs')
            for x,y in zip(a[1:],b[1:]):
                if x[:4]!=y[:4] or len(x)!=7 or any(abs(float(m)-float(n))>1e-6 for m,n in zip(x[4:],y[4:])):
                    raise ValueError('Interval mismatch: '+str(x))
            print('Table III: 90 estimates and 114 paired changes with limits match')
        else:
            vals=json.loads((root/name).read_text())
            if vals!=digest:raise ValueError('Replication ratio mismatch')
    tables = build()
    expected = json.loads((root/'expected_revision.json').read_text(encoding='utf8'))
    for k,v in tables.items():
        if v!=expected[k]:
            raise ValueError(f'Table {k} differs from reference: {v!r}')
        print(f'Table {k}: {len(v)} rows match')
    (root/'results_revision.json').write_text(json.dumps(tables,indent=2)+'\n')


if __name__=='__main__':
    main()


