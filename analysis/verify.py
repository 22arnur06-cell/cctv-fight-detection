"""Verify clip, event and resolution analyses from archived scores."""
from pathlib import Path
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
sys.dont_write_bytecode=True
os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
import numpy as np
ROOT=Path(__file__).resolve().parent
REVIEW=ROOT.parent/'review'
sys.path.insert(0, str(REVIEW))
sys.path.insert(0, str(ROOT/'cohorts'))
import audit_raw

read=lambda p:json.loads(p.read_bytes())

def compare(actual,expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for k in actual: compare(actual[k],expected[k])
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for x,y in zip(actual,expected): compare(x,y)
    elif type(expected) in (float,int):
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-7)
    else: assert actual==expected

def run(p,*args,quiet=False):
    call=[sys.executable,'-X','utf8',str(p),*map(str,args)]
    if quiet: return subprocess.check_output(call,cwd=p.parent)
    subprocess.run(call,cwd=p.parent,check=True)

def check(d,quick):
    a=d/'cohorts'
    shutil.copyfile(a/'table_III_intervals.csv',a/'expected_intervals.csv')
    run(a/'compute.py',*(['--check-existing'] if quick else []))
    run(a/'pair_audit.py',quiet=True)
    for name in ['replication','pair_audit','influence','boundary']:
        compare(read(a/(name+'.json')),read(ROOT/'cohorts'/(name+'.json')))
    if not quick:
        # Check the underlying geometry, calibration and transfer metrics too.
        import rwf, stream
        base = rwf.reproduce(a/'data') | stream.reproduce(a/'data')
        reference = read(a/'reference.json')
        assert base == {key: value['rows'] for key,value in reference.items()}
        print('PASS: clip geometry, clean ensembles and initial alert policies',flush=True)
    result=read(a/'computed.json')
    paired=json.loads(run(ROOT/'interactions/recalculate.py',quiet=True))
    compare(paired,read(ROOT/'interactions/results.json'))
    compare(json.loads(run(ROOT/'paired_ubi/contrast.py',quiet=True)),read(ROOT/'paired_ubi/contrast.json'))
    archive=d/'rwf.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for i in ['data/rwf_development.npz','clip_sensitivity.json','checksums.json']:z.write(a/i,i)
    run(d/'paired_rwf/paired_rwf.py',archive,quiet=True)
    original=read(ROOT/'paired_rwf/RWF_results.json')
    new=read(d/'paired_rwf/RWF_results.json')
    for k in ['plan_sha256','data_sha256','draws','seed','clean','px48','interaction','Full224_change','A0_change']:
        compare(new[k],original[k])
    result['VI']=[]
    for key,label in [('auc','AUROC (pp)'),('recall','Recall (pp)'),('false_per_h','False starts/h')]:
        x=paired[key]; v=x['change']
        result['VI'].append([label,f"{x['original']['mean']:+.2f}",f"{x['px48']['mean']:+.2f}",
                            '%+.2f [%+.2f, %+.2f]'%(v['mean'],*v['ci'])])
    with (a/'table_III_intervals.csv').open() as f:
        cells={(r[0],r[1],r[2]):[float(x) for x in r[4:]] for r in list(csv.reader(f))[1:]}
    level=[]
    for cond,*_ in result['III']:
        for k,name in [('AUROC','AUC'),('R5','R')]:
            values=[cells[cond,m,k] for m in ('Full224','A0','VideoMAE','Full224 + V','A0 + V')]
            level.append([cond if k=='AUROC' else '',name]+['%.2f [%.2f, %.2f]'%tuple(v) for v in values])
    result['III']=level
    tables={k:result[k] for k in ('II','III','IV','V','VI')}
    expected=read(ROOT.parent/'results/tables.json')
    for k,v in tables.items():
        if v!=expected[k]:raise ValueError(f'Table {k} differs from the reference')
    from plot_confusion import matrices
    arrays=[x.tolist() for x in matrices()]
    assert arrays==[[[181,19],[44,156]],[[188,12],[39,161]],[[186,14],[28,172]]],arrays
    print('PASS: all 30 main rows of Tables II-VI, paired contrasts, cohort analyses and Figure 1',flush=True)
    return tables

def main():
    if not __debug__: raise RuntimeError('Do not disable assertions.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true',help='Use stored clip intervals and initial cohort aggregates')
    parser.add_argument('--out',type=Path,help='Optional new file for rebuilt tables')
    args=parser.parse_args()
    for name,checksum in read(REVIEW/'files.sha256.json').items():
        if hashlib.sha256((REVIEW/name).read_bytes()).hexdigest()!=checksum: raise ValueError(name+' failed SHA-256')
    for name,checksum in read(ROOT.parent/'checksums.json').items():
        if hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()!=checksum: raise ValueError(name+' failed SHA-256')
    print('File hashes verified. Mode:', 'quick' if args.quick else 'full',flush=True)
    audit_raw.audit()
    with tempfile.TemporaryDirectory(prefix='cohorts-',dir=ROOT.parent) as tmp:
        d=Path(tmp)
        for folder in ('cohorts','paired_rwf'):shutil.copytree(ROOT/folder,d/folder)
        shutil.copyfile(REVIEW/'protocols/2026-12-16_followup_RU.md', d/'paired_rwf/Plan_RU.md')
        tables=check(d,args.quick)
    if args.out:
        with args.out.open('x',encoding='utf8') as f:json.dump(tables,f,indent=2)
if __name__=='__main__':main()
