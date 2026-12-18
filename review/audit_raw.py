"""Validate numerical exports and reproduce the paired endpoints, without videos."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
from scipy.stats import rankdata
root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'analysis/cohorts'))
from stream import Recording, R3D
from external import policy

def read(path):
    return json.loads((root/path).read_bytes())

def digest(path):
    return hashlib.sha256((root/path).read_bytes()).hexdigest()

def audit():
    if not __debug__:
        raise RuntimeError('Use standard Python without -O.')
    with (root/'raw/index.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(set(i['file'] for i in rows))==292
    # Match the original protocol bytes to the input record, index and dated journal.
    protocol = 'protocols/2026-12-15_RU.md'
    assert digest(protocol) == read('files.sha256.json')[protocol]
    lock = read('protocols/lock.json')
    original = lock['original_protocol_sha256']
    assert digest(protocol) == original == lock['input_hashes']['protocol.md'], '15 December protocol SHA-256 mismatch'
    assert original.upper() in (root/'protocols/journal_excerpt.txt').read_text(encoding='utf-8-sig').upper()
    for group in ['original','px48']:
        assert digest(f'runs/{group}/results.json')==read(f'runs/{group}/verified.json')['results_sha256']
    for i in rows:
        assert digest(i['file'])==i['sha256'],i['file']
    def csv_matrix(folder, prefix, ref):
        buf=[]
        for idx,n in enumerate(ref['windows'],1):
            path=root/'raw'/folder/f'{prefix}{idx:03d}.csv'
            with path.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.reader(f)
                heads=next(reader)
                values=np.array(list(reader),dtype=np.float64)
            assert values.shape==(n,len(heads)) and np.isfinite(values).all(),path
            assert np.array_equal(values[:,1],np.arange(n)),path
            buf.append(values)
        mat=dict(zip(heads,np.vstack(buf).T))
        np.testing.assert_array_equal(mat['seconds'],ref['seconds'])
        return mat
    def compare(x,y):
        np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)
    first=np.load(root.parent/'analysis/cohorts/data/stream.npz',allow_pickle=False)
    h,m,p,q=[csv_matrix('first_'+kind,'A',first) for kind in ('historical','matched','phase1','phase2')]
    compare(h['full224_score'],first['historical'])
    compare(h['videomae_score'],first['videomae'])
    for k in ['full224','a0']:
        compare((m if k=='full224' else h)[k+'_score'],first[k][:,0])
        compare((p['full224_fold1_score'] if k=='full224' else m['a0_score']),first[k][:,1])
        for i in (2,3,4):
            compare((p if i==2 else q)[f'{k}_fold{i}_score'],first[k][:,i])
    print('Cohort A: 160 CSV files -> 13,448 aligned windows and 12 series',flush=True)
    second=np.load(root.parent/'analysis/cohorts/data/second.npz',allow_pickle=False)
    rec=[]; start=0
    for j,n in enumerate(second['windows']):
        section=slice(start,start+n)
        start+=n
        times=second['seconds'][section].tolist()
        intervals=[(a,b) for i,a,b in second['events'] if i==j]
        duration=second['duration'][j]
        rec.append(Recording(section,times,duration,intervals,duration-sum(b-a for a,b in intervals)))
    count=np.load(root.parent/'analysis/interactions/counts.npz',allow_pickle=False)
    compare(count['events'],[len(r.events) for r in rec])
    compare(count['seconds'],[r.background for r in rec])
    def within(r,x):
        y=np.array([any(a<=t<b for a,b in r.events) for t in r.times])
        n=y.sum()
        assert 0<n<len(y)
        return 100*(rankdata(x[r.windows])[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
    for cond,folder in enumerate(('original','px48')):
        mat=csv_matrix(folder,'B',second)
        if cond==0:
            end=mat['window_end_frame']
        compare(end,mat['window_end_frame'])
        for model,k in enumerate(['full224','a0']):
            for fold in range(5):
                scores=mat[f'{k}_fold{fold}_score']
                if cond==0:
                    compare(scores,second[k][:,fold])
                data=policy(rec,scores,R3D)
                compare(data[:,0],count['found'][cond,model,fold])
                compare(data[:,1],count['starts'][cond,model,fold])
                compare([within(r,scores) for r in rec if r.events],count['auc'][cond,model,fold])
    compare(count['auc'],np.load(root.parent/'analysis/paired_ubi/paired_inputs.npz')['auc'])
    print('Cohort B: 132 CSV files -> 14,330 matched windows per condition, 115 events, all five pairs verified',flush=True)
if __name__=='__main__':
    audit()
