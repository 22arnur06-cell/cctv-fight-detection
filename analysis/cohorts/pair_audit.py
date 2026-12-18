"""Post hoc composition audit for both UBI cohorts. Uses the numeric replay arrays only."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
data=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
checks=json.loads((data/'checksums.json').read_text())
def auc(p,n):
    a=np.sort(n)
    return (np.searchsorted(a,p,'left').sum()+np.searchsorted(a,p,'right').sum())/(2.*len(p)*len(n))
out={}
for name,n,events in [('stream',40,92),('second',66,115)]:
    f='data/'+name+'.npz'
    assert hashlib.sha256((data/f).read_bytes()).hexdigest()==checks[f]
    z=np.load(data/f,allow_pickle=False)
    idx=np.repeat(np.arange(n),z['windows'])
    t=z['seconds']
    y=np.zeros(len(t),dtype=bool)
    assert len(z['events'])==events
    for i,start,stop in z['events']: y|=(idx==i)&(start<=t)&(t<stop)
    npos=np.bincount(idx[y],minlength=n)
    nneg=np.bincount(idx[~y],minlength=n)
    assert ((npos==0)|(nneg==0)).sum()==n//2
    ordinary=npos[idx]==0
    inside=int(npos@nneg)
    total=int(npos.sum()*nneg.sum())
    lam=ordinary.sum()/nneg.sum()
    details=dict(recordings=n,positive_windows=int(npos.sum()),negative_windows=int(nneg.sum()),same_record_pairs=inside,all_pairs=total,same_record_percent=100*inside/total,ordinary_share_negative=100*lam)
    for k in ['full224','a0']:
        per=[]
        for score in z[k].T:
            p=score[y]
            pooled=auc(p,score[~y])
            fn=auc(p,score[(~y)&(~ordinary)])
            nn=auc(p,score[ordinary])
            assert abs(pooled-((1-lam)*fn+lam*nn))<1.e-12
            a=[auc(score[y&(idx==i)],score[(~y)&(idx==i)]) for i in np.flatnonzero(npos)]
            weights=(npos*nneg)[npos>0]
            pp=np.average(a,weights=weights)
            cross=(pooled*total-pp*inside)/(total-inside)
            per.append([pooled,fn,nn,pooled-fn,np.mean(a),pp,cross])
        details[k]={key:100*float(val) for key,val in zip(['pooled','fight_record_pool','ordinary_negatives_only','change_pp','equal_record','same_record_pair_weighted','cross_record'],np.mean(per,axis=0))}
    assert round(details['full224']['pooled'],2)==(73.06 if n==40 else 64.41)
    assert round(details['full224']['change_pp'],2)==(15.41 if n==40 else 7.26)
    out[name]=details
raw=json.dumps(out,indent=2)+'\n'
(Path(__file__).parent/'pair_audit.json').write_text(raw)
print(raw)
