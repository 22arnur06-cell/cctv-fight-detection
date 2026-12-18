"""Exploratory sensitivity to temporal label boundaries on the original 40."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from clip_sensitivity import checked
from stream import recordings

root=Path(__file__).resolve().parent

def auc(y,z):
    a=int(y.sum()); b=len(y)-a
    if not a or not b: raise ValueError('Single class in AUROC comparison')
    return 100*(rankdata(z,axis=0)[y].sum(0)-a*(a+1)/2)/(a*b)

def result(vals,draw):
    fold=vals.mean(axis=0)
    def ci(group):
        avg=group.mean(1)
        return dict(estimate=float(avg.mean()),ci95=np.quantile(avg[draw].mean(axis=1),[.025,.975]).tolist())
    return {k:ci(v) for k,v in zip(['Full224','A0','difference'],[vals[:,:,0],vals[:,:,1],vals[:,:,1]-vals[:,:,0]])} | {'fold_deltas':(fold[:,1]-fold[:,0]).tolist()}

def run():
    d=checked('stream')
    rs=recordings(d)
    allstats={}
    for radius in [None,2,3]:
        before=[];after=[];counts=[];omitted=[]
        for i,r in enumerate(rs):
            if not r.events: continue
            t=np.array(r.times)
            y=np.array([any(a<=x<b for a,b in r.events) for x in t])
            dist=np.abs(t[:,None]-np.ravel(r.events)).min(axis=1)
            mask=dist>radius+1e-9 if radius is not None else np.ones(len(t),bool)
            counts.append([int(mask.sum()),int(y[mask].sum()),int((~mask).sum()),int(y.sum())])
            if len(np.unique(y[mask]))<2:
                omitted.append(i);continue
            z=np.stack([d[k][r.windows] for k in ['full224','a0']],axis=2)
            before.append(auc(y,z))
            after.append(auc(y[mask],z[mask]))
        n=len(before)
        assert len(counts)==20 and n+len(omitted)==20
        idx=np.random.default_rng(42).choice(n,(5000,n),replace=True)
        a,b=np.array(before),np.array(after)
        left,positive,excluded,pos0=map(int,np.sum(counts,axis=0))
        assert pos0==2003
        label='unfiltered' if radius is None else str(radius)
        allstats[label]=dict(eligible=n,excluded_recording_indices=omitted,kept_F_windows=left,kept_positive=positive,
            removed_F_windows=excluded,positive_before=pos0,within=result(b,idx),baseline_same_records=result(a,idx),
            change_after_mask=result(b-a,idx))
    for k,v in [('Full224',56.52),('A0',56.48)]:
        assert round(allstats['unfiltered']['within'][k]['estimate'],2)==v
    (root/'boundary.json').write_text(json.dumps(allstats,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return allstats
if __name__=='__main__':
    for r,p in run().items():print(r,p)

