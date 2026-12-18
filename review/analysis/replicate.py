"""Recompute both groups of the additional UBI evaluation using anonymous arrays."""
import numpy as np, json
from pathlib import Path
from clip_sensitivity import checked
from stream import Recording,R3D
from external import policy,ranking,report
def cohort(d,omit):
    rec=[];offset=0
    for i,count in enumerate(d['windows']):
        w=slice(offset,offset+count);offset+=count
        if omit and d['old_cache'][i]:continue
        events=[(a,b) for j,a,b in d['events'] if j==i]
        dur=d['duration'][i]
        rec.append(Recording(w,d['seconds'][w].tolist(),dur,events,dur-sum(b-a for a,b in events)))
    k=len(rec);events=np.array([len(r.events) for r in rec]);bg=np.array([r.background for r in rec])
    assert (k,events.sum())==((61,85) if omit else (66,115))
    f=events>0
    rng=np.random.default_rng(42)
    draw=np.column_stack([rng.choice(g,(5000,len(g))) for g in (np.flatnonzero(f),np.flatnonzero(~f))])
    w=np.vstack((np.ones(k),[np.bincount(a,minlength=k) for a in draw],1-np.eye(k)))
    res={};metrics={};data=[]
    for key in ('full224','a0'):
        z=d[key]
        allcounts=np.stack([policy(rec,x,R3D) for x in z.T]).astype(int)
        found,fp=allcounts.sum(0).T
        data.append(found)
        def rate(mask):return 3600*(w@(fp*mask))/(5*(w@(bg*mask)))
        all_auc,only_f,within=np.mean([ranking(rec,x,w) for x in z.T],axis=0)
        metrics[key]=dict(recall_pct=100*(w@found)/(5*(w@events)),false_per_h=rate(np.ones(k)),
            ordinary_per_h=rate(~f),F_background_per_h=rate(f),within_auroc_pct=within,pooled_auroc_pct=all_auc,
            F_auroc_pct=only_f,background_effect_pp=all_auc-only_f)
        major=int(np.argmax(fp*(~f)))
        res[key]=dict(found=allcounts[:,:,0].sum(1).tolist(),large_record_index=major,seconds=float(bg[major]),
          large_record_count=int(fp[major]),total_N=int(fp[~f].sum()),leave_out_N_per_h=float(rate(~f)[5001+major]),
          **{n:report(v) for n,v in metrics[key].items()})
    diff={n:report(metrics['a0'][n]-v) for n,v in metrics['full224'].items()}
    diff['recall_pct']=report(100*(w@(data[1]-data[0]))/(5*(w@events)))
    res['delta']=diff
    return res
def run():
    d=checked('second')
    r={n:cohort(d,j) for j,n in enumerate(['primary','without_old_cache'])}
    (Path(__file__).parent/'replication.json').write_text(json.dumps(r,indent=2)+'\n')
    return r
if __name__=='__main__':run()
