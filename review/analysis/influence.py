"""Exploratory recording-level and exposure-weighted summaries, no model fitting."""
from pathlib import Path
import json
import numpy as np
from stream import Recording,R3D
from external import policy
from clip_sensitivity import checked
root=Path(__file__).resolve().parent
def counts(name):
    d=checked(name)
    rec=[];offset=0
    for i,count in enumerate(d['windows']):
        w=slice(offset,offset+count);offset+=count
        events=[(a,b) for j,a,b in d['events'] if j==i]
        dur=d['duration'][i]
        rec.append(Recording(w,d['seconds'][w].tolist(),dur,events,dur-sum(b-a for a,b in events)))
    events=np.array([len(r.events) for r in rec])
    bg=np.array([r.background for r in rec])
    raw=np.stack([np.stack([policy(rec,x,R3D) for x in d[k].T]).sum(0) for k in ('full224','a0')],axis=1)
    return events,bg,raw[:,:,0],raw[:,:,1]
def draw(events,rng):
    groups=[np.flatnonzero(m) for m in (events>0, events==0)]
    picks=np.column_stack([rng.choice(g,(5000,len(g))) for g in groups])
    return np.vstack((np.ones(len(events)),[np.bincount(x,minlength=len(events)) for x in picks]))
def report(v):
    return {k:dict(estimate=float(a[0]),ci95=np.quantile(a[1:],[.025,.975]).tolist())
           for k,a in zip(('Full224','A0','delta'),(v[:,0],v[:,1],v[:,1]-v[:,0]))}
def describe(data):
    j,b,h,f=data
    w=draw(j,np.random.default_rng(42))
    n=j==0
    assert (b[n]>0).all()
    z=w[:,n]
    return dict(n=len(b),ordinary=int(n.sum()),events=int(j.sum()),seconds_bg=float(b.sum()),
       ordinary_s=float(b[n].sum()),ordinary_starts_sum5=f[n].sum(0).tolist(),
       all_starts_sum5=f.sum(0).tolist(),
       all_background=report((w@f)*720/(w@b[:,None])),
       ordinary_by_time=report((z@f[n])*720/(z@b[n,None])),
       ordinary_by_record=report(z@(720*f[n]/b[n,None])/z.sum(1,keepdims=True)),
       ordinary_nonzero=(f[n]>0).sum(0).tolist(),
       recall=report(20*(w@h)/(w@j[:,None])))
def run():
    x=counts('stream');y=counts('second')
    k,=np.flatnonzero((y[0]==0)&(y[1]==1184.0))
    assert list(y[3][k])==[207,250]
    omit=tuple(np.delete(a,k,axis=0) for a in y)
    r={label:describe(d) for label,d in [('initial',x),('replication',y),('omission',omit)]}
    rng=np.random.default_rng(42)
    a,b=draw(x[0],rng),draw(y[0],rng)
    h=a@x[2]+b@y[2];j=a@x[0]+b@y[0]
    r['descriptive_combined']=report(20*h/j[:,None])
    assert j[0]==207 and h[0].tolist()==[237,221]
    assert r['replication']['ordinary_starts_sum5']==[221,257]
    assert r['omission']['ordinary_starts_sum5']==[14,7]
    (root/'influence.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    return r
if __name__=='__main__':
    for name,row in run().items():
        print(name)
        for key,v in row.items():
            if isinstance(v,dict) and 'delta' in v:
                print(key,*[round(q['estimate'],3) for q in v.values()],np.round(v['delta']['ci95'],3))
            else:print(key,v)
