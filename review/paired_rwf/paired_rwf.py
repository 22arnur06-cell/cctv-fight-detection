"""Paired statistical contrast for archived development scores. No models or video files."""
from pathlib import Path
import hashlib, json, zipfile, io, sys
from datetime import datetime
import numpy as np
here=Path(__file__).resolve().parent
archive=Path(sys.argv[1]) if len(sys.argv)>1 else here/'Reproduce_External_Validation.zip'
digest=lambda content: hashlib.sha256(content).hexdigest()
with zipfile.ZipFile(archive) as z:
    key='data/rwf_development.npz'
    buf=z.read(key)
    assert digest(buf)==json.loads(z.read('checksums.json'))[key]
    ref=json.loads(z.read('clip_sensitivity.json'))
    with np.load(io.BytesIO(buf),allow_pickle=False) as x:
        y=x['label'].astype(int)
        g=x['scene'].astype(int)
        scores=x['scores'][[0,2],:,:2]
assert scores.shape==(2,3,2,1588) and len(np.unique(g))==753 and g.min()==0 and g.max()==752
assert y.sum()==797 and np.isfinite(scores).all()
# Aggregate within-scene weights for a paired bootstrap. Use the rank definition
# with half-credit for ties, then verify against the archived trapezoidal estimates.
rng=np.random.default_rng(42)
w=np.ones((5001,753),dtype=np.int32)
for i in range(1,len(w)):w[i]=np.bincount(rng.integers(753,size=753),minlength=753)
def auc(s):
    pos=np.flatnonzero(y==1)
    neg=np.flatnonzero(y==0)
    neg=neg[np.argsort(s[neg],kind='stable')]
    left=np.searchsorted(s[neg],s[pos],side='left')
    right=np.searchsorted(s[neg],s[pos],side='right')
    v=[]
    for start in range(0,len(w),128):
        b=w[start:start+128]
        n=b[:,g[neg]]
        p=b[:,g[pos]]
        cumulative=np.cumsum(n,axis=1,dtype=np.int64)
        cumulative=np.column_stack((np.zeros(len(b),dtype='int64'),cumulative))
        wins=((cumulative[:,left]+cumulative[:,right])*p).sum(axis=1)
        denom=2*p.sum(axis=1)*n.sum(axis=1)
        assert (denom>0).all()
        v.extend(100*wins/denom)
    return np.asarray(v)
t=np.array([auc(s) for s in scores.reshape(-1,1588)]).reshape(2,3,2,5001)
d=t[1]-t[0]
for i,name in enumerate(['Clean','48 px']):
    np.testing.assert_allclose(d[:,i,0],ref[name]['AUROC']['seeds_pp'],atol=1e-8,rtol=0)
    np.testing.assert_allclose(np.quantile(d[:,i,1:].mean(axis=0),[.025,.975]),ref[name]['AUROC']['original_5000_95'],atol=1e-8,rtol=0)
def ci(x):
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
u=d[:,1]-d[:,0]
assert np.allclose(u,(t[1,:,1]-t[1,:,0])-(t[0,:,1]-t[0,:,0]))
def summary(v):
    return {str(k):ci(x) for k,x in zip([42,43,44,'mean'],[*v,v.mean(axis=0)])}
r=dict(utc=datetime.now().astimezone().isoformat(),archive_sha256=digest(archive.read_bytes()),data_sha256=digest(buf),script_sha256=digest(Path(__file__).read_bytes()),plan_sha256=digest((here/'Plan_RU.md').read_bytes()),numpy=np.__version__,draws=5000,seed=42,units='percentage points, [estimate, lo95, hi95]',clean=summary(d[:,0]),px48=summary(d[:,1]),interaction=summary(u),Full224_change=summary(t[0,:,1]-t[0,:,0]),A0_change=summary(t[1,:,1]-t[1,:,0]))
(here/'RWF_results.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
