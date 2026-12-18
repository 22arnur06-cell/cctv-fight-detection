from pathlib import Path
import numpy as np, json
w=Path(__file__).resolve().parent
data=np.load(w/'counts.npz')
ev=data['events']
f=ev>0
assert f.sum()==33 and len(f)==66 and ev.sum()==115
g=np.random.default_rng(42)
ids=np.column_stack([g.choice(np.flatnonzero(flag),(5000,33)) for flag in [f,~f]])
weights=np.vstack([np.ones(66),[np.bincount(b,minlength=66) for b in ids],1-np.eye(66)])
out={}
for name,k,den,s in [('recall','found',ev,100),('false_per_h','starts',data['seconds'],3600),('auc','auc',np.ones(33),1)]:
 m=weights[:,f] if k=='auc' else weights
 v=(data[k]@m.T)*s/(m@den)
 d=v[:,1]-v[:,0]
 def stat(arr):
  x=arr.mean(axis=0)
  mean=x[0]
  ci=lambda alpha:np.quantile(x[1:5001],[alpha/2,1-alpha/2]).tolist()
  spread=lambda a:[float(min(a)),float(max(a))]
  return dict(mean=mean,ci=ci(.05),family=ci(.05/3),folds=arr[:,0].tolist(),omit_fold=spread((5*mean-arr[:,0])/4),omit_video=spread(x[5001:]))
 out[name]=dict(original=stat(d[0]),px48=stat(d[1]),change=stat(d[1]-d[0]))
print(json.dumps(out,indent=2))
