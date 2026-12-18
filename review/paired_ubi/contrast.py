from pathlib import Path
import numpy as np,json
def contrast(z):
 a=z['auc']
 assert a.shape==(2,2,5,33) and np.isfinite(a).all() and a.min()>=0 and a.max()<=100
 rng=np.random.default_rng(42)
 ids=rng.choice(33,(5000,33),replace=True)
 def est(x):
  draws=x.mean(0)[ids].mean(1)
  return dict(mean=float(x.mean()),ci=np.quantile(draws,[.025,.975]).tolist(),folds=x.mean(1).tolist())
 out={}
 for k,x in zip(['original','px48'],a):
  out[k]=dict(Full224=est(x[0]),A0=est(x[1]),delta=est(x[1]-x[0]))
 out['interaction']=est((a[1,1]-a[1,0])-(a[0,1]-a[0,0]))
 return out
if __name__=='__main__':
 print(json.dumps(contrast(np.load(Path(__file__).with_name('paired_inputs.npz'))),indent=2))
