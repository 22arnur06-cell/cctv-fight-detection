"""Scene-cluster percentile intervals for Table III, conditional on the three fitted seeds."""
import numpy as np
from pathlib import Path
import json,csv
from rwf import roc,CONDITIONS
from clip_sensitivity import checked
root=Path(__file__).resolve().parent
def main():
    d=checked("rwf_development")
    label,scores,scene=[d[k] for k in ('label','scores','scene')]
    rng=np.random.default_rng(42);n=int(scene.max())+1
    w=np.ones((5001,n),dtype=np.int16)
    for row in w[1:]:
        row[:]=np.bincount(rng.integers(n,size=n),minlength=n)
    keys=['Full224','A0','VideoMAE','Full224 + V','A0 + V']
    metrics=['macro-F1','AUROC','R5']
    rows=[]; ref=json.loads((root/'expected_revision.json').read_bytes())['III']
    def save(condition,key,values,kind):
        for metric,arr in zip(metrics,values):
            lo,hi=np.quantile(arr[1:],[.025,.975])
            rows.append([condition,key,metric,kind,*(f'{v:.8f}' for v in (arr[0],lo,hi))])
    for i,c in enumerate(CONDITIONS):
        if i==5:
            y,g=np.repeat(label,4),np.repeat(scene,4)
            r=scores[:,:,1:].transpose(0,1,3,2).reshape(3,3,-1)
        else:y,g,r=label,scene,scores[:,:,i]
        f,v,a=r
        out=[]
        for m,model in enumerate([f,a,v,(f+v)/2,(a+v)/2]):
            per=[]
            for s in model:
                auc,rec=roc(y,s,g,w)
                tab=np.bincount(4*g.astype(int)+2*y.astype(int)+(s>=.5),minlength=4*n).reshape(n,4)
                tn,fp,fn,tp=(w.astype(float)@tab).T
                f1=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)
                per.append([f1,auc,rec])
            z=np.mean(per,axis=0)*100
            assert [f'{t:.2f}' for t in z[:,0]]==ref[i][1+3*m:4+3*m]
            out.append(z);save(c,keys[m],z,'percent')
        for hi,lo in [(1,0),(3,0),(3,2),(4,1),(4,2),(4,3)]:
            save(c,keys[hi]+' minus '+keys[lo],out[hi]-out[lo],'points')
        if i==0:clean=np.asarray(out)
        if i==1:
            for j in (0,2):
                save('48 px minus clean',keys[j],out[j]-clean[j],'points')
        print('III',c,flush=True)
    with (root/'table_III_intervals.csv').open('w',newline='',encoding='utf8') as fp:
        wr=csv.writer(fp,lineterminator='\n');wr.writerow(['condition','model_or_contrast','metric','unit','estimate','lo95','hi95']);wr.writerows(rows)
if __name__=='__main__':main()

