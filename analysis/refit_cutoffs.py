"""Post hoc sensitivity to threshold estimation, using paired UBI-Fights scores.
Usage: python analysis/refit_cutoffs.py . --out new.json
The source folder must contain review/, analysis/ and results/. Run with Python 3.14.
"""
from pathlib import Path
import os,sys,argparse,json
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

def refit(counts, w, events, seconds, budgets, grid):
    # Collapse only rules giving identical hits AND false starts on every recording.
    # Keep the highest threshold among ties. Columns are now decreasing in cutoff.
    vals=counts[:,::-1,:2].astype(np.int32)
    keep=np.sort(np.unique(vals,axis=1,return_index=True)[1])
    c=vals[:,keep].astype(float)
    assert np.array_equal(counts[:,:,:2],counts[:,:,:2].astype(np.int32))
    totals=(w @ c.reshape(len(c),-1)).reshape(len(w),len(keep),2)
    hours=(w @ seconds)/3600
    event_totals=w @ events
    # One more hit takes priority over any possible difference in false starts.
    scale=1+totals[:,:,1].max()
    scores=totals[:,:,0]*scale-totals[:,:,1]
    result=np.zeros((len(budgets),len(w),2))
    cuts=np.zeros((len(budgets),len(c)))
    for i in range(len(c)):
        rows=np.flatnonzero(w[:,i])
        count=w[rows,i,None]
        possible=totals[rows,:,1]-count*c[i,:,1]
        points=scores[rows]-count*(c[i,:,0]*scale-c[i,:,1])
        # Hold out the whole identity, including all bootstrap duplicates.
        train_hours=hours[rows,None]-count*seconds[i]/3600
        assert train_hours.min()>0 and np.all(possible.min(1)==0)
        for j,target in enumerate(budgets):
            idx=np.where(possible<=target*train_hours,points,-np.inf).argmax(1)
            result[j,rows]+=count*c[i,idx]
            cuts[j,i]=grid[::-1][keep[idx[0]]]
            # Independent check on original sample, an ordinary draw and a draw
            # containing duplicated held-out observations. Search all 301 rules.
            for k in {0,1,int(np.argmax(count))}:
                train=w[rows[k]].copy()
                train[i]=0
                h,f=train @ counts[:,:,0],train @ counts[:,:,1]
                ok=np.flatnonzero(f <= target*((train @ seconds)/3600))
                best=max(ok,key=lambda p:(h[p],-f[p],grid[p]))
                assert grid[best]==grid[::-1][keep[idx[k]]]
    result[:,:,0]*=100/event_totals
    result[:,:,1]/=hours
    return result,cuts

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if not __debug__ or args.out.exists():raise ValueError("Use assertions and a new output path")
    supp=args.source.resolve()/"analysis"
    sys.path.insert(0,str(supp))
    import operating_points as op
    old=json.loads((supp.parent/"results"/"operating_points.json").read_bytes())
    records,d,ref=op.inputs()
    ev=ref["events"]
    sec=ref["seconds"]
    rng=np.random.default_rng(42)
    draws=np.column_stack([rng.choice(np.flatnonzero(mask),(5000,33)) for mask in (ev>0,ev==0)])
    w=np.vstack([np.ones(66),[np.bincount(row,minlength=66) for row in draws]])
    out=dict(draws=5000,bootstrap_seed=42,model_seed=42,folds=5,records=66,events=115,results={})
    for t,cond in enumerate(("original","px48")):
        raw=op.raw(cond,records)
        both=[]
        for m,model in enumerate(op.MODELS):
            if t==0: op.close(raw[m].T,d[model])
            folds=[]
            for k,s in enumerate(raw[m]):
                counts=op.grid_counts(records,s,ref,(t,m,k))
                scores,cuts=refit(counts,w,ev,sec,op.BUDGETS,op.GRID)
                for j,b in enumerate(op.BUDGETS):
                    np.testing.assert_array_equal(cuts[j],old["cutoffs"][cond][model][k][str(b)]["held_out_cutoffs"])
                    for v,key in enumerate(["recall_pct","false_per_h"]):
                        op.close(scores[j,0,v],old["estimates"][cond][f"held_{b}"][model][key]["folds"][k])
                folds.append(scores)
                print(cond,model,k,"ok",flush=True)
            both.append(np.mean(folds,axis=0))
        sub={}
        for j,b in enumerate(op.BUDGETS):
            row={}
            for model,matrix in zip(("full224","a0","delta"),[*both,both[1]-both[0]]):
                row[model]={}
                for v,key in enumerate(("recall_pct","false_per_h")):
                    arr=matrix[j,:,v]
                    previous=old["estimates"][cond][f"held_{b}"][model][key]
                    op.close(arr[0],previous["mean"])
                    row[model][key]=dict(estimate=arr[0],refit95=np.quantile(arr[1:],[.025,.975]).tolist(),
                                         fixed_cutoffs95=previous["ci95"],bootstrap_median=np.median(arr[1:]))
            sub[str(b)]=row
            print(cond,b,row["delta"],flush=True)
        out["results"][cond]=sub
    with args.out.open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print("PASS: all 2640 original cutoffs, 5000 paired recording resamples with refitting.")
if __name__=="__main__":main()
