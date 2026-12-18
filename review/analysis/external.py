"""Exploratory transport audit. CPU only. Read analysis_notes.md for estimands."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
from clip_sensitivity import checked
from stream import recordings, smooth, alerts, starts, R3D, PAIR


def ranking(rs, raw, weight, half=False):
    # Compute concordant positive/negative pairs for every recording pair.
    # W[i,j] is the number of wins for positives in i vs negatives in j,
    # with half credit for equal scores. Resampling never splits recordings.
    positive = []
    negative = []
    for r in rs:
        z = raw[r.windows]
        m = np.array([any(a <= v < b for a,b in r.events) for v in r.times])
        if half:
            m = np.array([sum(max(0, min(v,b)-max(v-2,a)) for a,b in r.events)>=1-1e-9 for v in r.times])
        positive.append(z[m])
        negative.append(np.sort(z[~m]))
    wins = np.zeros((len(rs), len(rs)))
    den = np.outer(list(map(len,positive)), list(map(len,negative)))
    for i,p in enumerate(positive):
        for j,n in enumerate(negative):
            wins[i,j] = .5*(np.searchsorted(n,p,'left').sum()+np.searchsorted(n,p,'right').sum())
    mixed = np.diag(den)>0
    included = np.array([bool(r.events) for r in rs])
    def pooled(w):
        return ((w @ wins)*w).sum(axis=1) / ((w @ den)*w).sum(axis=1)
    within = np.diag(wins)[mixed] / np.diag(den)[mixed]
    assert mixed.sum()==int(included.sum())
    w = weight[:,mixed]
    return np.array([pooled(weight), pooled(weight*included), (w @ within)/w.sum(1)])*100


def policy(rs, raw, rule):
    out = []
    for r in rs:
        spans = alerts(r,smooth(raw[r.windows]),rule)
        hits, false = starts(r.events,spans)
        out.append((hits,false))
    return np.array(out,dtype=float)


def report(arr):
    return dict(estimate=float(arr[0]), ci95=np.quantile(arr[1:5001],[.025,.975]).tolist(),
                leave_one_range=[float(arr[5001:].min()),float(arr[5001:].max())])


def main():
    d = checked("stream")
    rs = recordings(d)
    groups = [np.flatnonzero(d['fight']==k) for k in (True,False)]
    rng = np.random.default_rng(42)
    idx = np.column_stack([rng.choice(g,(5000,len(g))) for g in groups])
    w = np.vstack([np.ones(40),[np.bincount(x,minlength=40) for x in idx],1-np.eye(40)])
    duration = d['duration']
    bg = np.array([r.background for r in rs])
    events = np.array([len(r.events) for r in rs])
    positive = np.array([sum(any(a<=t<b for a,b in r.events) for t in r.times) for r in rs])
    assert sum(events)==92 and abs(bg.sum()-5768)<1e-6
    def stats(x):
        return dict(n=len(x),sum=float(sum(x)),min_q1_med_q3_max=np.quantile(x,[0,.25,.5,.75,1]).tolist())
    out = dict(durations_by_class=[stats(duration[g]) for g in groups],
               events_positive=stats(events[groups[0]]),
               event_lengths=stats([b-a for r in rs for a,b in r.events]),
               positive_windows=int(positive.sum()), mixed=int(sum((positive>0)&(positive<d['windows']))))
    full, aug, video = d['full224'],d['a0'],d['videomae'][:,None]
    models = {'Full224':(full,R3D),'A0':(aug,R3D),
              'FV':((full+video)/2,PAIR),'AV':((aug+video)/2,PAIR),
              'historical':(d['historical'][:,None],R3D),
              'historical_pair':((d['historical'][:,None]+video)/2,PAIR)}
    data = {}
    out['policies']={}
    for name,(matrix,rule) in models.items():
        by_fold = np.array([policy(rs,raw,rule) for raw in matrix.T])
        data[name] = by_fold
        avg = by_fold.mean(0)
        strat = [3600*avg[g,1].sum()/bg[g].sum() for g in groups]
        out['policies'][name]=dict(
            found=by_fold[:,:,0].sum(1).tolist(),
            recall=report(100*(w@avg[:,0])/(w@events)),
            false_per_h=report(3600*(w@avg[:,1])/(w@bg)),
            mixture={x:float(x*strat[0]+(1-x)*strat[1]) for x in (0,.1,.25,.5,1.)})
    out['contrasts']={}
    for hi,lo in [('A0','Full224'),('AV','FV'),('historical_pair','historical'),('FV','Full224'),('AV','A0')]:
        dif=data[hi]-data[lo]
        avg=dif.mean(0)
        recall=100*(w@avg[:,0])/(w@events)
        rate=3600*(w@avg[:,1])/(w@bg)
        out['contrasts'][hi+'-'+lo]=dict(delta_pp=report(recall),delta_starts_h=report(rate),
            fold_recall_diff_pp=(100*dif[:,:,0].sum(1)/events.sum()).tolist(),
            fold_rate_diff=(3600*dif[:,:,1].sum(1)/bg.sum()).tolist())
        if hi=='A0':
            # Only the 20 positive recordings contribute to recall.
            jack = recall[5001:][groups[0]]
            df = len(jack)-1
            se = float(np.sqrt(df/len(jack)*sum((jack-jack.mean())**2)))
            diff = float(recall[0])
            out['exploratory_tost'] = dict(jackknife_se_pp=se,df=df,
                ci90_pp=[diff-t.ppf(.95,df)*se,diff+t.ppf(.95,df)*se],
                p_by_symmetric_margin_pp={m:float(max(t.sf((diff+m)/se,df),t.cdf((diff-m)/se,df))) for m in (2,5)})
    out['ranking']={}
    ranks = np.array([[ranking(rs,raw,w) for raw in mat.T] for mat in (full,aug)])
    for i,name in enumerate(('all','fight_recordings','within')):
        b,a=ranks[:,:,i]
        out['ranking'][name]=dict(Full224=report(b.mean(0)),A0=report(a.mean(0)),
             delta_pp=report((a-b).mean(0)),fold_deltas=(a[:,0]-b[:,0]).tolist())
    out['negative_pool_effect'] = {key:report((arr[:,0]-arr[:,1]).mean(0))
                                  for key,arr in zip(['Full224','A0'],ranks)}
    half = np.array([[ranking(rs,raw,w,True) for raw in mat.T] for mat in (full,aug)])
    out['sensitivity_one_second']={}
    for i,name in enumerate(('all','fight_recordings','within')):
        b,a=half[:,:,i]
        out['sensitivity_one_second'][name]=dict(Full224=report(b.mean(0)),A0=report(a.mean(0)),
             delta_pp=report((a-b).mean(0)))
    (Path(__file__).parent/'external.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()

