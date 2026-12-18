"""Post hoc ratio of mean event recalls on the 66-recording replication."""
from pathlib import Path
import json
import numpy as np
from clip_sensitivity import checked
from stream import Recording,R3D
from external import policy

def main():
    d=checked('second')
    rec=[]
    offset=0
    for i,count in enumerate(d['windows']):
        sl=slice(offset,offset+count)
        offset+=count
        events=[(a,b) for j,a,b in d['events'] if j==i]
        dur=d['duration'][i]
        rec.append(Recording(sl,d['seconds'][sl].tolist(),dur,events,dur-sum(b-a for a,b in events)))
    f=np.array([bool(r.events) for r in rec])
    assert len(rec)==66 and f.sum()==33 and sum(len(r.events) for r in rec)==115
    rng=np.random.default_rng(42)
    draw=np.column_stack([rng.choice(g,(5000,len(g))) for g in (np.flatnonzero(f),np.flatnonzero(~f))])
    found=np.array([np.stack([policy(rec,x,R3D) for x in d[key].T])[:,:,0].sum(0) for key in ('full224','a0')])
    assert found.sum(axis=1).tolist()==[126,110]
    counts=found[:,draw].sum(axis=2)
    assert (counts[0]>0).all()
    rr=counts[1]/counts[0]
    out=dict(recall_ratio_A0_over_Full224=float(found[1].sum()/found[0].sum()),ci95=np.quantile(rr,[.025,.975]).tolist(),draws=len(rr))
    (Path(__file__).parent/'effect.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    main()
