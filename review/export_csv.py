"""Export numerical inputs for manual inspection, or verify both exported views."""
import csv
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parent
def rows_rwf():
    yield ['clip_id','scene_id','fold_id','label','seed','condition','Full224','VideoMAE','A0']
    with np.load(root.parent/'analysis/cohorts/data/rwf_development.npz',allow_pickle=False) as data:
        y,g,f,s=(data[k] for k in ('label','scene','fold','scores'))
        assert s.shape==(3,3,5,1588)
        for i in range(len(y)):
            for j,seed in enumerate((42,43,44)):
                for k,cond in enumerate(('Clean','48 px','64 px','96 px','JPEG 35')):
                    yield [f'D{i+1:04d}',g[i],f[i],y[i],seed,cond,*map(float,s[:,j,k,i])]
def rows_ubi():
    yield ['recording_id','duration_seconds','windows','event_count','event_no','start_seconds','end_seconds']
    for key,prefix in [('stream','A'),('second','B')]:
        with np.load(root.parent/f'analysis/cohorts/data/{key}.npz',allow_pickle=False) as data:
            events=data['events']
            for j,(dur,n) in enumerate(zip(data['duration'],data['windows'],strict=True)):
                subset=events[events[:,0]==j]
                row=[f'{prefix}{j+1:03d}',float(dur),int(n),len(subset)]
                if not len(subset):yield [*row,'','','']
                for index,(_,a,b) in enumerate(subset,1):yield [*row,index,float(a),float(b)]
def check(write=False):
    for dest,fn in [('RWF_dev.csv',rows_rwf),('UBI_events.csv',rows_ubi)]:
        file=root/'exports'/dest
        if write:
            file.parent.mkdir(exist_ok=True)
            with file.open('x',encoding='utf-8',newline='') as f:csv.writer(f,lineterminator='\n').writerows(fn())
        with file.open(encoding='utf-8',newline='') as f:
            for i,(actual,expected) in enumerate(zip(csv.reader(f),fn(),strict=True)):
                if actual!=list(map(str,expected)):raise ValueError(f'{file.name} row {i+1}')
        print(f'{file.name}: {i} data rows verified')
if __name__=='__main__':check('--write' in sys.argv)
