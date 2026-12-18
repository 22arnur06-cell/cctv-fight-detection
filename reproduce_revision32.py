"""Rebuild the empirical tables from the archived predictions and validate the new intervals."""
from pathlib import Path
import argparse,json,subprocess,sys,tempfile,os
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT
R32=ROOT/'supplement'/'r32'
def run(script,*args):
    subprocess.run([sys.executable,'-X','utf8',str(script),*map(str,args)],cwd=ROOT,
                   env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"),check=True)
def compare(x,y):
    if isinstance(x,dict):
        if x.keys()!=y.keys():raise ValueError("Keys do not match")
        for k in x: compare(x[k],y[k])
    else:np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,help='New file for tables II through VIII')
    p.add_argument('--quick',action='store_true',help='Use the short verification of the previous revision')
    p.add_argument('--refit-only',action='store_true',help='Only rerun the additional analysis, using the verified previous tables')
    a=p.parse_args()
    if not __debug__ or (a.out and a.out.exists()):p.error('Enable assertions and choose a new output path')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        prev=Path(tmp)/'prev.json'
        if a.refit_only:prev=R32/'tables31.json'
        else:run(BASE/'reproduce_revision31.py',*(['--quick'] if a.quick else []),'--out',prev)
        tab=json.loads(prev.read_bytes())
        if tab!=json.loads((R32/'tables31.json').read_bytes()):raise ValueError("Base tables differ")
        ref=Path(tmp)/'refit.json'
        run(R32/'refit_cutoffs.py',BASE,'--out',ref)
        res=json.loads(ref.read_bytes())
        compare(res,json.loads((R32/'refit.json').read_bytes()))
        for row in tab['VIII']:
            block=res['results'][{'Original':'original','48 px':'px48'}[row[0]]][row[1]]
            vals=[f"{block[m][k]['estimate']:.2f}" for m in ('full224','a0') for k in ('recall_pct','false_per_h')]
            if row[2:]!=vals:raise ValueError("Held-out means differ")
            delta=block['delta']['recall_pct']
            lo,hi=delta['refit95']
            row.append(f"{delta['estimate']:.2f} [{lo:.2f},{hi:.2f}]")
        if tab!=json.loads((R32/'tables32.json').read_bytes()):raise ValueError("Revision 32 mismatch")
        if a.out:
            with a.out.open('x',encoding='utf8') as f:json.dump(tab,f,indent=2)
        print("PASS Revision 32. All four paired transfer intervals and point estimates match.")
if __name__=='__main__':main()
