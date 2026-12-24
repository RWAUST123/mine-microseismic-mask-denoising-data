"""Recover Table 7, Fig. 12 coordinates and the paired counts from signed pick errors."""
from pathlib import Path
import numpy as np
import argparse
names=['Raw','Band-pass','Stationary wavelet','DeepDenoiser','CDiffSD','Proposed']
def paired():
    errors=np.abs(np.load(Path(__file__).with_name('timing_errors_ms.npy'),allow_pickle=False))
    valid=np.isfinite(errors).all(axis=1) & (errors<=500).all(axis=1)
    x=errors[valid]
    assert x.shape==(259,6)
    print('Matched',len(x),'of',len(errors))
    print('Method, MAE (ms), MedAE (ms), within 10 ms (%), within 20 ms (%)')
    for name,col in zip(names,x.T):
        stats=[col.mean(),np.median(col),100*(col<=10).mean(),100*(col<=20).mean()]
        print(name,*(f'{v:.2f}' for v in stats),sep=', ')
    delta=x[:,-1]-x[:,0]
    counts=[sum(delta<0),sum(delta>0),sum(delta==0)]
    assert counts==[188,26,45]
    print('Smaller, larger, unchanged:',*counts)
    print('Within 10 ms, raw and proposed:', *(x[:,[0,5]]<=10).sum(axis=0))
    return x
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--export',type=Path,help='New directory for paired absolute errors and empirical CDFs')
    args=p.parse_args()
    x=paired()
    if args.export:
        args.export.mkdir(exist_ok=False)
        np.savetxt(args.export/'absolute_errors_ms.csv',x,delimiter=',',header=','.join(names),comments='')
        t=np.unique(np.r_[0,x[x<=40],40])
        np.savetxt(args.export/'cdf.csv',np.column_stack([t,*[(v[:,None]<=t).mean(0) for v in x.T]]),
                   delimiter=',',header='ms,'+','.join(names),comments='')
