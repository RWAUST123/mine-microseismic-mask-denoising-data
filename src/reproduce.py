"""Run waveform reconstruction and reproduce quantitative comparisons."""
import argparse
from pathlib import Path
import numpy as np
import torch
from pipeline import stft, istft, background_reference, complex_output, SEED
from mask_refinement import mask_features, predict_mask
from mask_chain_network import initialize_chain_model
from waveform_regions import waveform_regions

ROOT = Path(__file__).resolve().parents[1]

@torch.no_grad()
def denoise(x, device):
    if x.ndim != 2 or x.shape[1]!=1024 or not np.isfinite(x).all():
        raise ValueError("Expected finite [records,1024] input at 1024 Hz")
    net=initialize_chain_model(device,SEED,'direct_mask_adfr')
    net.load_state_dict(torch.load(ROOT/'models'/'weights.pt',weights_only=True,map_location=device))
    net.eval()
    y=[]
    for chunk in np.array_split(x,range(512,len(x),512)):
        s=torch.tensor(chunk,dtype=torch.float32)
        obs=stft(s)
        bg,raw=background_reference(s,obs)
        res=stft(istft(obs-stft(bg)))
        q=res.abs().square()
        hint=(q-q.median(-1,keepdim=True).values).clamp_min(0)/(q+1e-8)
        g,l,state=mask_features(res,hint,raw)
        pack={k:v.to(device) for k,v in dict(x=s,residual=res,global_input=g,local_input=l,state=state).items()}
        with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
            out=predict_mask(net,pack,slice(None))
        y.append(istft(complex_output(out)).cpu().numpy())
    return np.concatenate(y)

def stats(y,s,x):
    err=(y-s)**2
    a=y-y.mean(1,keepdims=True)
    b=s-s.mean(1,keepdims=True)
    wcc=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
    snri=10*np.log10(((x-s)**2).sum(1)/err.sum(1))
    peak=100*np.abs(np.abs(y).max(1)/np.abs(s).max(1)-1)
    mask=waveform_regions(s)['tail']
    ok=mask.any(1)
    tail=(err*mask).sum(1)[ok]/mask.sum(1)[ok]
    return np.array([err.mean(),wcc.mean(),snri.mean(),np.median(peak),tail.mean()])

def timing():
    e=np.abs(np.load(ROOT/'evaluation'/'timing_errors_ms.npy'))
    z=e[(e<=500).all(1)]
    assert len(z)==259
    print('Matched traces:',len(z),'of',len(e),'MAE, MedAE, 10 ms %, 20 ms %')
    print(np.round(np.column_stack((z.mean(0),np.median(z,0),100*(z<=10).mean(0),100*(z<=20).mean(0))),2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--data',type=Path)
    p.add_argument('--input',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    if args.input:
        x=np.load(args.input,allow_pickle=False)
        x = x.astype(np.float64)
        x -= x.mean(axis=1,keepdims=True)
        scale=np.maximum(np.abs(x).max(1,keepdims=True),1e-30)
        y=denoise(x/scale,args.device)*scale
    else:
        d=np.load(args.data/'synthetic/synthetic_test.npz' if args.data else ROOT/'examples'/'example.npz')
        x,s=d['input'],d['clean'].astype(float)
        y=denoise(x,args.device)
        print('Rows',len(y),'MSE, WCC, SNRI, peak error %, post-peak MSE')
        print('Recomputed',stats(y,s,x))
        for k in d.files:
            if k not in ['input','clean']:print(k,stats(d[k],s,x))
        diff=np.sqrt(np.mean((y-d['proposed'])**2))
        print('RMS difference from archived predictions:',diff)
        assert np.isfinite(diff) and diff<0.01
        timing()
        if args.data:
            import json
            meta = json.loads((args.data/'synthetic/test_metadata.json').read_text(encoding='utf-8'))['metadata']
            assert len(meta) == len(s) == 600
            for label, key in [('Mixed noise','basic'),('Varying background','background_reliability'),('Near-frequency interference','predictable_carrier_residual')]:
                idx=np.array([row['block']==key for row in meta])
                assert idx.sum()==200
                for method in ['direct_mask','proposed']:
                    a=stats(d[method][idx],s[idx],x[idx])
                    print(label,method,'MSE x 1000, WCC, post-peak MSE x 1000',a[0]*1000,a[1],a[4]*1000)
    if args.output:
        with args.output.open('xb') as f:np.save(f,y)
