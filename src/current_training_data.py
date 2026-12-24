"""Current training data, independent of historical losses and run results."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from pipeline import BUILD,stft,istft,background_reference
from mask_refinement import mask_features
from mask_chain_network import initial_chain_spectrum
from mechanism_data_design import generate
from mechanism_training_data import sample_mechanism_view,noise_kind,PARAMETERS
from training_io import write_json

CACHE=BUILD/'current_training/prepared.pt'
DATA_SEED=202611250
FIELDS=('x','clean','latent_event','reference','raw_state','state','residual','mask','global_input','local_input',
        'noise_rms','noise_kind','noise_parameters','noisy_target')
sample_current_view=sample_mechanism_view


def array_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def generate_split(name,count,seed,monitor_seed):
    arrays,metadata=generate(name,count,seed)
    x=torch.from_numpy(arrays['input']);clean=torch.from_numpy(arrays['clean_for_diagnosis'])
    observed=stft(x);background,raw=background_reference(x,observed)
    reference=istft(observed-stft(background));residual=stft(reference)
    power=residual.abs().square();prior=(power-power.median(-1,keepdim=True).values).clamp_min(0)/(power+1e-8)
    global_input,local_input,state=mask_features(residual,prior,raw)
    levels=torch.tensor([row['input_snr_db'] for row in metadata])
    split=dict(x=x,clean=clean,latent_event=clean,reference=reference,raw_state=raw,state=state,residual=residual,
        mask=prior,global_input=global_input,local_input=local_input,
        noise_rms=clean.square().mean(1).sqrt()*10**(-levels/20),
        noise_kind=torch.tensor([noise_kind(row) for row in metadata]),
        noise_parameters=torch.tensor([[row[key] for key in PARAMETERS] for row in metadata],dtype=torch.float32))
    sampler={key:split[key].cuda() for key in ('latent_event','noise_rms','noise_kind','noise_parameters')}
    generator=torch.Generator(device='cuda').manual_seed(monitor_seed)
    target=torch.zeros_like(sampler['latent_event'])
    for _ in range(16):
        for start in range(0,count,512):
            index=slice(start,start+512)
            target[index]+=sample_current_view(sampler,index,generator)/16
    split['noisy_target']=target.cpu()
    return split,metadata


def build_current_cache(path=CACHE,source_cache=None,smoke=False):
    torch.set_num_threads(4);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data={};metadata={};source=None
    if source_cache is not None:
        source_cache=Path(source_cache)
        old=torch.load(source_cache,map_location='cpu',weights_only=False)
        metadata=json.loads(source_cache.with_name('metadata.json').read_text(encoding='utf-8'))
        data={name:{key:old['data'][name][key] for key in FIELDS} for name in ('train','validation')}
        with source_cache.open('rb') as stream:checksum=hashlib.file_digest(stream,'sha256').hexdigest()
        source={'path':str(source_cache.resolve()),'sha256':checksum,'observation_arrays_changed':False}
        del old
    else:
        for name,count,offset,monitor in (('train',60 if smoke else 7000,0,20261123+300),
                                          ('validation',30 if smoke else 2000,1,20261123+200)):
            data[name],metadata[name]=generate_split('current_'+name,count,DATA_SEED+offset,monitor)
    protocol={'format':'current_independent_views_v1','source_grid_hz':4000,'input_grid_hz':1024,
        'data_seed':DATA_SEED,'source_import':source,'records':{k:len(v['x']) for k,v in data.items()},
        'signal_and_noise_design':'existing basic/background-reliability/predictable-carrier blocks',
        'normalization':'shared observed-input peak scale; no independent target peak normalization',
        'target_condition':'independent random polarity gives E[n2|s,x1]=0',
        'monitoring_views':16,'clean_role':'simulation and evaluation only',
        'input_sha256':{name:array_sha(split['x']) for name,split in data.items()},
        'latent_sha256':{name:array_sha(split['latent_event']) for name,split in data.items()}}
    torch.save({'data':data,'protocol':protocol},path)
    write_json(path.with_name('metadata.json'),metadata);write_json(path.with_name('protocol.json'),protocol)
    print(json.dumps({'prepared':str(path),'protocol':protocol},ensure_ascii=False),flush=True)


def prepare_current_data(device='cuda',smoke=False,cache_path=None):
    path=Path(cache_path) if cache_path else CACHE
    payload=torch.load(path,map_location='cpu',weights_only=False)
    data={name:{key:value[:(60 if name=='train' else 30)] if smoke else value
        for key,value in payload['data'][name].items()} for name in ('train','validation')}
    data={name:{key:value.to(device) for key,value in split.items()} for name,split in data.items()}
    for split in data.values():split['initial']=initial_chain_spectrum(split['residual'])
    return data,{},payload['protocol']


def freeze_test(path,count=600,seed=202611260):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays,metadata=generate('frozen_current_test',count,seed)
    np.savez_compressed(path,x=arrays['input'],clean=arrays['clean_for_diagnosis'])
    write_json(path.with_suffix('.json'),{'seed':seed,'records':count,'metadata':metadata,
        'role':'held-out final evaluation only; not loaded by the training entry',
        'source_grid_hz':4000,'input_grid_hz':1024,'model_evaluation_performed':False,
        'input_sha256':hashlib.sha256(arrays['input'].tobytes()).hexdigest(),
        'clean_sha256':hashlib.sha256(arrays['clean_for_diagnosis'].tobytes()).hexdigest()})
    print(f'Frozen {count} test records without model evaluation: {path}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,default=CACHE)
    parser.add_argument('--source-cache',type=Path);parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--freeze-test',type=Path)
    args=parser.parse_args()
    if args.freeze_test:freeze_test(args.freeze_test)
    else:build_current_cache(args.cache,args.source_cache,args.smoke)
