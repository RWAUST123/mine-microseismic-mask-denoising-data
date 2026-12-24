"""Frozen mechanism-data inputs with fresh independent GPU target corruptions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pipeline import BUILD,ROOT,stft,istft,flatten,background_reference,coherence_score
from mask_refinement import mask_features
from selective_temporal_weight import selective_temporal_weight
from mechanism_data_design import generate,BLOCKS,SHAPES,BANDS
from training_io import write_json

CACHE=BUILD/'mechanism_training/prepared.pt'
DATA_SEED=202611250
PARAMETERS=('carrier_frequency_hz','color_rho','floor_low','floor_high','modulation_depth',
            'modulation_hz','modulation_phase','phase_modulation_rad')


def noise_kind(row):
    if row['block']=='basic':return row['basic_noise_kind']
    if row['block']=='background_reliability':return 3 if row['floor_direction']=='rising' else 4
    return 5


def unit_noise(split,index,generator):
    parameters=split['noise_parameters'][index]
    kind=split['noise_kind'][index,None]
    count=len(parameters)
    options={'device':parameters.device,'dtype':torch.float32,'generator':generator}
    time=torch.arange(1024,device=parameters.device,dtype=torch.float32)[None]/1024
    frequency,rho,low,high,depth,modulation,mod_phase,phase_mod=parameters.split(1,dim=1)
    phase=2*torch.pi*torch.rand(count,1,**options)-torch.pi
    white=torch.randn(count,1024,**options)
    tone=torch.cos(2*torch.pi*frequency*time+phase)
    frequency_grid=torch.fft.rfftfreq(2048,d=1/1024,device=parameters.device)[None]
    response=(1+rho.square()-2*rho*torch.cos(2*torch.pi*frequency_grid/4000)).rsqrt()
    color=torch.fft.irfft(torch.fft.rfft(torch.randn(count,2048,**options))*response,n=2048)[:,:1024]
    position=torch.where(kind==4,1023/1024-time,time)
    floor=(low+(high-low)*position)*color
    carrier=(1+depth*torch.sin(2*torch.pi*modulation*time+mod_phase))*torch.cos(
        2*torch.pi*frequency*time+phase+phase_mod*torch.sin(2*torch.pi*.8*time))+.12*white
    mixed=(white+tone)/2**.5
    result=torch.where(kind==0,white,torch.where(kind==1,tone,torch.where(kind==2,mixed,
        torch.where((kind==3)|(kind==4),floor,carrier))))
    result-=result.mean(1,keepdim=True)
    result/=result.square().mean(1,keepdim=True).sqrt()
    sign=torch.where(torch.rand(count,1,**options)<.5,-1.,1.)
    return result*sign


def sample_mechanism_view(split,index,generator):
    return split['latent_event'][index]+split['noise_rms'][index,None]*unit_noise(split,index,generator)


def build_cache(path=CACHE,smoke=False):
    torch.set_num_threads(4)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data={};metadata={};checks={}
    for offset,(name,count) in enumerate((('train',60 if smoke else 7000),('validation',30 if smoke else 2000))):
        arrays,meta=generate('mechanism_'+name,count,DATA_SEED+offset)
        x=torch.from_numpy(arrays['input']);clean=torch.from_numpy(arrays['clean_for_diagnosis'])
        background,raw=background_reference(x,stft(x));reference=istft(stft(x)-stft(background))
        residual=stft(reference);power=residual.abs().square()
        initial_mask=(power-power.median(-1,keepdim=True).values).clamp_min(0)/(power+1e-8)
        initial=flatten(initial_mask*residual)
        global_input,local_input,state=mask_features(residual,initial_mask,raw)
        weights,_=selective_temporal_weight(initial,torch.sigmoid(10*(coherence_score(reference)-.2)))
        levels=torch.tensor([r['input_snr_db'] for r in meta])
        split=dict(x=x,clean=clean,latent_event=clean,reference=reference,raw_state=raw,state=state,residual=residual,
            mask=initial_mask,initial=initial,global_input=global_input,local_input=local_input,weights=weights,
            noise_rms=clean.square().mean(1).sqrt()*10**(-levels/20),noise_kind=torch.tensor([noise_kind(r) for r in meta]),
            noise_parameters=torch.tensor([[r[key] for key in PARAMETERS] for r in meta],dtype=torch.float32))
        gpu={key:split[key].cuda() for key in ('latent_event','noise_rms','noise_kind','noise_parameters')}
        generator=torch.Generator(device='cuda').manual_seed(20261123+(300 if name=='train' else 200))
        target=torch.zeros_like(gpu['latent_event'])
        for _ in range(16):
            for start in range(0,count,512):
                section=slice(start,start+512)
                target[section]+=sample_mechanism_view(gpu,section,generator)/16
        split['noisy_target']=target.cpu();split['noisy_target_spectrum']=flatten(stft(target)).cpu()
        actual=10*torch.log10(clean.square().mean(1)/(x-clean).square().mean(1))
        assert (actual-levels).abs().max()<1e-4
        assert all(torch.isfinite(value).all() for value in split.values())
        signal=stft(clean)
        oracle=((signal*residual.conj()).real/power.clamp_min(1e-12)).clamp(0,1)
        initial_error=(initial_mask*residual-signal).abs().square().mean((1,2))
        oracle_error=(oracle*residual-signal).abs().square().mean((1,2))
        input_error=(x-clean).square().mean(1);remaining=(reference-clean).square().mean(1)
        block_metrics={}
        for block in BLOCKS:
            selected=torch.tensor([r['block']==block for r in meta])
            block_metrics[block]={'records':int(selected.sum()),
                'post_background_error_fraction_median':float((remaining[selected]/input_error[selected]).median()),
                'background_coherence_median':float(raw[selected,4].median()),
                'oracle_vs_initial_spectral_MSE_ratio':float(oracle_error[selected].mean()/initial_error[selected].mean())}
        checks[name]={'records':count,'max_snr_error_db':float((actual-levels).abs().max()),'blocks':block_metrics,
            'background_rising':sum(r['block']=='background_reliability' and r['floor_direction']=='rising' for r in meta),
            'background_falling':sum(r['block']=='background_reliability' and r['floor_direction']=='falling' for r in meta),
            'shape_counts':{shape:sum(r['shape']==shape for r in meta) for shape in SHAPES},
            'frequency_band_counts':{str(i):sum(r['frequency_band']==i for r in meta) for i in range(5)}}
        data[name]=split;metadata[name]=meta
        print(json.dumps({'prepared':name,**checks[name]},ensure_ascii=False),flush=True)
        del gpu,target
    old=json.loads((ROOT/'outputs/local_training_result.json').read_text(encoding='utf-8'))
    protocol={'format':'mechanism_conditioned_independent_views','seed':DATA_SEED,'checks':checks,
        'data_design':'three equally sampled blocks; shapes, source families and frequency bands shuffled independently',
        'source_grid_hz':4000,'input_grid_hz':1024,'P_frequency_bands_hz':BANDS,'P_onset_s':[.28,.50],
        'distance_m':[300,1000],'input_snr_db':[-10,5],'training_target':'fresh independent synthetic noise every batch',
        'zero_mean_target':'independent random polarity; shared input scale; no clipping or target peak normalization',
        'monitoring_target':'same cached mean of 16 independent corruptions for all three models',
        'validation_views':16,'loss_scales_changed':False,'network_changed':False,'prototype_or_paired_cases_reused':False,
        'field_data_used_for_training':False,'old_holdouts_used_for_selection':False,
        'oracle_used_for_training':False,'noise_parameters_or_clean_phase_fed_to_network':False}
    torch.save({'data':data,'scales':old['configuration']['scales'],'protocol':protocol},path)
    write_json(path.with_name('metadata.json'),metadata);write_json(path.with_name('checks.json'),protocol)


def prepare_mechanism_data(device='cuda',smoke=False,cache_path=None):
    path=Path(cache_path) if cache_path else (CACHE.parent/'smoke/prepared.pt' if smoke else CACHE)
    payload=torch.load(path,map_location='cpu',weights_only=False)
    data=payload['data']
    if smoke:
        data={name:{key:value[:(60 if name=='train' else 30)] for key,value in split.items()} for name,split in data.items()}
    return {name:{key:value.to(device) for key,value in split.items()} for name,split in data.items()},payload['scales'],payload['protocol']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--cache',type=Path,default=CACHE)
    a=p.parse_args();build_cache(a.cache,a.smoke)
