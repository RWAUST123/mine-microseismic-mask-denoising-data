"""A concrete generator prototype for mechanism-specific, coverage-complete data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from pipeline import BUILD,ROOT,wavelet
from targeted_data_preview import radiation,packet

SEED=202611239
BANDS=((40,100),(100,200),(200,300),(300,400),(400,500))
BLOCKS=('basic','background_reliability','predictable_carrier_residual')
SHAPES=('short_ps','damped_coda','multiple_bursts')


def draw_noise(parameters,rng,return_details=False):
    t=np.arange(1024)/1024
    phase=rng.uniform(-np.pi,np.pi)
    tone=np.cos(2*np.pi*parameters['carrier_frequency_hz']*t+phase)
    white=rng.standard_normal(1024)
    block=parameters['block']
    if block=='basic':
        noise=(white,tone,(white+tone)/np.sqrt(2))[parameters['basic_noise_kind']]
    elif block=='background_reliability':
        grid=np.fft.rfftfreq(2048,d=1/1024)
        rho=parameters['color_rho']
        response=(1+rho**2-2*rho*np.cos(2*np.pi*grid/4000))**-.5
        color=np.fft.irfft(np.fft.rfft(rng.standard_normal(2048))*response,n=2048)[:1024]
        envelope=parameters['floor_low']+(parameters['floor_high']-parameters['floor_low'])*t
        if parameters['floor_direction']=='falling':envelope=envelope[::-1]
        noise=envelope*color
    else:
        envelope=1+parameters['modulation_depth']*np.sin(2*np.pi*parameters['modulation_hz']*t+parameters['modulation_phase'])
        angle=2*np.pi*parameters['carrier_frequency_hz']*t+phase
        angle+=parameters['phase_modulation_rad']*np.sin(2*np.pi*.8*t)
        noise=envelope*np.cos(angle)+.12*white
    noise-=noise.mean();noise/=np.sqrt(np.mean(noise**2))
    sign=rng.choice((-1.,1.))
    result=noise*sign
    return (result,float(phase+(np.pi if sign<0 else 0))) if return_details else result


def generate(name,count,seed):
    rng=np.random.default_rng(seed)
    blocks=np.resize(np.arange(3),count);rng.shuffle(blocks)
    shapes=np.resize(np.arange(3),count);rng.shuffle(shapes)
    bands=np.resize(np.arange(5),count);rng.shuffle(bands)
    families=np.resize(np.arange(5),count);rng.shuffle(families)
    time=np.arange(4000)/4000
    inputs,targets,truths,metadata=[],[],[],[]
    for i,(block_index,shape_index,band,family) in enumerate(zip(blocks,shapes,bands,families)):
        block=BLOCKS[block_index];shape=SHAPES[shape_index]
        pa,sa=radiation(rng,int(family))
        frequency=rng.uniform(*BANDS[band]);shear_frequency=rng.uniform(.7,1.)*frequency
        onset=rng.uniform(.28,.50);distance=rng.uniform(300,1000)
        s_onset=onset+distance*(1/2300-1/4000)
        tau=rng.uniform(.055,.13);phase=rng.uniform(-np.pi,np.pi)
        if shape=='short_ps':
            high=pa*wavelet(time,onset,frequency)+sa*wavelet(time,s_onset,shear_frequency)
            if rng.random()<.5:
                delay=rng.uniform(.05,.15);gain=rng.choice((-1,1))*rng.uniform(.15,.35)
                high+=gain*(pa*wavelet(time,onset+delay,frequency)+sa*wavelet(time,s_onset+delay,shear_frequency))
        else:
            high=pa*packet(time,onset,frequency,tau,phase,0)+sa*packet(time,s_onset,shear_frequency,1.2*tau,phase+.4,0)
            if shape=='multiple_bursts':
                high=high+.45*np.interp(time-.18,time,high,left=0,right=0)-.25*np.interp(time-.32,time,high,left=0,right=0)
        clean=resample_poly(high,32,125);clean-=clean.mean();clean/=np.abs(clean).max()
        dominant=frequency if abs(pa)>=abs(sa) else shear_frequency
        carrier=rng.uniform(100,300) if block=='basic' else max(28.,dominant+rng.uniform(-4,4))
        parameters={'block':block,'basic_noise_kind':int(rng.integers(0,3)),
            'carrier_frequency_hz':float(carrier),'color_rho':float(rng.uniform(.4,.9)),
            'floor_low':float(rng.uniform(.4,.8)),'floor_high':float(rng.uniform(1.8,2.4)),
            'floor_direction':'rising' if rng.random()<.5 else 'falling',
            'modulation_depth':float(rng.uniform(.15,.4)),'modulation_hz':float(rng.uniform(.5,1.5)),
            'modulation_phase':float(rng.uniform(-np.pi,np.pi)),'phase_modulation_rad':float(rng.uniform(.1,.25))}
        level=float(rng.uniform(-10,5));noise_rms=np.sqrt(np.mean(clean**2))*10**(-level/20)
        input_noise,input_phase=draw_noise(parameters,rng,return_details=True)
        x=clean+noise_rms*input_noise
        y=clean+noise_rms*draw_noise(parameters,rng)
        scale=np.abs(x).max()
        inputs.append(x/scale);targets.append(y/scale);truths.append(clean/scale)
        peak=int(np.abs(clean).argmax());peak_time=peak/1024
        phase_at_peak=2*np.pi*carrier*peak_time+input_phase+parameters['phase_modulation_rad']*np.sin(2*np.pi*.8*peak_time)
        relative_phase=float(np.angle(np.exp(1j*(phase_at_peak-(0 if clean[peak]>0 else np.pi)))))
        metadata.append({'id':f'{name}_{i:05d}','shape':shape,'source_family':int(family),'frequency_band':int(band),
            'p_frequency_hz':float(frequency),'s_frequency_hz':float(shear_frequency),'p_onset_s':float(onset),
            'source_distance_m':float(distance),'input_snr_db':level,'decay_time_s':float(tau),
            'input_carrier_phase':input_phase,'carrier_relative_phase_at_clean_peak':relative_phase,**parameters})
    arrays={key:np.asarray(value,np.float32) for key,value in (('input',inputs),('independent_target',targets),('clean_for_diagnosis',truths))}
    return arrays,metadata


def main():
    public=ROOT/'outputs/mechanism_targeted_data';public.mkdir(exist_ok=True)
    arrays,meta=generate('mechanism_preview',90,SEED)
    noise=arrays['input']-arrays['clean_for_diagnosis']
    actual=10*np.log10(np.mean(arrays['clean_for_diagnosis'].astype(float)**2,axis=1)/np.mean(noise.astype(float)**2,axis=1))
    expected=np.array([row['input_snr_db'] for row in meta])
    assert np.max(np.abs(actual-expected))<1e-4
    assert all(np.isfinite(value).all() for value in arrays.values())
    np.savez_compressed(BUILD/'mechanism_data_design_preview.npz',**arrays)
    design={'status':'generator prototype plus 90 fresh records; no full training started','seed':SEED,
        'formal_train_records':7000,'formal_validation_records':2000,'formal_train_blocks':{'basic':2334,'background_reliability':2333,'predictable_carrier_residual':2333},
        'waveforms_independent_of_scene_block':True,'frequency_bands_hz':BANDS,'P_onset_s':[.28,.50],
        'source_distance_m':[300,1000],'SNR_db':[-10,5],'P_S_frequency_ratio':[.7,1.],
        'AMGF_contrast':'same global SNR, rising and falling local noise floors; both directions retained',
        'ADFR_contrast':'single globally predictable carrier with limited AM/PM, same-frequency finite event; random input phase in training',
        'paired_diagnostic_conditions':['floor_rising','floor_falling','carrier_aligned','carrier_opposed'],
        'paired_diagnostic_reused_for_training':False,'target_rule':'fresh independently signed noise, shared input scale; clean waveform not a loss label',
        'network_and_loss_changes':False,'metrics':['full MSE','event MSE','tail projection','gamma sensitivity','spectral oracle gap'],
        'prototype_records':len(meta),'prototype_block_counts':{block:sum(row['block']==block for row in meta) for block in BLOCKS},
        'prototype_max_snr_error_db':float(np.max(np.abs(actual-expected))),
        'important_limit':'noise phase coherence is supplied only through the existing estimator; local phase continuity is not an explicit network input'}
    (public/'training_data_design.json').write_text(json.dumps(design,ensure_ascii=False,indent=2),encoding='utf-8')
    (public/'prototype_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(design,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
