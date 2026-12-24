"""120 matched targeted synthetic pairs; preview only, independent of old data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter, resample_poly

from pipeline import BUILD, ROOT, background_reference, istft, stft, wavelet

SEED=202611231
PROFILES=('stationary_tone','changing_broadband','imperfect_narrowband','combined_overlap')
SHAPES=('short_ps','damped_coda','multiple_bursts')
FREQUENCY_BANDS=((40,70),(70,120),(120,190),(190,280),(280,350))


def radiation(rng,family):
    normal=rng.normal(size=3); normal/=np.linalg.norm(normal)
    slip=rng.normal(size=3); slip-=normal*(slip@normal); slip/=np.linalg.norm(slip)
    opening=np.eye(3)+2*np.outer(normal,normal)
    shear=np.outer(slip,normal)+np.outer(normal,slip)
    tensor=(opening,shear,opening+shear,-opening+shear,-opening)[family]
    tensor/=np.linalg.norm(tensor)
    ray=rng.normal(size=3); ray/=np.linalg.norm(ray)
    sensor=rng.normal(size=3); sensor/=np.linalg.norm(sensor)
    radial=ray@tensor@ray
    return float((sensor@ray)*radial),float((sensor@(tensor@ray-radial*ray))*(4000/2300)**3)


def packet(time,onset,frequency,tau,phase,drift):
    elapsed=np.maximum(time-onset,0)
    envelope=(1-np.exp(-elapsed/.008))*np.exp(-elapsed/tau)
    return envelope*np.sin(2*np.pi*(frequency*elapsed+.5*drift*elapsed**2)+phase)*(time>=onset)


def noise_view(profile,parameters,rng,time,clean,force_opposition=False):
    frequency=parameters['noise_frequency_hz']
    drift=parameters['noise_drift_hz_per_s']
    angle=2*np.pi*(frequency*time+.5*drift*(time-.5)**2)
    phase=float(rng.uniform(-np.pi,np.pi))
    if profile=='stationary_tone':
        angle=2*np.pi*frequency*time
    if force_opposition:
        peak=int(np.argmax(np.abs(clean)))
        phase=(np.pi if clean[peak]>0 else 0)-angle[peak]
    tone=np.cos(angle+phase)
    envelope=np.exp(.65*np.sin(2*np.pi*parameters['modulation_hz']*time+rng.uniform(-np.pi,np.pi))
        +.3*np.sin(2*np.pi*.7*time+rng.uniform(-np.pi,np.pi)))
    rho=parameters['ar1_rho']
    colored=lfilter([1],[1,-rho],rng.standard_normal(len(time)+2048))[2048:]
    colored/=np.sqrt(np.mean(colored**2))
    second=np.cos(2*np.pi*(parameters['second_frequency_hz']*time-.15*drift*(time-.5)**2)+rng.uniform(-np.pi,np.pi))
    if profile=='stationary_tone':
        noise=tone
    elif profile=='changing_broadband':
        noise=envelope*colored
    elif profile=='imperfect_narrowband':
        noise=envelope*(.9*tone+.45*second)+.20*colored
    else:
        noise=envelope*(.7*colored+.9*tone+.4*second)
    noise-=noise.mean()
    noise/=np.sqrt(np.mean(noise**2))
    # Independent random polarity for target views makes their conditional
    # mean exactly zero by sign symmetry, including empirical RMS scaling.
    if not force_opposition:
        noise*=rng.choice((-1.,1.))
    return noise


def generate_preview():
    rng=np.random.default_rng(SEED)
    time=np.arange(4000)/4000
    inputs,targets,truths,scales,metadata=[],[],[],[],[]
    for realization in range(5):
        p_amplitude,s_amplitude=radiation(rng,realization)
        frequency=float(rng.uniform(*FREQUENCY_BANDS[realization]))
        shear_frequency=.8*frequency
        onset=float(rng.uniform(.28,.40))
        distance=float(rng.uniform(300,700))
        shear_onset=onset+distance*(1/2300-1/4000)
        tau=float(rng.uniform(.055,.13))
        phase=float(rng.uniform(-np.pi,np.pi))
        signal_drift=float(rng.uniform(-.1,.1)*frequency)
        damped=p_amplitude*packet(time,onset,frequency,tau,phase,signal_drift)
        damped+=s_amplitude*packet(time,shear_onset,shear_frequency,1.2*tau,phase+.4,.7*signal_drift)
        multiple=damped+.45*np.interp(time-.18,time,damped,left=0,right=0)-.25*np.interp(time-.32,time,damped,left=0,right=0)
        short=p_amplitude*wavelet(time,onset,frequency)+s_amplitude*wavelet(time,shear_onset,shear_frequency)
        dominant=frequency if abs(p_amplitude)>=abs(s_amplitude) else shear_frequency
        parameters={'noise_frequency_hz':dominant,'noise_drift_hz_per_s':float(rng.choice((-1,1))*rng.uniform(4,10)),
            'second_frequency_hz':float(min(460,dominant+rng.uniform(40,90))),
            'modulation_hz':float(rng.uniform(.6,2.0)),'ar1_rho':float(rng.uniform(.60,.93))}
        for shape,high_clean in zip(SHAPES,(short,damped,multiple)):
            clean=resample_poly(high_clean,32,125)
            clean-=clean.mean(); clean/=np.abs(clean).max()
            for profile in PROFILES:
                for snr in (-5,0):
                    n1=noise_view(profile,parameters,rng,time,high_clean,force_opposition=profile=='combined_overlap')
                    n2=noise_view(profile,parameters,rng,time,high_clean)
                    n1=resample_poly(n1,32,125); n1-=n1.mean(); n1/=np.sqrt(np.mean(n1**2))
                    n2=resample_poly(n2,32,125); n2-=n2.mean(); n2/=np.sqrt(np.mean(n2**2))
                    noise_rms=np.sqrt(np.mean(clean**2))*10**(-snr/20)
                    x1=clean+noise_rms*n1; x2=clean+noise_rms*n2
                    scale=np.abs(x1).max()
                    inputs.append(x1/scale); targets.append(x2/scale); truths.append(clean/scale); scales.append(scale)
                    metadata.append({'case':f'targeted_{len(metadata):03d}','realization':realization,
                        'source_family':('tensile','shear','tensile_shear','compressive_shear','compressive')[realization],
                        'shape':shape,'noise_profile':profile,'input_snr_db':snr,'p_frequency_hz':frequency,
                        's_frequency_hz':shear_frequency,'p_onset_s':onset,'s_onset_s':shear_onset,
                        'p_amplitude':p_amplitude,'s_amplitude':s_amplitude,'decay_time_s':tau,
                        'input_primary_phase_opposed_at_clean_peak':profile=='combined_overlap',
                        'active_narrowband_modes':1 if profile=='stationary_tone' else (0 if profile=='changing_broadband' else 2),
                        **parameters,
                        'noise_drift_hz_per_s':parameters['noise_drift_hz_per_s'] if profile in ('imperfect_narrowband','combined_overlap') else 0.,
                        'second_frequency_hz':parameters['second_frequency_hz'] if profile in ('imperfect_narrowband','combined_overlap') else None})
    return {name:np.asarray(value,dtype=np.float32) for name,value in
        (('input',inputs),('independent_target',targets),('clean_for_diagnosis',truths),('shared_scale',scales))},metadata


def main():
    torch.set_num_threads(4)
    public=ROOT/'outputs/targeted_data_preview'
    public.mkdir(exist_ok=True)
    specification={'seed':SEED,'cases':120,'purpose':'matched preview before any new training',
        'matrix':'3 waveform shapes x 4 noise profiles x 2 SNR levels x 5 source realizations',
        'native_grid_hz':4000,'model_grid_hz':1024,'duration_s':1,
        'p_frequency_bands_hz':FREQUENCY_BANDS,
        'frequency_sampling':'one draw per band in this small preview; source family and frequency randomized independently in a future training generator',
        'physical_source':'same five moment-tensor radiation families and P/S travel-time relationship as current simulator',
        'waveforms':{'short_ps':'existing short Ricker P/S control','damped_coda':'causal damped P/S packets; tau 0.055-0.13 s',
            'multiple_bursts':'damped packets plus delayed 0.18/0.32 s copies, gains +0.45/-0.25'},
        'noise_profiles':{'stationary_tone':'single fixed tone control',
            'changing_broadband':'AR(1) colored noise with smooth time-varying amplitude',
            'imperfect_narrowband':'two drifting modes plus colored noise and amplitude modulation',
            'combined_overlap':'time-varying colored noise plus two modes; primary input mode phase opposed at event peak'},
        'target_information':'fresh independent noise realization of the same known simulated latent event; target random polarity guarantees zero conditional mean',
        'normalization':'one input-peak scale shared by input, target and latent; targets are allowed outside [-1,1]',
        'empirical_background_clips_used':False,'training_run_started':False,
        'old_validation_or_challenge_reused_for_training':False,
        'parameter_status':'targeted coverage values, not estimates of the actual source parameters'}
    (public/'design.json').write_text(json.dumps(specification,ensure_ascii=False,indent=2),encoding='utf-8')
    arrays,metadata=generate_preview()
    x,clean=arrays['input'],arrays['clean_for_diagnosis']
    tensor=torch.from_numpy(x)
    background,_=background_reference(tensor,stft(tensor))
    reference=istft(stft(tensor)-stft(background)).numpy()
    before=np.mean((x-clean).astype(float)**2,axis=1)
    after=np.mean((reference-clean).astype(float)**2,axis=1)
    snri=10*np.log10(before/after)
    for i,row in enumerate(metadata):
        observed=10*np.log10(np.mean(clean[i].astype(float)**2)/before[i])
        assert abs(observed-row['input_snr_db'])<1e-5
        row['pre_network_background_SNRI_db']=float(snri[i])
        row['pre_network_error_fraction']=float(after[i]/before[i])
        row['pre_network_removed_signal_projection']=float(np.dot(background[i].numpy().astype(float),clean[i])/np.dot(clean[i].astype(float),clean[i]))
    coverage=[]
    for shape in SHAPES:
        for profile in PROFILES:
            indices=[i for i,row in enumerate(metadata) if row['shape']==shape and row['noise_profile']==profile]
            coverage.append({'shape':shape,'noise_profile':profile,'count':len(indices),
                'background_SNRI_median_db':float(np.median(snri[indices])),
                'post_background_error_fraction_median':float(np.median(after[indices]/before[indices])),
                'records_post_background_error_below_one_percent':int((after[indices]/before[indices]<.01).sum())})
    for shape in SHAPES:
        for realization in range(5):
            indices=[i for i,row in enumerate(metadata) if row['shape']==shape and row['realization']==realization]
            restored=clean[indices]*arrays['shared_scale'][indices,None]
            assert np.max(np.abs(restored-restored[0]))<3e-7
    assert all(np.isfinite(value).all() for value in arrays.values())
    assert abs(np.abs(x).max()-1)<1e-7
    np.savez_compressed(BUILD/'targeted_data_preview.npz',**arrays,background_removed=reference)
    (public/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={'specification':specification,'coverage':coverage,'checks':{'input_snr_error_below_db':1e-5,
        'matched_clean_event_restoration_max_error_below':3e-7,'finite':True,'input_peak':1,
        'target_uses_input_scale':True,'target_max_abs':float(np.abs(arrays['independent_target']).max()),
        'independent_noise_zero_mean_reason':'independent random sign on the entire target noise; RMS normalization is even under sign reversal'}}
    (public/'checks_and_coverage.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(coverage,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
