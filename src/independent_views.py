"""Independent corruptions of the SAME synthetic latent event.

This changes the training information from same-observation pseudo-targets.
Latent events are used by the simulator to create noisy targets, never directly
as optimization targets. Inference still needs one noisy record only.
"""
from __future__ import annotations

import json

import torch

from pipeline import BUILD, FEATURES, LENGTH, SEED, coherence_score, complex_output, flatten, istft, stft
from mask_refinement import mask_features
from selective_temporal_weight import selective_temporal_weight


def sample_noisy_view(split, index, generator):
    event = split['latent_event'][index]
    batch = len(event)
    options = {'device': event.device, 'dtype': event.dtype, 'generator': generator}
    white = torch.randn(batch, LENGTH, **options)
    white -= white.mean(dim=1, keepdim=True)
    white /= white.square().mean(dim=1, keepdim=True).sqrt()
    frequency = 100 + 200 * torch.rand(batch, 1, **options)
    phase = 2 * torch.pi * torch.rand(batch, 1, **options)
    time = torch.arange(LENGTH, device=event.device, dtype=event.dtype) / LENGTH
    tone = torch.cos(2 * torch.pi * frequency * time + phase)
    tone -= tone.mean(dim=1, keepdim=True)
    tone /= tone.square().mean(dim=1, keepdim=True).sqrt()
    kind = split['noise_kind'][index, None]
    noise = torch.where(kind == 0, white, torch.where(kind == 1, tone, (white + tone) / 2 ** .5))
    noise /= noise.square().mean(dim=1, keepdim=True).sqrt()
    return event + split['noise_rms'][index, None] * noise


def prepare_mask_data(device='cuda', validation_views=16, smoke=False):
    payload = torch.load(BUILD / 'prepared.pt', weights_only=False, map_location='cpu')
    metadata = json.loads((BUILD / 'metadata.json').read_text(encoding='utf-8'))
    data = {}
    consistency = {}
    for name in ('train', 'validation'):
        source = payload['data'][name]
        count = (60 if name == 'train' else 30) if smoke else len(source['x'])
        reference = source['reference'][:count]
        residual = stft(reference)
        power = residual.abs().square()
        background = power.median(dim=-1, keepdim=True).values
        mask = (power - background).clamp_min(0) / (power + 1e-8)
        initial = flatten(mask * residual)
        global_input, local_input, state = mask_features(residual, mask, source['state'][:count])
        stable_score = coherence_score(reference)
        original_weight = torch.sigmoid(10 * (stable_score - .2))
        weights, _ = selective_temporal_weight(initial, original_weight)
        latent = source['clean'][:count]
        levels = torch.tensor([row['input_snr'] for row in metadata[name][:count]], dtype=torch.float32)
        noise_rms = latent.square().mean(dim=1).sqrt() * torch.pow(10.0, -levels / 20)
        kind = torch.tensor([('white', 'periodic', 'mixed').index(row['noise_type']) for row in metadata[name][:count]])
        data[name] = {'global_input': global_input, 'local_input': local_input, 'state': state,
            'raw_state': source['state'][:count], 'residual': residual, 'mask': mask, 'initial': initial,
            'reference': reference, 'weights': weights, 'x': source['x'][:count], 'clean': latent,
            'latent_event': latent, 'noise_rms': noise_rms, 'noise_kind': kind}
        consistency[name] = {'records': count, 'initial_spectrum_max_difference_from_frozen_baseline': float((initial - source['target'][:count]).abs().max()),
            'initial_waveform_max_difference_from_frozen_baseline': float((istft(complex_output(initial)) - istft(complex_output(source['target'][:count]))).abs().max()),
            'coherence_accumulation': 'float64_v2', 'old_cached_score_used': False}
        data[name] = {key: value.to(device) for key, value in data[name].items()}
    for name, offset in (('train', 300), ('validation', 200)):
        split = data[name]
        generator = torch.Generator(device=device).manual_seed(SEED + offset)
        target = torch.zeros_like(split['latent_event'])
        for _ in range(validation_views):
            target += sample_noisy_view(split, slice(None), generator) / validation_views
        split['noisy_target'] = target
        split['noisy_target_spectrum'] = flatten(stft(target))
    return data, payload['scales'], {'format': 'residual_mask_independent_views_v1', 'consistency': consistency,
        'training_target': 'fresh independent synthetic corruption each optimization batch',
        'training_curve': 'evaluation on a fixed noisy-view mean, same averaging count as validation; not the stochastic optimization loss',
        'validation_target': f'mean of {validation_views} fixed independent corruptions; shared input-view amplitude scale',
        'synthetic_latent_used_to_generate_noisy_views': True, 'clean_waveform_directly_used_as_loss_target': False,
        'inference_requires_paired_view': False, 'validation_views': validation_views}


def independent_view_terms(output, split, index, scales, noisy_target, target_spectrum=None):
    if target_spectrum is None:
        target_spectrum = flatten(stft(noisy_target))
    spectral = (output.float() - target_spectrum).square().sum(dim=1) / FEATURES / scales['spectral']
    waveform = istft(complex_output(output))
    temporal = (split['weights'][index] * (waveform - noisy_target).square()).mean(dim=1) / scales['temporal']
    return .8 * spectral + .2 * temporal, spectral, temporal, waveform
