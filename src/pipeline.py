from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly
from torch import nn

ROOT = Path(__file__).resolve().parent
BUILD = Path(__file__).resolve().parent

from amgf_model import AMGF
from adfr_residual_model import ResidualReferenceADFR

SEED = 20261123
COUNTS = {'train': 7000, 'validation': 2000, 'test': 1000}
FREQUENCIES = 129
FRAMES = 9
LENGTH = 1024
FEATURES = FREQUENCIES * FRAMES


def stft(waveform):
    return torch.stft(waveform, n_fft=256, hop_length=128, window=torch.hann_window(256, device=waveform.device), center=True, return_complex=True)


def istft(spectrum):
    return torch.istft(spectrum, n_fft=256, hop_length=128, window=torch.hann_window(256, device=spectrum.device), center=True, length=LENGTH)


def flatten(spectrum):
    return torch.cat((spectrum.real.flatten(1), spectrum.imag.flatten(1)), dim=1)


def complex_output(vector):
    return torch.complex(vector[:, :FEATURES].float().reshape(-1, FREQUENCIES, FRAMES), vector[:, FEATURES:].float().reshape(-1, FREQUENCIES, FRAMES))


def wavelet(time, onset, frequency):
    coordinate = np.pi * frequency * (time - onset - 1.5 / frequency)
    return (1 - 2 * coordinate ** 2) * np.exp(-coordinate ** 2) * (time >= onset)


def generate_split(split, count, seed):
    rng = np.random.default_rng(seed)
    high_time = np.arange(4000) / 4000
    time = np.arange(LENGTH) / LENGTH
    inputs, truths, metadata = [], [], []
    for index in range(count):
        family = index % 5
        noise_kind = (index // 5) % 3
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        slip = rng.normal(size=3)
        slip -= normal * (slip @ normal)
        slip /= np.linalg.norm(slip)
        opening = np.eye(3) + 2 * np.outer(normal, normal)
        shear = np.outer(slip, normal) + np.outer(normal, slip)
        tensor = (opening, shear, opening + shear, -opening + shear, -opening)[family]
        tensor /= np.linalg.norm(tensor)
        ray = rng.normal(size=3)
        ray /= np.linalg.norm(ray)
        sensor = rng.normal(size=3)
        sensor /= np.linalg.norm(sensor)
        radial = ray @ tensor @ ray
        p_amplitude = (sensor @ ray) * radial
        s_amplitude = (sensor @ (tensor @ ray - radial * ray)) * (4000 / 2300) ** 3
        frequency = rng.uniform(100, 500)
        shear_frequency = max(100.0, rng.uniform(0.7, 1) * frequency)
        onset = rng.uniform(0.35, 0.50)
        distance = rng.uniform(300, 1000)
        shear_onset = onset + distance * (1 / 2300 - 1 / 4000)
        high_clean = p_amplitude * wavelet(high_time, onset, frequency) + s_amplitude * wavelet(high_time, shear_onset, shear_frequency)
        reflection = bool(index % 2)
        reflection_delay = rng.uniform(0.05, 0.15)
        reflection_coefficient = rng.choice((-1, 1)) * rng.uniform(0.15, 0.35)
        if reflection:
            high_clean += reflection_coefficient * (p_amplitude * wavelet(high_time, onset + reflection_delay, frequency) + s_amplitude * wavelet(high_time, shear_onset + reflection_delay, shear_frequency))
        clean = resample_poly(high_clean, 32, 125)
        clean -= clean.mean()
        clean /= np.max(np.abs(clean))
        white = rng.normal(size=LENGTH)
        white -= white.mean()
        white /= np.sqrt(np.mean(white ** 2))
        tone_frequency = frequency if frequency <= 300 and index % 4 == 0 else rng.uniform(100, 300)
        tone = np.cos(2 * np.pi * tone_frequency * time + rng.uniform(-np.pi, np.pi))
        tone -= tone.mean()
        tone /= np.sqrt(np.mean(tone ** 2))
        noise = (white, tone, (white + tone) / np.sqrt(2))[noise_kind]
        requested_snr = rng.uniform(-10, 5)
        noise *= np.sqrt(np.mean(clean ** 2) / (np.mean(noise ** 2) * 10 ** (requested_snr / 10)))
        noisy = clean + noise
        normalization = np.max(np.abs(noisy))
        inputs.append((noisy / normalization).astype(np.float32))
        truths.append((clean / normalization).astype(np.float32))
        metadata.append({'id': f'{split}_{index:05d}', 'source_type': ['tensile', 'shear', 'tensile_shear', 'compressive_shear', 'compressive'][family], 'noise_type': ['white', 'periodic', 'mixed'][noise_kind], 'dominant_frequency': frequency, 'shear_frequency': shear_frequency, 'noise_frequency': tone_frequency, 'input_snr': requested_snr, 'p_onset': onset, 's_onset': shear_onset, 'reflected': reflection, 'p_amplitude': float(p_amplitude), 's_amplitude': float(s_amplitude)})
    return torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(truths)), metadata


def background_reference(waveform, spectrum):
    observed = waveform.numpy().astype(np.float64)
    interior = spectrum.numpy()[:, :, 1:-1]
    frequency_index = 1 + np.argmax(np.median(np.abs(interior) ** 2, axis=-1)[:, 1:-1], axis=1)
    selected = interior[np.arange(len(observed)), frequency_index]
    increments = np.angle(selected[:, 1:] * selected[:, :-1].conj()).astype(np.float64)
    distances = np.abs(np.angle(np.exp(1j * (increments[:, :, None] - increments[:, None, :]))))
    phase = increments[np.arange(len(observed)), np.argmin(distances.sum(axis=-1), axis=-1)]
    expected = 2 * np.pi * frequency_index * 128 / 256
    frequency = frequency_index * 4 + np.angle(np.exp(1j * (phase - expected))) * LENGTH / (2 * np.pi * 128)
    confidence = np.clip(np.median(np.cos(increments - phase[:, None]), axis=1), 0, 1)
    angle = 2 * np.pi * frequency[:, None] * np.arange(LENGTH)[None] / LENGTH
    basis = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    weights = np.ones_like(observed)
    for iteration in range(5):
        normal = np.einsum('bni,bn,bnj->bij', basis, weights, basis)
        rhs = np.einsum('bni,bn,bn->bi', basis, weights, observed)
        coefficient = np.linalg.solve(normal, rhs[..., None])[..., 0]
        if iteration < 4:
            residual = observed - np.einsum('bni,bi->bn', basis, coefficient)
            centered = residual - np.median(residual, axis=1, keepdims=True)
            scale = 1.4826 * np.median(np.abs(centered), axis=1)
            weights = np.minimum(1, (1.345 * np.maximum(scale, np.finfo(float).eps))[:, None] / np.maximum(np.abs(residual), np.finfo(float).eps))
    predicted = confidence[:, None] * np.einsum('bni,bi->bn', basis, coefficient)
    amplitude = np.sqrt((coefficient ** 2).sum(axis=1))
    phase_origin = np.arctan2(-coefficient[:, 1], coefficient[:, 0])
    rms = np.sqrt(np.mean(observed ** 2, axis=1))
    residual = observed - predicted
    state = np.stack((frequency / (LENGTH / 2), amplitude / rms, np.cos(phase_origin), np.sin(phase_origin), confidence, np.sqrt(np.mean(residual ** 2, axis=1)) / rms), axis=1)
    return torch.from_numpy(predicted.astype(np.float32)), torch.from_numpy(state.astype(np.float32))


def coherence_score(waveform):
    original_dtype = waveform.dtype
    waveform = waveform.double()
    batch, length = waveform.shape
    centers = torch.arange(length, device=waveform.device)
    starts = (centers - 64).clamp_min(0)
    score = torch.zeros_like(waveform)
    for lag in range(1, 9):
        left, right = waveform[:, :-lag], waveform[:, lag:]
        ends = (centers + 65).clamp_max(length - lag)
        def interval_sum(values):
            cumulative = torch.cat((values.new_zeros(batch, 1), values.cumsum(dim=1)), dim=1)
            return cumulative[:, ends] - cumulative[:, starts]
        denominator = (interval_sum(left.square()) * interval_sum(right.square())).clamp_min(0).sqrt()
        correlation = interval_sum(left * right) / (denominator + 1e-8)
        score += correlation.square() / 8
    return score.clamp(0, 1).to(original_dtype)


def prepare():
    torch.set_num_threads(4)
    data = {}
    metadata = {}
    for split_index, (split, count) in enumerate(COUNTS.items()):
        x, clean, descriptions = generate_split(split, count, SEED + split_index)
        spectrum = stft(x)
        background, state = background_reference(x, spectrum)
        residual_spectrum = spectrum - stft(background)
        power = residual_spectrum.abs().square()
        mask = (power - power.median(dim=-1, keepdim=True).values).clamp_min(0) / (power + 1e-8)
        reference = istft(residual_spectrum)
        data[split] = {'input': flatten(spectrum), 'x': x, 'clean': clean, 'target': flatten(mask * residual_spectrum), 'reference': reference, 'state': state, 'score': coherence_score(reference)}
        metadata[split] = descriptions
        print(f'Prepared {split}: {count} records', flush=True)
    train_reference_spectrum = stft(data['train']['reference'])
    scales = {'spectral': train_reference_spectrum.abs().square().mean().item(), 'temporal': data['train']['reference'].square().mean().item()}
    torch.save({'data': data, 'scales': scales}, BUILD / 'prepared.pt')
    (BUILD / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    identity_error = (istft(stft(data['test']['x'][:8])) - data['test']['x'][:8]).abs().max().item()
    assert identity_error < 1e-5
    report = {'counts': COUNTS, 'seed': SEED, 'features_per_component': FEATURES, 'frequency_bins': FREQUENCIES, 'stft_identity_max_error': identity_error, 'training_energy_scales': scales, 'coherence_accumulation': 'float64_v2', 'clean_targets_used_for_training_loss': False, 'original_m_swn_replication': False}
    (BUILD / 'data_checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return data, scales


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2), nn.BatchNorm1d(out_channels), nn.LeakyReLU(0.01), nn.Conv1d(out_channels, out_channels, kernel, padding=kernel // 2), nn.BatchNorm1d(out_channels))
        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.activation = nn.LeakyReLU(0.01)

    def forward(self, value):
        return self.activation(self.body(value) + self.skip(value))


class ReconstructionNetwork(nn.Module):
    def __init__(self, fusion=True, recalibration=True, state=True):
        super().__init__()
        self.use_fusion, self.use_recalibration, self.use_state = fusion, recalibration, state
        global_layers = []
        for index, (start, end) in enumerate(zip((2 * FEATURES, 1152, 576, 288), (1152, 576, 288, 144))):
            global_layers.extend((nn.Linear(start, end), nn.BatchNorm1d(end), nn.LeakyReLU(0.01)))
            if index in (1, 2):
                global_layers.append(nn.Dropout(0.1))
        self.global_encoder = nn.Sequential(*global_layers)
        self.local_encoder = nn.Sequential(ResidualBlock(2, 16, 5), ResidualBlock(16, 32, 3), nn.AdaptiveAvgPool1d(288), ResidualBlock(32, 16, 3), nn.AdaptiveAvgPool1d(72), nn.Conv1d(16, 8, 1), nn.BatchNorm1d(8), nn.LeakyReLU(0.01))
        self.fusion = AMGF()
        self.recalibration = ResidualReferenceADFR()
        decoder_layers = []
        for start, end in zip((144, 288, 576), (288, 576, 1152)):
            decoder_layers.extend((nn.Linear(start, end), nn.BatchNorm1d(end), nn.LeakyReLU(0.01)))
        decoder_layers.append(nn.Linear(1152, 2 * FEATURES))
        self.decoder = nn.Sequential(*decoder_layers)
        if not fusion:
            for component in (self.fusion.local_attention, self.fusion.global_attention, self.fusion.gate):
                component.requires_grad_(False)
        if not recalibration:
            self.recalibration.requires_grad_(False)

    def forward(self, inputs, state, return_features=False):
        global_features = self.global_encoder(inputs)
        local_features = self.local_encoder(inputs.reshape(-1, 2, FEATURES))
        if self.use_fusion:
            fused = self.fusion(global_features, local_features)
            reference, representation = fused['reference'], fused['output']
        else:
            projected = self.fusion.local_projection(local_features)
            local = torch.cat((projected.amax(dim=1, keepdim=True), projected.mean(dim=1, keepdim=True)), dim=1).flatten(1)
            reference = global_features
            representation = 0.5 * (reference + local)
        if self.use_recalibration:
            conditioning = state if self.use_state else torch.zeros_like(state)
            calibrated = self.recalibration(representation, reference, conditioning)['output']
        else:
            calibrated = representation
        output = self.decoder(calibrated)
        return (output, representation) if return_features else output


def metric_arrays(prediction, clean, noisy):
    prediction, clean, noisy = (np.asarray(value, dtype=np.float64) for value in (prediction, clean, noisy))
    error = prediction - clean
    centered_prediction = prediction - prediction.mean(axis=1, keepdims=True)
    centered_clean = clean - clean.mean(axis=1, keepdims=True)
    variance_prediction = np.mean(centered_prediction ** 2, axis=1)
    variance_clean = np.mean(centered_clean ** 2, axis=1)
    covariance = np.mean(centered_prediction * centered_clean, axis=1)
    mean_prediction = prediction.mean(axis=1)
    mean_clean = clean.mean(axis=1)
    mse = np.mean(error ** 2, axis=1)
    return {'MSE': mse, 'MAE': np.mean(np.abs(error), axis=1), 'RMSE': np.sqrt(mse), 'WCC': covariance / np.sqrt(np.maximum(variance_prediction * variance_clean, 1e-30)), 'SNRI': 10 * np.log10(np.mean((noisy - clean) ** 2, axis=1) / np.maximum(mse, 1e-30)), 'SSIM': ((2 * mean_prediction * mean_clean + 0.02 ** 2) * (2 * covariance + 0.06 ** 2)) / ((mean_prediction ** 2 + mean_clean ** 2 + 0.02 ** 2) * (variance_prediction + variance_clean + 0.06 ** 2))}


if __name__ == '__main__':
    prepare()
