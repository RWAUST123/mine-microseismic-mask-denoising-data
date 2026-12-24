"""Candidate temporal importance: preserve transient increments over a background reference.

Only the initial noisy-input-derived estimate is used. The record's existing
total temporal importance is redistributed, so locality is tested separately
from simply reducing the temporal penalty. This is not yet in the trainer.
"""
from __future__ import annotations

import torch.nn.functional as functional

from pipeline import complex_output, istft


def selective_temporal_weight(initial_spectrum, original_weight):
    initial_waveform = istft(complex_output(initial_spectrum))
    # 31 samples cover approximately three cycles at the current 100 Hz lower
    # source frequency on the 1024 Hz grid. No parameter grid is evaluated.
    local_power = functional.avg_pool1d(initial_waveform.square().unsqueeze(1), 31,
                                       stride=1, padding=15, count_include_pad=False).squeeze(1)
    background_power = local_power.median(dim=1, keepdim=True).values
    transient = (local_power - background_power).clamp_min(0) / (local_power + background_power + 1e-8)
    localized = transient * original_weight
    weight = original_weight.mean(dim=1, keepdim=True) * localized / (localized.mean(dim=1, keepdim=True) + 1e-8)
    return weight, transient
