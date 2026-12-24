"""Current candidate objective: independent-view reconstruction in waveform space.

No clean labels, arrival labels, correlation weights or spectral/time mixture
are consumed. The positive scale is computed once from training inputs only.
"""
from __future__ import annotations

from pipeline import complex_output, istft


OBJECTIVE_NAME = 'independent_view_waveform_risk_v1'


def training_input_energy(noisy_inputs):
    return float(noisy_inputs.detach().double().square().mean())


def waveform_risk(prediction, independent_target, input_energy):
    """One loss per record; prediction and target share the input's scale/clock."""
    return (prediction - independent_target).square().mean(dim=-1) / input_energy


def risk_from_coefficients(predicted_coefficients, independent_target, input_energy):
    waveform = istft(complex_output(predicted_coefficients))
    return waveform_risk(waveform, independent_target, input_energy), waveform
