"""Residual-spectrum mask refinement with inherited phase and exact polarity.

Both encoders, AMGF, and the 144-dimensional interfaces are retained. Explicit
power references feed the encoders; the decoder predicts real retention weights
rather than absolute complex coefficients. No division by the observed spectrum.
"""
from __future__ import annotations

import torch
from torch import nn

from pipeline import FEATURES, ReconstructionNetwork, flatten
from adfr_residual_model import ResidualReferenceADFR


class IncrementReferenceADFR(ResidualReferenceADFR):
    def forward(self, fused, reference, aligned_local, background_state):
        increment = aligned_local - reference
        correction = torch.tanh(self.calibration(torch.cat((reference, increment, background_state), dim=1)))
        u, v = correction.split(self.feature_count, dim=1)
        output = fused + self.strength * (u * increment + v * reference)
        return {'output': output, 'raw_increment': increment, 'increment_correction': u, 'context_correction': v}


def mask_features(residual, initial_mask, raw_state):
    power = residual.abs().square()
    background = power.median(dim=-1, keepdim=True).values
    average_power = power.mean(dim=(-2, -1), keepdim=True)
    background_plane = torch.log1p(background / (average_power + 1e-8)).expand_as(power)
    distribution_plane = torch.log1p(power / (average_power + 1e-8))
    increment_plane = torch.log1p(power / (background + 1e-8))
    global_input = torch.cat((background_plane.flatten(1), distribution_plane.flatten(1)), dim=1)
    local_input = torch.stack((increment_plane, initial_mask), dim=1).flatten(2)
    state = raw_state.clone()
    # The gain is invariant to a pi shift; the residual supplies the sign/phase.
    cosine, sine = raw_state[:, 2], raw_state[:, 3]
    state[:, 2] = cosine.square() - sine.square()
    state[:, 3] = 2 * cosine * sine
    return global_input, local_input, state


class ResidualMaskNetwork(ReconstructionNetwork):
    def __init__(self):
        super().__init__()
        self.recalibration = IncrementReferenceADFR()
        self.decoder[-1] = nn.Linear(1152, FEATURES)
        self.reset_mask_head()

    def reset_mask_head(self):
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, global_input, local_input, state, initial_mask, residual, return_mask=False):
        global_features = self.global_encoder(global_input)
        local_features = self.local_encoder(local_input)
        fused = self.fusion(global_features, local_features)
        calibrated = self.recalibration(fused['output'], fused['reference'], fused['local'], state)['output']
        logits = self.decoder(calibrated).float().reshape_as(initial_mask)
        amount = torch.tanh(logits)
        # A continuous, piecewise-smooth correction can open initially zero bins
        # and attenuate retained bins; it exactly preserves M0 at initialization.
        capacity = torch.where(logits >= 0, 1 - initial_mask, initial_mask)
        mask = initial_mask + capacity * amount
        prediction = flatten(mask * residual)
        return (prediction, mask) if return_mask else prediction


def predict_mask(model, split, index):
    prepared_forward = getattr(model, 'forward_prepared', None)
    if prepared_forward is not None:
        return prepared_forward(split, index)
    return model(split['global_input'][index], split['local_input'][index], split['state'][index],
                 split['mask'][index], split['residual'][index])


def initialize_mask_model(device, seed):
    torch.manual_seed(seed)
    model = ResidualMaskNetwork().to(device)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight)
            nn.init.zeros_(module.bias)
    nn.init.zeros_(model.recalibration.calibration.weight)
    nn.init.zeros_(model.recalibration.calibration.bias)
    model.reset_mask_head()
    return model
