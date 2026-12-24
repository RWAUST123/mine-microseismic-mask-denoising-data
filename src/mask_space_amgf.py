"""AMGF prototype: calibrate a power reference, then form a continuous TF mask."""
from __future__ import annotations

import math
import torch
from torch import nn

from pipeline import FEATURES, FREQUENCIES, FRAMES, flatten


def excess_logit(log_power_ratio, temperature=.1):
    """Log(u/b) for u^2-(q-b)u-temperature^2*q*b=0, u>0.

    The log-domain expression avoids cancellation when q is below b.
    """
    # The direct asinh(sinh(z/2)/tau) expression has overflowing forward or
    # backward intermediates in float32. Evaluate the same function in log
    # space outside the central interval; z itself is never clipped.
    z = log_power_ratio
    central = .5 * z.clamp(-20, 20)
    small = math.log(temperature) + central + torch.asinh(torch.sinh(central) / temperature)
    magnitude = (.5 * z.abs()).clamp_min(10)
    log_sinh = magnitude - math.log(2) + torch.log1p(-torch.exp(-2 * magnitude))
    argument = log_sinh - math.log(temperature)
    inverse_sinh = torch.logaddexp(argument, .5 * torch.logaddexp(torch.zeros_like(argument), 2 * argument))
    large = math.log(temperature) + .5 * z + z.sign() * inverse_sinh
    return torch.where(z.abs() <= 20, small, large)


def power_coordinates(residual):
    power = residual.abs().square()
    # A record-relative numerical floor retains amplitude-scale covariance.
    epsilon = (1e-7 * power.mean((-2, -1), keepdim=True)).clamp_min(1e-30)
    reference = power.median(-1, keepdim=True).values + epsilon
    log_ratio = torch.log(power + epsilon) - torch.log(reference)
    return power, reference, log_ratio


class MaskSpaceAMGF(nn.Module):
    def __init__(self, rule='background', temperature=.1):
        super().__init__()
        self.rule, self.temperature = rule, temperature
        self.global_head = nn.Linear(144, FREQUENCIES)
        self.local_head = nn.Sequential(nn.Linear(144, 32), nn.LeakyReLU(.01), nn.Linear(32, FEATURES))
        nn.init.zeros_(self.global_head.weight); nn.init.zeros_(self.global_head.bias)
        nn.init.orthogonal_(self.local_head[0].weight); nn.init.zeros_(self.local_head[0].bias)
        nn.init.zeros_(self.local_head[-1].weight); nn.init.zeros_(self.local_head[-1].bias)

    def forward(self, global_features, local_features, residual):
        power, base_reference, log_ratio = power_coordinates(residual)
        global_shift = self.global_head(global_features).unsqueeze(-1)
        local_shift = self.local_head(local_features).reshape(-1, FREQUENCIES, FRAMES)
        local_shift = local_shift - local_shift.mean(-1, keepdim=True)
        shift = global_shift + local_shift
        if self.rule == 'background':
            logit = excess_logit(log_ratio-shift, self.temperature)
        elif self.rule == 'logit':
            # Same features, parameter count, initial mask and optimization;
            # this control corrects mask log-odds rather than a power reference.
            logit = excess_logit(log_ratio, self.temperature) - shift
        else:
            raise ValueError(self.rule)
        mask = torch.where(power > 0, torch.sigmoid(logit), 0.)
        return dict(output=flatten(mask*residual), mask=mask, mask_logit=logit,
                    base_reference=base_reference, log_reference_correction=shift,
                    global_correction=global_shift, local_correction=local_shift)
