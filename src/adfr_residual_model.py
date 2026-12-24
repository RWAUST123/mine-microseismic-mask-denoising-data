from __future__ import annotations

import torch
from torch import Tensor, nn


class ResidualReferenceADFR(nn.Module):
    def __init__(self, feature_count: int = 144, state_count: int = 6, strength: float = 0.5) -> None:
        super().__init__()
        self.strength = strength
        self.feature_count = feature_count
        self.calibration = nn.Linear(2 * feature_count + state_count, 2 * feature_count)
        nn.init.zeros_(self.calibration.weight)
        nn.init.zeros_(self.calibration.bias)

    def forward(self, fused: Tensor, reference: Tensor, background_state: Tensor) -> dict[str, Tensor]:
        increment = fused - reference
        correction = torch.tanh(self.calibration(torch.cat((reference, increment, background_state), dim=1)))
        increment_correction, context_correction = correction.split(self.feature_count, dim=1)
        output = fused + self.strength * (increment_correction * increment + context_correction * reference)
        return {"output": output, "increment": increment, "increment_gain": 1 + self.strength * increment_correction, "context_gain": 1 + self.strength * context_correction}
