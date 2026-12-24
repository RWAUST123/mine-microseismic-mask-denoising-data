from __future__ import annotations

import torch
from torch import Tensor, nn


class BackgroundIncrementGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mapping = nn.Conv1d(2, 1, kernel_size=1)
        self.normalization = nn.BatchNorm1d(1)

    def forward(self, reference: Tensor, local: Tensor) -> Tensor:
        increment = local - reference
        coordinates = torch.stack((reference, increment), dim=1)
        logits = self.normalization(self.mapping(coordinates)).squeeze(1)
        return torch.sigmoid(logits)

    def import_legacy(self, mapping: nn.Conv1d, normalization: nn.BatchNorm1d) -> None:
        with torch.no_grad():
            self.mapping.weight[:, 0] = mapping.weight[:, 0] + mapping.weight[:, 1]
            self.mapping.weight[:, 1] = mapping.weight[:, 1]
            self.mapping.bias.copy_(mapping.bias)
        self.normalization.load_state_dict(normalization.state_dict())

    def effective_coefficients(self) -> dict[str, float]:
        scale = self.normalization.weight[0] / torch.sqrt(
            self.normalization.running_var[0] + self.normalization.eps
        )
        context = scale * self.mapping.weight[0, 0, 0]
        increment = scale * self.mapping.weight[0, 1, 0]
        offset = self.normalization.bias[0] + scale * (
            self.mapping.bias[0] - self.normalization.running_mean[0]
        )
        return {
            "context": float(context.detach()),
            "increment": float(increment.detach()),
            "offset": float(offset.detach()),
            "local_log_power": float(increment.detach()),
            "background_log_power": float((context - increment).detach()),
        }


class AMGF(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.local_projection = nn.Sequential(
            nn.Conv1d(8, 4, kernel_size=1),
            nn.BatchNorm1d(4),
            nn.LeakyReLU(negative_slope=0.01),
        )
        self.local_attention = nn.Sequential(
            nn.Conv1d(4, 2, kernel_size=1),
            nn.BatchNorm1d(2),
            nn.Sigmoid(),
        )
        self.global_attention = nn.Sequential(
            nn.Linear(144, 288),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(288, 144),
            nn.Sigmoid(),
        )
        self.gate = BackgroundIncrementGate()

    def forward(self, global_features: Tensor, local_features: Tensor) -> dict[str, Tensor]:
        projected = self.local_projection(local_features)
        attention = self.global_attention(self.local_attention(projected).flatten(1))
        reference = attention * global_features
        pooled = torch.cat(
            (projected.amax(dim=1, keepdim=True), projected.mean(dim=1, keepdim=True)),
            dim=1,
        )
        aligned_local = pooled.flatten(1)
        increment = aligned_local - reference
        retention = self.gate(reference, aligned_local)
        output = reference + retention * increment
        return {
            "output": output,
            "reference": reference,
            "local": aligned_local,
            "increment": increment,
            "retention": retention,
        }
