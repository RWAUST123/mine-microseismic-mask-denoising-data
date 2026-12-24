"""Two staged ablations with the full model's exact untrained initialization."""
from __future__ import annotations

import hashlib

import torch

from mask_refinement import ResidualMaskNetwork, initialize_mask_model
from pipeline import flatten


class MaskAblationNetwork(ResidualMaskNetwork):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        if variant == 'fixed_fusion':
            for module in (self.fusion.local_attention, self.fusion.global_attention, self.fusion.gate):
                module.requires_grad_(False)
        self.recalibration.requires_grad_(False)

    def forward(self, global_input, local_input, state, initial_mask, residual, return_mask=False):
        global_features = self.global_encoder(global_input)
        local_features = self.local_encoder(local_input)
        if self.variant == 'fixed_fusion':
            projected = self.fusion.local_projection(local_features)
            aligned = torch.cat((projected.amax(dim=1, keepdim=True), projected.mean(dim=1, keepdim=True)), dim=1).flatten(1)
            representation = .5 * (global_features + aligned)
        else:
            representation = self.fusion(global_features, local_features)['output']
        logits = self.decoder(representation).float().reshape_as(initial_mask)
        amount = torch.tanh(logits)
        capacity = torch.where(logits >= 0, 1 - initial_mask, initial_mask)
        mask = initial_mask + capacity * amount
        prediction = flatten(mask * residual)
        return (prediction, mask) if return_mask else prediction


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode('utf-8'))
        digest.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def initialize_ablation_model(device, seed, variant):
    # Recover the same post-initialization RNG state as the original full run.
    # This keeps record permutations and encoder dropout draws aligned.
    reference = initialize_mask_model(device, seed)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all()
    model = MaskAblationNetwork(variant).to(device)
    model.load_state_dict(reference.state_dict())
    model.shared_initial_state_sha256 = state_fingerprint(reference.state_dict())
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    return model
