"""Direct log-odds correction; the observed power reference stays fixed."""
from __future__ import annotations

import torch
from mask_space_amgf import MaskSpaceAMGF


class DirectMaskHead(MaskSpaceAMGF):
    # Reuse the matched output-head implementation and initialization.
    # The learned shift changes mask log-odds, never the background reference.
    def __init__(self):super().__init__('logit')

    def forward(self,global_features,local_features,residual):
        result=super().forward(global_features,local_features,residual)
        result['direct_logit_correction']=-result['log_reference_correction']
        result['log_reference_correction']=torch.zeros_like(result['log_reference_correction'])
        return result
