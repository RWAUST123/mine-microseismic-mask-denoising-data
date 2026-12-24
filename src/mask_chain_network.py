"""Whole-network interface for matched mask parameterizations and local ADFR."""
from __future__ import annotations

import torch
from torch import nn

from pipeline import stft, flatten
from mask_space_amgf import MaskSpaceAMGF, power_coordinates, excess_logit
from mask_space_adfr import MaskSpaceADFR
from local_tf_encoder import LocalTFEncoder
from direct_mask_head import DirectMaskHead


# The four completed reference runs. The direct_mask_adfr trial is separate.
VARIANTS=('direct_mask','mask_amgf','mask_amgf_adfr','fixed_fusion_ref')


class MaskChainNetwork(nn.Module):
    def __init__(self,encoder_source,variant):
        super().__init__()
        self.variant=variant
        self.global_encoder=encoder_source.global_encoder
        self.local_encoder=LocalTFEncoder()
        self.local_projection=encoder_source.fusion.local_projection
        self.direct_adfr=variant=='direct_mask_adfr'
        if self.direct_adfr:self.mask_head=DirectMaskHead()
        else:self.amgf=MaskSpaceAMGF('logit' if variant=='direct_mask' else 'background')
        self.adfr=MaskSpaceADFR('mask_only')
        self.use_adfr=variant in ('mask_amgf_adfr','direct_mask_adfr')
        if not self.use_adfr:self.adfr.requires_grad_(False)
        self.fixed_reference=variant=='fixed_fusion_ref'
        if self.fixed_reference:
            self.decoder=encoder_source.decoder
            self.amgf.requires_grad_(False)

    def forward(self,global_input,local_input,state,residual,observed_spectrum,return_details=False):
        global_features=self.global_encoder(global_input)
        projected=self.local_projection(self.local_encoder(local_input))
        local_features=torch.cat((projected.amax(1,keepdim=True),projected.mean(1,keepdim=True)),1).flatten(1)
        if self.fixed_reference:
            power,_,ratio=power_coordinates(residual)
            prior_logit=excess_logit(ratio)
            logits=self.decoder(.5*(global_features+local_features)).float().reshape_as(power)
            mask=torch.where(power>0,torch.sigmoid(prior_logit+logits),0.)
            result={'output':flatten(mask*residual),'mask':mask}
            return {'amgf':None,'final':result} if return_details else result['output']
        selected=(self.mask_head if self.direct_adfr else self.amgf)(global_features,local_features,residual)
        if self.use_adfr:
            result=self.adfr(global_features,local_features,state,residual,observed_spectrum-residual,selected)
        else:
            result={'output':selected['output'],'mask':selected['mask']}
        if return_details:return {('coarse' if self.direct_adfr else 'amgf'):selected,'final':result}
        return result['output']

    def forward_prepared(self,split,index):
        return self(split['global_input'][index],split['local_input'][index],split['state'][index],
                    split['residual'][index],stft(split['x'][index]))


def initialize_chain_model(device,seed,variant):
    # The common encoder initialization is identical across these variants.
    # The large decoder is attached only to the fixed-fusion reference.
    from mask_refinement import initialize_mask_model
    source=initialize_mask_model(device,seed)
    return MaskChainNetwork(source,variant).to(device)


@torch.no_grad()
def initial_chain_spectrum(residual):
    power,_,ratio=power_coordinates(residual)
    mask=torch.where(power>0,torch.sigmoid(excess_logit(ratio)),0.)
    return flatten(mask*residual)
