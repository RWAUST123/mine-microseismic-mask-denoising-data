"""Local time-frequency recalibration using residual and background references."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from pipeline import flatten


def temporal_average(values):
    shape=values.shape
    return F.avg_pool1d(values.reshape(-1,1,shape[-1]),3,stride=1,padding=1,
                        count_include_pad=False).reshape(shape)


def local_descriptors(residual, background, amgf, state):
    q=residual.abs().square();b=background.abs().square()
    epsilon=(1e-7*(q+b).mean((-2,-1),keepdim=True)).clamp_min(1e-30)
    log_reference=amgf['base_reference'].log()+amgf['log_reference_correction']
    # Cross moments are averaged before normalization. A single normalized
    # phasor has unit magnitude and would not measure local coherence.
    cross=residual*background.conj()
    cross_mean=torch.complex(temporal_average(cross.real),temporal_average(cross.imag))
    rb=cross_mean/(temporal_average(q)*temporal_average(b)).clamp_min(0).sqrt().add(epsilon)
    increment=residual[...,1:]*residual[...,:-1].conj()
    # state[:,0] is f_b/(fs/2); hop=128 on the current 1024-Hz grid.
    rotation=torch.polar(torch.ones_like(state[:,0]),-math.pi*128*state[:,0])[:,None,None]
    increment=increment*rotation
    lag=torch.complex(F.pad(increment.real,(1,0)),F.pad(increment.imag,(1,0)))
    lag_mean=torch.complex(temporal_average(lag.real),temporal_average(lag.imag))
    left=temporal_average(F.pad(q[...,:-1],(1,0)))
    right=temporal_average(F.pad(q[...,1:],(1,0)))
    rr=lag_mean/(left*right).clamp_min(0).sqrt().add(epsilon)
    change=F.pad(torch.log(q[...,1:]+epsilon)-torch.log(q[...,:-1]+epsilon),(1,0))
    change=change/(1+change.abs())
    concentration=b/(b.sum(-2,keepdim=True)+epsilon)
    features=torch.stack((amgf['mask'],F.softplus(q.log()-log_reference),F.softplus(b.log()-log_reference),
        b/(q+b+epsilon),rb.real,rb.imag,rr.real,rr.imag,change,concentration),1)
    return features


def combine_references(retention, background_gain, residual, background):
    return retention*residual+background_gain*background


class MaskSpaceADFR(nn.Module):
    """Two real outputs: residual retention correction and signed reference gain.

    ``mask_only`` disables the second output. ``context_only`` removes local
    descriptors while keeping the same calibration head and global context.
    """
    def __init__(self,mode='mask_only'):
        super().__init__()
        self.mode=mode
        self.context=nn.Sequential(nn.Linear(292,8),nn.SiLU())
        self.local=nn.Sequential(
            nn.Conv2d(18,16,3,padding=1,padding_mode='replicate'),nn.SiLU(),
            nn.Conv2d(16,16,3,padding=1,padding_mode='replicate'),nn.SiLU())
        self.head=nn.Conv2d(16,2,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,global_features,local_features,state,residual,background,amgf):
        descriptors=local_descriptors(residual,background,amgf,state)
        if self.mode=='context_only':descriptors=torch.zeros_like(descriptors)
        if self.mode=='phase_blind':
            descriptors=torch.cat((descriptors[:,:4],torch.zeros_like(descriptors[:,4:8]),descriptors[:,8:]),1)
        # The fitted carrier already supplies absolute phase. Local relative
        # phase replaces the previous cos(2 phi),sin(2 phi) context coordinates.
        background_state=state[:,[0,1,4,5]]
        context=self.context(torch.cat((global_features,local_features,background_state),1))
        context=context[:,:,None,None].expand(-1,-1,*residual.shape[-2:])
        raw=self.head(self.local(torch.cat((descriptors,context),1)))
        delta_logit=raw[:,0]
        retention=torch.where(residual.abs().square()>0,
                              torch.sigmoid(amgf['mask_logit']+delta_logit),0.)
        gain=torch.tanh(raw[:,1])
        if self.mode in ('mask_only','phase_blind'):gain=torch.zeros_like(gain)
        spectrum=combine_references(retention,gain,residual,background)
        return dict(output=flatten(spectrum),spectrum=spectrum,mask=retention,
                    background_gain=gain,delta_logit=delta_logit,descriptors=descriptors)
