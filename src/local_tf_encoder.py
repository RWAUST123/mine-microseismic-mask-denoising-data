"""Local encoder on the actual frequency/time grid; output keeps the 8x72 API."""
from __future__ import annotations

from torch import nn
from pipeline import FREQUENCIES,FRAMES


class TFResidualBlock(nn.Module):
    def __init__(self,in_channels,out_channels,kernel):
        super().__init__()
        padding=tuple(k//2 for k in kernel)
        self.body=nn.Sequential(
            nn.Conv2d(in_channels,out_channels,kernel,padding=padding),nn.BatchNorm2d(out_channels),nn.LeakyReLU(.01),
            nn.Conv2d(out_channels,out_channels,kernel,padding=padding),nn.BatchNorm2d(out_channels))
        self.skip=nn.Conv2d(in_channels,out_channels,1) if in_channels!=out_channels else nn.Identity()
        self.activation=nn.LeakyReLU(.01)

    def forward(self,value):return self.activation(self.body(value)+self.skip(value))


class LocalTFEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(
            TFResidualBlock(2,16,(3,3)),TFResidualBlock(16,32,(3,1)),nn.AdaptiveAvgPool2d((32,FRAMES)),
            TFResidualBlock(32,16,(3,1)),nn.AdaptiveAvgPool2d((8,FRAMES)),
            nn.Conv2d(16,8,1),nn.BatchNorm2d(8),nn.LeakyReLU(.01))

    def forward(self,value):
        value=value.reshape(value.shape[0],2,FREQUENCIES,FRAMES)
        return self.encoder(value).flatten(2)
