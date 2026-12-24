"""Shared diagnostic regions; independent of training or checkpoint selection."""
import numpy as np


def waveform_regions(clean,sample_rate=1024,tail_delay_seconds=.08):
    time=np.arange(clean.shape[-1])/sample_rate
    peak=np.abs(clean).argmax(axis=1)/sample_rate
    event=np.abs(clean)>=.01*np.abs(clean).max(axis=1,keepdims=True)
    return {'event':event,'main':event&(time[None,:]<=peak[:,None]+tail_delay_seconds),
            'tail':event&(time[None,:]>peak[:,None]+tail_delay_seconds),'background':~event}
