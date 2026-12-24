"""Time-domain results in Section 3.4. Includes separate Hann spectral checks for fracturing."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import periodogram, find_peaks

root = Path(__file__).resolve().parent
data = np.load(root / 'arrays.npz')
sites = pd.read_csv(root / 'sites.csv')
rows = []
for site in ('excavation', 'fracturing'):
    records = sites[sites.site == site].sort_values('position')
    x = data[site + '_input'].astype(np.float64)
    y = data[site + '_proposed'].astype(np.float64)
    assert x.shape == y.shape == (300, 1024) and records.record_id.nunique() == 25
    t = np.arange(1024) / 1024
    tbl = pd.DataFrame(dict(site=site, record=records.record_id.to_numpy().repeat(12),
                            channel=np.tile(np.arange(1, 13), 25)))
    for label, window in [('background', t < 0.15), ('activity', (t >= 0.30) & (t < 0.70))]:
        p = np.mean(x[:, window]**2, axis=1)
        q = np.mean(y[:, window]**2, axis=1)
        assert np.all(p > 0) and np.all(q > 0)
        tbl[label + '_dB'] = 10 * np.log10(p / q)
    tbl['contrast_gain_dB'] = tbl.background_dB - tbl.activity_dB
    rows.append(tbl)
traces = pd.concat(rows, ignore_index=True)
cols = ['background_dB', 'activity_dB', 'contrast_gain_dB']
records = traces.groupby(['site', 'record'], sort=False)[cols].median().reset_index()
summary = records.groupby('site', sort=False)[cols].median()
summary['positive_contrast_records'] = records.contrast_gain_dB.gt(0).groupby(records.site).sum()
traces.to_csv(root / 'window_traces.csv', index=False)
records.to_csv(root / 'window_records.csv', index=False)
summary.to_csv(root / 'window_summary.csv')
print(summary.to_string())

# Use the same two-stage medians and normalization as Fig. 9.
def middle(a):
    return np.median(np.median(a.reshape(25, 12, -1), axis=1), axis=0)

def spectra(z, i, j):
    return periodogram(z[:,i:j], fs=1024, window='hann', detrend=False, nfft=1024)

x = data['fracturing_input'].astype(float)
y = data['fracturing_proposed'].astype(float)
f,b = spectra(x,0,154)
background = middle(b / b.sum(1,keepdims=True))
peaks = find_peaks(background)[0]
centers = peaks[np.argsort(-background[peaks])[:2]]
assert list(centers) == [50, 150]
f,u = spectra(x,308,717)
_,v = spectra(y,308,717)
ids = sites[sites.site == 'fracturing'].sort_values('position')
per_record = pd.DataFrame(dict(record=ids.record_id.to_numpy()))
for center in centers:
    band = abs(f-center) <= 10
    att = 10*np.log10(u[:,band].sum(1)/v[:,band].sum(1))
    name = f'att_{center}_dB'
    per_record[name] = np.median(att.reshape(25,12), axis=1)
    print(name, per_record[name].median())
per_record.to_csv(root / 'fracturing_bands.csv', index=False)
