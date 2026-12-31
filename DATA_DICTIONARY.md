# Data dictionary

## Learning structured log-odds corrections for waveform-preserving denoising of mine microseismic signals

### Field and picking data (v2.0.0)

For Table 4 and Figs. 8–9 use [field_data](field_data/README.md). The two sites each contribute 25 synchronized 12-channel records. The arrays are already in the input amplitude units. See the field guide for row order, signal keys and window definitions.

For Table 7 and Fig. 12 use evaluation/timing_errors_ms.npy. The arrival study provides signed timing errors in milliseconds for 300 traces and six inputs. See [the analysis guide](docs/REPRODUCTION.md) for the column order and paired inclusion criterion.

## Synthetic data in v2.0.0

All NPZ arrays are numeric. Waveform arrays use rows for individual windows and columns for time samples. Time is `np.arange(1024) / 1024` seconds. JSON metadata follow the corresponding array-row order.

## Synthetic training and validation archive

| File / array | Meaning |
| --- | --- |
| `train.npz`, `validation.npz` | 7,000 and 2,000 fixed input windows, respectively |
| `input` | Noisy observation on the shared input amplitude scale |
| `clean` | Latent clean waveform on that same scale, supplied for simulation and evaluation |
| `monitoring_target` | Mean of 16 independent noisy targets, retained for fixed loss monitoring |
| `noise_rms` | Noise RMS on the shared amplitude scale |
| `noise_kind` | Integer noise-family code defined in `protocol.json` |
| `noise_parameters` | Eight parameter columns, in the order specified in `protocol.json` |
| `*_metadata.json` | Event shape, frequencies, timing, source and noise settings for each window |
| `protocol.json` | Sampling grid, noise codes, target construction, normalization, and input/reference checksums |

Waveforms share the observed-input peak normalization. Targets and clean references are not independently peak-normalized. Parameters describe noise generation and are not additional network inputs.

## Evaluation archive: synthetic data

`synthetic/synthetic_test.npz` contains 600 test windows. `input` and `clean` are the noisy observation and clean reference. Output arrays are `proposed`, `direct_mask`, `statistical_mask`, `bandpass`, `stationary_wavelet`, `DeepDenoiser`, `UAM`, and `CDiffSD`.

`synthetic/test_metadata.json` describes the test windows. `synthetic/metrics_summary.csv` provides summary results. MSE, WCC, and SNRI are arithmetic means across test windows; peak-amplitude error is a median. The post-peak region contains reference samples above 1% of the absolute peak occurring more than 80 ms after that peak. `synthetic/background_decomposition.npz` contains the periodic-background decomposition example.

## Synthetic training and optimization curves

`training_curves/Proposed.csv`, `DeepDenoiser.csv` and `CDiffSD.csv` contain training histories. `UAM_synthetic_mean.csv` contains the average UAM optimization curve for the synthetic windows.
