# Data dictionary

## Current field and picking data (v2.0.0)

For Table 4 and Figs. 8–9 use [field_data](field_data/README.md). The two sites each contribute 25 synchronized 12-channel records. The arrays are already in the input amplitude units. See the field guide for row order, signal keys and window definitions.

For Table 7 and Fig. 12 use evaluation/timing_errors_ms.npy. This independent arrival study provides signed timing errors in milliseconds for 300 traces and six inputs. See [the analysis guide](docs/REPRODUCTION.md) for the column order and paired inclusion criterion.

## Archived synthetic data and earlier examples (v2.0.0)

The following sections describe the original [training and evaluation archives](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/tag/v2.0.0). Their synthetic data and training histories support the current analyses. The field examples inside evaluation_data.zip are from an earlier analysis. Use Field_data.zip for the 50 records in Table 4 and Figs. 8–9.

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

## Earlier field examples in evaluation_data.zip

`field/analysis_windows_and_predictions.npz` uses prefixes `excavation` and `fracturing`. These identify Shanxi roadway excavation and Shaanxi roof hydraulic fracturing. The arrays contain 312 and 108 channel windows, respectively. Twelve consecutive rows belong to one record, ordered by channel. Inputs and outputs use the same time axis and normalization.

Arrays ending in `_input` are measured analysis inputs. The method suffixes are defined in `field/metadata.json`. Arrays ending in `_scale` retain each input's peak amplitude before normalization. Multiplying an input or its denoised output by this scale restores the original input amplitude units. These data do not establish a calibrated physical velocity unit.

`field/record_metrics.csv` gives channel-median results for each record. Site summaries use medians across records. The background interval is [0, 0.15) s and the activity interval is [0.3, 0.7) s. The metrics compare denoised outputs with measured inputs, without assuming a clean field reference.

## Evaluation archive: training curves

`training_curves/Proposed.csv`, `DeepDenoiser.csv`, and `CDiffSD.csv` retain optimization histories. `UAM_synthetic_mean.csv` and `UAM_fracturing_mean.csv` give mean per-window UAM optimization curves for the indicated datasets.
