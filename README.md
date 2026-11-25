# Mine microseismic denoising data

Supporting data for **Background-guided time-frequency masking for denoising and waveform preservation of mine microseismic signals**.

Authors: Rui Wang, Nan Li, Enyuan Wang, Junjie Li, Xiaoran Wang, and Ziyang Zhu.
Corresponding author: Nan Li (linan@cumt.edu.cn).

## Download

The fixed study datasets are provided as two downloadable files in [Release v1.0.0](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/tag/v1.0.0):

| Release asset | Contents |
| --- | --- |
| `evaluation_data.zip` | Synthetic test waveforms and clean references, frozen predictions, two-site field analysis windows and predictions, metrics, metadata, and training curves |
| `synthetic_training_validation.zip` | The 7,000 training and 2,000 validation inputs, latent reference waveforms, fixed monitoring targets, noise parameters, and generation metadata |

The synthetic test set contains 600 independent one-second windows. The field data comprise 26 twelve-channel roadway-excavation records and 9 twelve-channel roof-hydraulic-fracturing records. The field archive contains the processed windows analyzed in the study. Field acquisition used 4,000 Hz; the common analysis grid is 1,024 Hz, with 1,024 samples per window.

See `DATA_DICTIONARY.md` for array meanings, normalization, and aggregation. SHA-256 checksums for both archives are listed in `SHA256SUMS.txt`.

## Reading the data

Extract the downloaded archives, then load an NPZ file with NumPy:

```python
import numpy as np
with np.load("synthetic/synthetic_test.npz", allow_pickle=False) as data:
    noisy_input = data["input"]
    clean_reference = data["clean"]
    denoised = data["proposed"]
```

NPZ files contain numeric arrays and can be read without PyTorch or pickle.

## Training and evaluation

Training used paired synthetic noisy views of a shared latent event. A fresh, independently corrupted target was generated for each training batch. The published `monitoring_target` is the average of 16 independent noisy views used for fixed training/validation loss monitoring. Published clean waveforms support simulation and evaluation; they are not clean-label loss targets for the proposed method. The archive retains the frozen inputs and monitoring arrays, rather than every transient target drawn during training.

Field data have no clean reference. Their reported metrics describe background suppression and changes in event amplitudes and waveform correlation relative to the measured input.

## Code and model weights

Implementation code and trained model weights are available from the corresponding author upon reasonable request. This release deposits the study data.

## Citation

Use the accompanying `CITATION.cff` to cite this dataset. The manuscript is being prepared for submission to *Natural Resources Research*.
