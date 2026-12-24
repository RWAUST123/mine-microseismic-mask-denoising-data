# Learning structured log-odds corrections for waveform-preserving denoising of mine microseismic signals

Rui Wang, Nan Li, Enyuan Wang, Junjie Li, Xiaoran Wang and Ziyang Zhu

For questions about the software, contact the first author, Rui Wang (TB24020030A41@cumt.edu.cn).

This implementation estimates periodic interference, computes a frequency-wise power reference and learns global and time-centered corrections. A final recalibration uses local complex and power statistics. The checkpoint contains the model state only. The current field windows and outputs are in field_data/.

## Installation and quick start

Use Python 3.13 in a fresh environment. The CPU example requires no external data. For GPU reproduction, install the PyTorch 2.6.0 build for CUDA 12.4 and use a GPU supporting bfloat16. The reference run used an RTX 4070 SUPER. Run all commands from the repository root.

    python -m venv .venv

Activate with .venv\Scripts\activate on Windows or source .venv/bin/activate on Linux, then run

    python -m pip install -r requirements.txt
    python src/reproduce.py
    python src/arrival.py

The first test processes three synthetic records from examples/example.npz, prints the metrics and checks that the RMS difference against stored predictions is below 0.01 in normalized units. CPU float32 and GPU bfloat16 computations differ. The second test demonstrates picking on synthetic traces.

## Synthetic reconstruction and evaluation

Extract evaluation_data.zip from the [v2.0.0 data release](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/tag/v2.0.0) into data/ so that data/synthetic/synthetic_test.npz and data/synthetic/test_metadata.json exist. The archive SHA-256 is 42b64d2e28f58a7a7185d4e84b27602ddddbf298047550e801049fa323b57dac. The same release supplies the training curves and synthetic_training_validation.zip.

    python src/reproduce.py --data data --device cuda --output predictions.npy

Use --device cpu for CPU inference. The destination must be a new file. The program runs the proposed network on all 600 normalized test inputs. It also scores the archived outputs of each comparison and ablation, and groups the archived outputs by noise condition. Reference console output is in evaluation/expected_results.txt.

* Tables 3 and 5. Read the five columns as MSE, waveform correlation, SNR improvement in dB, median relative peak-amplitude error in percent and post-peak MSE. Multiply MSE and post-peak MSE by 1000 for the displayed values. Post-peak samples are more than 80 ms beyond the reference peak and at least 1% of its amplitude. The regional mean omits empty regions.
* Table 6. The last six lines give the direct and full models under three noise conditions. MSE and post-peak MSE are already multiplied by 1000.
* Table 4 and Figs. 8–9. Use the accompanying field_data folder with its own README, analysis scripts and 50 multichannel records. The same files are available in [Field_data.zip](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/download/v2.0.0/Field_data.zip). The field examples inside evaluation_data.zip are from an earlier analysis.
* Table 7 and Fig. 12. Run python evaluation/paired_picks.py for a standalone check of the paired timing analysis. Add --export paired to write the coordinates of the paired errors and their empirical cumulative distributions in a new directory. The quick start also prints Table 7. The rows in evaluation/timing_errors_ms.npy are 300 original traces, with six columns in this order: raw, band-pass, stationary wavelet, DeepDenoiser, CDiffSD and proposed. Entries are signed millisecond errors, with NaN for a missing pick. For the paired analysis all six picks must fall within 500 ms of the manual arrival. Settings were selected on the proposed outputs from the same events. The derived errors support recalculation of paired statistics. This release contains neither raw long records nor manual annotation files.

## Process new records

    python src/reproduce.py --input windows.npy --output clean_estimates.npy

Supply a real finite array shaped (number of traces, 1024) sampled at 1024 Hz, one second per row. Select windows around activity. After demeaning, each input peak is used to scale the window and restore its amplitude after inference. The output shape and units match the input. For longer records in the picking analysis, we used a hop of 512 samples, included a window ending at the last sample, weighted overlapping outputs by a Hann window floored at 0.001, and divided by the accumulated weights. Call arrival.pick_ms in src/arrival.py on nonzero records at 1024 Hz. It returns times in ms or NaN. For the original 1000 Hz picking dataset we resampled by 128/125 before applying the picker. The table uses complete records, not the synthetic quick-start windows.

## Training and implementation

With CUDA, check the training path without updating parameters. Use fresh working directories.

    python src/current_training_data.py --smoke --cache smoke/prepared.pt
    python src/train_current_waveform.py --smoke --check-only --variant direct_mask_adfr --data-cache smoke/prepared.pt --run-dir smoke/check --public-dir smoke/results

For a new full run, use the current protocol only. These commands generate 7000 training and 2000 validation records and run up to 300 epochs. A fresh run may differ across devices. Only load locally generated caches.

    python src/current_training_data.py --cache work/prepared.pt
    python src/train_current_waveform.py --variant direct_mask_adfr --data-cache work/prepared.pt --run-dir work/run --public-dir work/results

The selected checkpoint is work/run/best.pt. Training does not overwrite models/weights.pt. The training entry retains historical flags for internal model variants. Only the commands above are supported by this release. The training data generator is in mechanism_data_design.py. The independent target sampler is in mechanism_training_data.py. The test set is the archived set of 600 traces in synthetic_test.npz. The legacy data generator in pipeline.py is not used by these entry points. See pipeline.py for harmonic estimation, direct_mask_head.py for the two learned corrections and mask_space_adfr.py for the final update.
