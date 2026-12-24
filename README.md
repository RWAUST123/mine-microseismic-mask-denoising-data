# Learning structured log-odds corrections for waveform-preserving denoising of mine microseismic signals

Rui Wang, Nan Li, Enyuan Wang, Junjie Li, Xiaoran Wang and Ziyang Zhu

This repository contains the Python implementation, trained network and analysis data for denoising mine microseismic waveforms. A harmonic estimate of the periodic background and a residual power reference guide two learned log-odds corrections. Local phase and power measurements refine the estimates.

## Run a first example

Download [v2.0.0](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/tag/v2.0.0) or clone this repository. Use Python 3.13 in a fresh virtual environment. Run the following commands from the repository root.

    python -m pip install -r requirements.txt
    python src/reproduce.py
    python evaluation/paired_picks.py

The first script denoises three synthetic traces on the CPU and checks their predictions against the archived results. It also prints the timing metrics. The second script independently checks the paired arrival counts. The examples run offline once dependencies are installed.

## Reproduce the study

| Analysis | Inputs and instructions |
| --- | --- |
| Training and inference | [User guide](docs/REPRODUCTION.md), [source](src), [model weights](models/weights.pt) and [example](examples/example.npz) |
| Synthetic tests and ablations (Tables 3, 5 and 6) | [Evaluation archive](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/download/v2.0.0/evaluation_data.zip) and [reference results](evaluation/expected_results.txt) for 600 test records |
| Field comparison (Table 4 and Figs. 8–9) | [Current field data and scripts](field_data/README.md) for 25 excavation and 25 roof-fracturing records, each with 12 channels |
| P-wave arrival times (Table 7 and Fig. 12) | [Paired evaluation](evaluation/paired_picks.py) and derived signed errors from an independent set of 300 traces, of which 259 meet the common 500 ms criterion |

For the training and validation inputs, see the [7,000 training and 2,000 validation records](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/download/v2.0.0/synthetic_training_validation.zip). The [data dictionary](DATA_DICTIONARY.md) describes the arrays. All study files are available from [release v2.0.0](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/tag/v2.0.0). For Table 4 and Figs. 8–9, use [Field_data.zip](https://github.com/RWAUST123/mine-microseismic-mask-denoising-data/releases/download/v2.0.0/Field_data.zip) or the field_data directory. The field examples inside evaluation_data.zip are from an earlier analysis.

## License and attribution

The [MIT License](LICENSE) applies to the original Python source code in this repository. It does not cover the trained weights, waveform datasets, numerical results or figures. No additional license for these materials is granted here. Third-party dependencies retain their own licenses.

[Citation metadata](CITATION.cff) identify this software version. For code questions, contact Rui Wang (TB24020030A41@cumt.edu.cn). For manuscript correspondence, contact Nan Li (linan@cumt.edu.cn).
