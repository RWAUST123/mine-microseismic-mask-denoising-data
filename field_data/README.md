# Field spectral analysis

Run the following commands from this directory in an environment with Python, NumPy, pandas, SciPy and Matplotlib. The figures use Times New Roman.

    python window_power.py
    python bands.py
    python merge.py
    python plot_traces.py

The second command regenerates all CSV tables with the prefix bands_. The merge script requires pypdf and places the two original figures on one page. The final command generates Fig. 9. Computation starts from the archived inputs and model outputs. Model training and the independent arrival-picking study are outside this package.

## Data layout

sites.csv uses study identifiers E01–E25 for roadway excavation and F01–F25 for roof fracturing. The site labels distinguish Shanxi (excavation) from Shaanxi (fracturing). Sort by position within each site. Each record occupies twelve consecutive rows in arrays.npz, in channel order 1 to 12. Each row contains one second at 1024 Hz. The excavation and fracturing subsets each comprise 25 sets of synchronized 12-channel windows. The inputs and outputs in arrays.npz are already on the same input amplitude scale. The *_scale arrays record the input peaks. Do not multiply the supplied waveforms by them again. The index column of examples.csv is zero based within each site and channel numbers start at 1. Arrays are keyed by site and method. The arrays for the proposed method use identical network weights at both sites.

## Reproducing the time-window and fracturing results in Section 3.4

Run window_power.py to reproduce window_traces.csv, window_records.csv, window_summary.csv and fracturing_bands.csv. For each proposed-method output and its input, calculate 10 log10 of the input-to-output power ratio in the untapered background [0, 0.15) s and activity [0.30, 0.70) s windows. Sample times are n/1024 seconds. Compute both ratios per trace before taking channel medians in each record, followed by the median across records per site. Compare the two columns of window_records.csv to check the direction of the difference in each record. The optional contrast gain is calculated per trace before taking any medians. No clean field reference enters these ratios.

For the fracturing spectrum, locate the two largest local maxima of the normalized median input background spectrum in Fig. 9c. The maxima occur at 50 and 150 Hz. The script uses the same Hann periodograms, bandwidth and aggregation as Table 4 to measure attenuation during the packet. For this within-site comparison, the two intervals of 40–60 and 140–160 Hz are evaluated separately. The records in fracturing_bands.csv give median attenuation over the channels in each record. Take the median of each column over all 25 records to recover 16.03 and 0.28 dB. Table 4 uses a different pair of bands for the common comparison across sites.

## Reproducing Table 4

Select region = activity and width = 10 in bands_summary.csv. Use bandpass, swt, deepdenoiser, uam, cdiffsd and proposed, in that order. Columns attenuation, abs_outside and residual_out_pct provide the three values for each mine. Round only after aggregation. The band mask is the union of the bins within the stated half-width of 200 and 400 Hz, including both endpoints. These frequencies were identified in excavation input spectra and transferred unchanged to the fracturing data. They are not model inputs.

For each channel, compute a periodic Hann periodogram with a 1024-point transform over samples [308,717) for activity or [0,154) for background. Both intervals are zero based. Sum the spectral powers of the two bands before computing the ratio. Attenuation is the input-to-output power ratio in dB within the bands. Absolute out-of-band change is the absolute dB ratio outside the bands. The residual is the input minus the output. residual_out_pct is residual power outside the bands as a percentage of input power there. residual_in_pct is power in the two bands as a percentage of total residual power. An output with zero power can yield infinite attenuation, and undefined fractions are missing. No activity window has zero total output power. The background summaries include zero counts.

bands_traces.csv reports channel-level values. bands_records.csv takes the channel median within each record. bands_summary.csv takes medians over the 25 records. bands_paired.csv counts within-record comparisons against each baseline. The both column requires higher attenuation and smaller absolute out-of-band change. Fig. 8 combines the original sets of four examples for roof fracturing and roadway excavation. The row indices are listed in examples.csv. Original8.pdf and Original9.pdf contain the upper and lower groups in Fig. 8, respectively. Fig. 9 divides each spectrum by the corresponding total input power and uses successive channel and record medians at each frequency.
