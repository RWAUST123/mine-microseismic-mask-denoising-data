"""Shared plots for the native monitor and the saved training figure."""
from __future__ import annotations

import csv


def read_history(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    return [{key: float(value) for key, value in row.items()} for row in rows if all(value not in ('', None) for value in row.values())]


def draw_history(figure, history, baseline):
    figure.clear()
    axes = figure.subplots(2, 2)
    if not history or baseline is None:
        for axis in axes.flat:
            axis.text(0.5, 0.5, 'Loading data / initializing...', ha='center', va='center', transform=axis.transAxes)
            axis.set_axis_off()
        return
    epoch = [row['epoch'] for row in history]
    blue, teal, orange, gray = '#355F93', '#267D85', '#B86B32', '#737373'
    train_label = 'Training (fixed-view eval)' if 'train_online_loss' in history[0] else 'Training (online)'
    axes[0, 0].plot(epoch, [row['train_loss'] for row in history], color=teal, label=train_label)
    axes[0, 0].plot(epoch, [row['validation_loss'] for row in history], color=blue, linestyle='--', label='Validation')
    axes[0, 0].axhline(baseline['validation_loss'], color=orange, linestyle=':', label='Initial estimate (epoch 0)')
    legacy = 'validation_tf_normalized' in history[0]
    axes[0, 0].set(title='Joint objective' if legacy else 'Independent-view waveform risk', ylabel='Normalized loss')
    axes[0, 0].ticklabel_format(axis='y', style='sci', scilimits=(-2, 2), useOffset=False)
    if legacy:
        axes[0, 1].plot(epoch, [row['validation_tf_normalized'] for row in history], color=blue, label='TF component')
        axes[0, 1].plot(epoch, [row['validation_time_normalized'] for row in history], color=teal, linestyle='--', label='Time component')
        axes[0, 1].set(title='Validation loss components (before 0.8 / 0.2)', ylabel='Normalized component')
    else:
        axes[0, 1].plot(epoch, [row['validation_snri'] for row in history], color=teal, label='Validation SNRI')
        axes[0, 1].set(title='Noise suppression (diagnostic only)', ylabel='SNRI (dB)')
    axes[1, 0].plot(epoch, [row['validation_wcc'] for row in history], color=blue, label='Validation WCC')
    axes[1, 0].axhline(baseline['validation_wcc'], color=orange, linestyle=':', label='Initial estimate')
    axes[1, 0].set(title='Waveform correlation (diagnostic only)', ylabel='WCC')
    axes[1, 0].ticklabel_format(axis='y', useOffset=False)
    correlations = [row['validation_wcc'] for row in history] + [baseline['validation_wcc']]
    middle = (max(correlations) + min(correlations)) / 2
    half_range = max(0.005, (max(correlations) - min(correlations)) * 0.6)
    axes[1, 0].set_ylim(middle - half_range, middle + half_range)
    axes[1, 1].plot(epoch, [row['validation_mse'] / baseline['validation_mse'] for row in history], color=teal, label='Validation / initial MSE')
    axes[1, 1].axhline(1, color=orange, linestyle=':', label='Initial estimate = 1')
    axes[1, 1].set(title='Waveform error (diagnostic only)', ylabel='Relative MSE')
    axes[1, 1].ticklabel_format(axis='y', useOffset=False)
    errors = [row['validation_mse'] / baseline['validation_mse'] for row in history] + [1]
    middle = (max(errors) + min(errors)) / 2
    half_range = max(0.01, (max(errors) - min(errors)) * 0.6)
    axes[1, 1].set_ylim(middle - half_range, middle + half_range)
    for axis in axes.flat:
        axis.set_xlabel('Epoch')
        axis.grid(axis='y', color='#E1E5EB', linewidth=0.5)
        axis.spines[['top', 'right']].set_visible(False)
        axis.legend(frameon=True, facecolor='white', framealpha=0.95, fontsize=8, loc='best')


def save_curve(history_path, status, output_directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 10, 'pdf.fonttype': 42}):
        figure = plt.figure(figsize=(11, 7.4), layout='constrained')
        draw_history(figure, read_history(history_path), status['baseline'])
        figure.savefig(output_directory / 'local_training_curves.png', dpi=180)
        figure.savefig(output_directory / 'local_training_curves.pdf')
        plt.close(figure)
