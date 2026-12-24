"""One local run: real residual-mask refinement, independent noisy-view targets.

Synthetic latent events create independent corruptions. Clean events are NOT
direct loss labels or checkpoint selectors. This is a new training information
condition; it is not single-observation pseudo-target self-training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np
import torch

from pipeline import BUILD, ROOT, SEED, metric_arrays
from independent_views import prepare_mask_data, sample_noisy_view, independent_view_terms
from mask_refinement import initialize_mask_model, predict_mask
from training_io import utc_now, write_json
from self_supervised_objective import OBJECTIVE_NAME, training_input_energy, risk_from_coefficients
from waveform_regions import waveform_regions


@torch.no_grad()
def evaluate(model, split, scales, batch_size, initial=False, diagnostics=False, objective='legacy_joint'):
    model.eval()
    totals = np.zeros(3)
    waves = []
    count = len(split['initial'])
    for start in range(0, count, batch_size):
        index = slice(start, start + batch_size)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            output = split['initial'][index] if initial else predict_mask(model, split, index)
        if objective == 'waveform':
            risk, waveform = risk_from_coefficients(output, split['noisy_target'][index], scales['input_energy'])
            totals[0] += float(risk.sum())
        else:
            joint, spectral, temporal, waveform = independent_view_terms(output, split, index, scales,
                split['noisy_target'][index], split['noisy_target_spectrum'][index])
            totals += np.array([float(value.sum()) for value in (joint, spectral, temporal)])
        if diagnostics:
            waves.append(waveform.cpu().numpy())
    result = {'loss': totals[0] / count}
    if objective == 'legacy_joint':
        result.update(tf_normalized=totals[1] / count, time_normalized=totals[2] / count)
    if diagnostics:
        prediction = np.concatenate(waves)
        clean, noisy = split['clean'].cpu().numpy(), split['x'].cpu().numpy()
        metrics = metric_arrays(prediction, clean, noisy)
        result.update(mse=float(metrics['MSE'].mean()), wcc=float(metrics['WCC'].mean()), snri=float(metrics['SNRI'].mean()))
        projection = (prediction.astype(float) * clean).sum(axis=1) / (clean.astype(float) ** 2).sum(axis=1)
        result['projection_median'] = float(np.median(projection))
        peak_ratio = np.abs(prediction).max(axis=1) / np.abs(clean).max(axis=1)
        result['peak_ratio_median'] = float(np.median(peak_ratio))
        result['peak_relative_error_median'] = float(np.median(np.abs(peak_ratio - 1)))
        event = np.abs(clean) >= .01 * np.abs(clean).max(axis=1, keepdims=True)
        tail = (waveform_regions(clean)['tail'] if objective == 'waveform' else
                event & (np.arange(1024)[None] > np.abs(clean).argmax(axis=1)[:, None] + 82))
        error = (prediction.astype(float) - clean) ** 2
        result['event_mse'] = float(((error * event).sum(1) / event.sum(1)).mean())
        present = tail.any(1)
        result['tail_mse'] = float(((error * tail).sum(1)[present] / tail.sum(1)[present]).mean()) if present.any() else 0.
        denominator = (clean.astype(float) ** 2 * tail).sum(1)
        result['tail_projection_median'] = float(np.median((prediction.astype(float) * clean * tail).sum(1)[present] / denominator[present])) if present.any() else 0.
    return result


def main(default_objective='legacy_joint', default_architecture='legacy_latent'):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--public-dir', type=Path, default=ROOT / ('outputs/current_waveform_training' if default_objective == 'waveform' else 'outputs'))
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--architecture', choices=('legacy_latent', 'mask_chain'), default=default_architecture)
    parser.add_argument('--variant', choices=('full', 'fixed_fusion', 'amgf_only', 'direct_mask', 'mask_amgf', 'mask_amgf_adfr', 'fixed_fusion_ref', 'direct_mask_adfr'))
    parser.add_argument('--data-protocol', choices=('original', 'targeted', 'mixed', 'mechanism', 'current'), default='current' if default_objective == 'waveform' else 'original')
    parser.add_argument('--data-cache', type=Path)
    parser.add_argument('--objective', choices=('waveform', 'legacy_joint'), default=default_objective)
    parser.add_argument('--check-only', action='store_true', help='Prepare configuration and evaluate epoch 0; no optimizer steps.')
    args = parser.parse_args()
    if args.variant is None:
        args.variant = 'mask_amgf_adfr' if args.architecture == 'mask_chain' else 'full'
    current_variant = args.variant in ('direct_mask', 'mask_amgf', 'mask_amgf_adfr', 'fixed_fusion_ref', 'direct_mask_adfr')
    if current_variant != (args.architecture == 'mask_chain'):
        parser.error('Select a current mask-chain variant or explicitly select a legacy_latent variant.')
    if args.data_protocol=='current' and (args.architecture!='mask_chain' or args.objective!='waveform'):
        parser.error('Current data is paired with the mask_chain architecture and waveform objective; legacy reproduction uses its historical data protocol.')
    run, public = args.run_dir.resolve(), args.public_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    public.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    status = {'state': 'initializing', 'pid': os.getpid(), 'run_directory': str(run), 'started_utc': utc_now(),
        'epoch': 0, 'batch': 0, 'max_epochs': 2 if args.smoke else args.epochs,
        'baseline': None, 'best_epoch': 0, 'best_validation_loss': None, 'patience': 40,
        'training_protocol': 'residual_mask_independent_views_v1', 'variant': args.variant,
        'message': 'Preparing mask inputs and independent noisy references.'}
    last_published = 0.0
    def publish(**updates):
        nonlocal last_published
        status.update(updates)
        status.update(updated_utc=utc_now(), elapsed_seconds=time.perf_counter() - started)
        write_json(run / 'status.json', status)
        write_json(public / 'local_training_status.json', status)
        last_published = time.perf_counter()
    publish()
    write_json(public / 'local_training_result.json', {'state': 'initializing', 'run_directory': str(run), 'training_protocol': status['training_protocol']})
    (public / 'local_training_result.md').write_text('# Training in progress\n', encoding='utf-8')
    history_path = public / 'local_training_history.csv'
    try:
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision('high')
        if args.data_protocol == 'current':
            from current_training_data import prepare_current_data, sample_current_view, CACHE
            source_cache=args.data_cache or CACHE
            data,scales,protocol=prepare_current_data(smoke=args.smoke,cache_path=source_cache)
            noisy_sampler=sample_current_view
            status['training_protocol']=protocol['format']
        elif args.data_protocol == 'mechanism':
            from mechanism_training_data import prepare_mechanism_data, sample_mechanism_view, CACHE
            source_cache = args.data_cache or (CACHE.parent / 'smoke/prepared.pt' if args.smoke else CACHE)
            data, scales, protocol = prepare_mechanism_data(smoke=args.smoke, cache_path=source_cache)
            noisy_sampler = sample_mechanism_view
            status['training_protocol'] = protocol['format']
        elif args.data_protocol == 'mixed':
            from mixed_training_data import prepare_mixed_data, sample_mixed_view, MIXED_CACHE
            source_cache = args.data_cache or MIXED_CACHE
            data, scales, protocol = prepare_mixed_data(smoke=args.smoke, cache_path=source_cache)
            noisy_sampler = sample_mixed_view
            status['training_protocol'] = protocol['format']
        elif args.data_protocol == 'targeted':
            from targeted_training_data import prepare_targeted_data, sample_targeted_view, CACHE
            source_cache = args.data_cache or (CACHE.with_name('smoke.pt') if args.smoke else CACHE)
            data, scales, protocol = prepare_targeted_data(smoke=args.smoke, cache_path=source_cache)
            noisy_sampler = sample_targeted_view
            status['training_protocol'] = protocol['format']
        else:
            data, scales, protocol = prepare_mask_data(smoke=args.smoke)
            noisy_sampler = sample_noisy_view
            source_cache = BUILD / 'prepared.pt'
        train, validation = data['train'], data['validation']
        evaluate_run = partial(evaluate, objective=args.objective)
        if args.objective == 'waveform':
            scales = {'input_energy': training_input_energy(train['x'])}
            for split in data.values():
                split.pop('weights', None)
                split.pop('noisy_target_spectrum', None)
        def training_risk(output, split, index, target):
            if args.objective == 'waveform':
                return risk_from_coefficients(output, target, scales['input_energy'])[0]
            return independent_view_terms(output, split, index, scales, target)[0]
        if args.architecture == 'mask_chain':
            from mask_chain_network import initialize_chain_model, initial_chain_spectrum
            model = initialize_chain_model('cuda', SEED, args.variant)
            for split in data.values():
                split['initial'] = initial_chain_spectrum(split['residual'])
        elif args.variant == 'full':
            model = initialize_mask_model('cuda', SEED)
        else:
            from mask_ablation import initialize_ablation_model
            model = initialize_ablation_model('cuda', SEED, args.variant)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        progress_delta = 1e-4 if args.objective == 'waveform' else 1e-6
        progress_mode = 'rel' if args.objective == 'waveform' else 'abs'
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5,
            patience=10, threshold=progress_delta, threshold_mode=progress_mode, min_lr=1e-6)
        generator = torch.Generator(device='cuda').manual_seed(SEED + 100)
        batch_size = 30 if args.smoke else 512
        configuration = {'model': type(model).__name__, 'variant': args.variant,
            'training_protocol': status['training_protocol'],
            'amgf_enabled': args.variant != 'fixed_fusion', 'adfr_enabled': args.variant == 'full',
            'fusion_rule': 'fixed 0.5 mean' if args.variant == 'fixed_fusion' else 'attention-mapped gated fusion',
            'seed': SEED, 'objective': OBJECTIVE_NAME if args.objective == 'waveform' else 'legacy_joint_0_8_0_2',
            'train_records': len(train['initial']), 'validation_records': len(validation['initial']),
            'max_epochs': status['max_epochs'], 'batch_size': batch_size, 'scales': scales,
            'mask_range': [0, 1], 'decoder_output': 'real retention mask correction; P=M*R',
            'adfr_increment': 'ungated aligned local minus global reference', 'state_phase': 'cos(2 phi), sin(2 phi)',
            'training_target_seed': SEED + 100, 'validation_target_seed': SEED + 200, 'training_monitor_seed': SEED + 300,
            'optimizer': 'AdamW', 'initial_learning_rate': 1e-4, 'weight_decay': 1e-4,
            'scheduler': f'ReduceLROnPlateau, factor 0.5, patience 10, {progress_mode} threshold {progress_delta}',
            'minimum_learning_rate': 1e-6, 'minimum_epochs_before_early_stop': 80, 'patience': 40, 'min_delta': progress_delta,
            'improvement_mode': progress_mode,
            'early_stop_requires_minimum_learning_rate': True,
            'checkpoint_selection': f'independent-noisy-target validation {args.objective} loss; includes epoch 0',
            'clean_waveform_directly_used_as_loss_target': False, 'clean_metrics_used_for_checkpoint_selection': False,
            'test_evaluated': False, 'smoke': args.smoke, 'data_protocol': protocol,
            'trainable_parameters': sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            'total_parameters': sum(parameter.numel() for parameter in model.parameters()), 'device': torch.cuda.get_device_name(0)}
        if args.objective == 'legacy_joint':
            configuration['alpha'] = .8
        else:
            configuration.update(spectral_loss=False, autocorrelation_loss_weight=False,
                arrival_or_amplitude_labels=False, target_uses_input_scale=True)
        configuration['architecture'] = args.architecture
        if args.architecture == 'mask_chain':
            configuration.update(amgf_enabled=args.variant in ('mask_amgf','mask_amgf_adfr'),adfr_enabled=args.variant in ('mask_amgf_adfr','direct_mask_adfr'),
                fusion_rule='fixed 0.5 feature mean and large decoder' if args.variant=='fixed_fusion_ref' else 'common global/local context heads; direct mask logit or background-reference parameterization',
                decoder_output='real residual-spectrum retention mask; P=M*R',
                adfr_increment='local time-frequency mask log-odds correction',
                adfr_reference_gain_enabled=False,
                state_phase='local relative complex moments; absolute phase context omitted',
                phase_condition_used=args.variant in ('mask_amgf_adfr','direct_mask_adfr'),
                mask_temperature=.1,power_epsilon_fraction=1e-7,local_descriptor_frames=3,
                STFT={'sample_rate':1024,'n_fft':256,'hop':128,'center':True,'frequency_bins':129},
                initialization='common continuous-excess mask; zero calibration heads',
                local_geometry='2D frequency/time convolutions; frequency pooling preserves all 9 time frames',
                architecture_version='mask_chain_tf2d_v2',
                comparison='three matched small heads plus a fixed-fusion large-decoder reference, all sharing current 2D encoders')
            if args.variant=='fixed_fusion_ref':configuration['amgf_enabled']=False
            if args.variant=='direct_mask_adfr':
                configuration.update(mask_head_parameterization='direct mask log-odds correction',
                    background_reference_mode='fixed observed residual power median plus numerical floor',
                    learned_background_reference_calibration=False,
                    architecture_version='mask_chain_tf2d_v2_direct_adfr',
                    comparison='one additional direct-mask plus ADFR run; previous frozen configurations are reused')
        from mask_ablation import state_fingerprint
        configuration['shared_initial_state_sha256'] = state_fingerprint(model.state_dict())
        if args.architecture == 'mask_chain':
            configuration['initial_backbone_sha256'] = state_fingerprint({key:value for key,value in model.state_dict().items()
                if key.startswith(('global_encoder.','local_encoder.','local_projection.'))})
        snapshot = run / 'source'
        snapshot.mkdir(exist_ok=True)
        files = [BUILD / name for name in ('pipeline.py', 'mask_refinement.py', 'independent_views.py',
            'selective_temporal_weight.py', 'training_io.py', 'train_mask_local.py', 'local_training_plot.py', 'waveform_regions.py')]
        files.extend(BUILD / name for name in ('amgf_model.py', 'adfr_residual_model.py'))
        files.append(BUILD / 'mask_ablation.py')
        if args.objective == 'waveform':
            files.extend(BUILD / name for name in ('self_supervised_objective.py', 'train_current_waveform.py'))
        if args.architecture == 'mask_chain':
            files.extend(BUILD / name for name in ('mask_chain_network.py', 'mask_space_amgf.py', 'mask_space_adfr.py', 'local_tf_encoder.py', 'direct_mask_head.py'))
        if args.data_protocol in ('targeted', 'mixed'):
            files.extend(BUILD / name for name in ('targeted_training_data.py', 'targeted_data_preview.py'))
        if args.data_protocol == 'mixed':
            files.append(BUILD / 'mixed_training_data.py')
        if args.data_protocol == 'mechanism':
            files.extend(BUILD / name for name in ('mechanism_training_data.py', 'mechanism_data_design.py', 'targeted_data_preview.py'))
        if args.data_protocol == 'current':
            files.extend(BUILD / name for name in ('current_training_data.py','mechanism_training_data.py','mechanism_data_design.py','targeted_data_preview.py'))
        configuration['source_sha256'] = {}
        for source in files:
            shutil.copy2(source, snapshot / source.name)
            configuration['source_sha256'][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
        configuration['data_protocol_name'] = args.data_protocol
        configuration['source_prepared_path'] = str(source_cache)
        with source_cache.open('rb') as stream:
            configuration['source_prepared_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
        write_json(run / 'configuration.json', configuration)
        write_json(public / 'local_training_configuration.json', configuration)
        baseline = {'validation_' + key: value for key, value in evaluate_run(model, validation, scales, batch_size, initial=True, diagnostics=True).items()}
        baseline_train = evaluate_run(model, train, scales, batch_size, initial=True)
        if args.check_only:
            result = dict(state='checked', optimizer_steps=0, objective=configuration['objective'],
                baseline=baseline, training_baseline=baseline_train, configuration=configuration, run_directory=str(run))
            write_json(run / 'preflight.json', result)
            write_json(public / 'current_objective_preflight.json', result)
            write_json(public / 'local_training_result.json', result)
            (public / 'local_training_result.md').write_text(
                '# Check only. No model updates.\n', encoding='utf-8')
            publish(state='checked', baseline=baseline, message='Configuration and epoch-0 check completed; no optimizer updates.')
            print(f'CHECKED objective={configuration["objective"]} optimizer_steps=0', flush=True)
            return
        baseline_generator = torch.Generator(device='cuda').manual_seed(SEED + 400)
        baseline_noisy_target = noisy_sampler(train, slice(None), baseline_generator)
        baseline_online_loss = float(training_risk(train['initial'], train, slice(None), baseline_noisy_target).mean())
        best_loss = significant_loss = baseline['validation_loss']
        best_epoch, stale = 0, 0
        publish(state='running', baseline=baseline, best_validation_loss=best_loss, best_epoch=0,
            device=configuration['device'], train_records=len(train['initial']), validation_records=len(validation['initial']),
            batches_per_epoch=(len(train['initial']) + batch_size - 1) // batch_size,
            learning_rate=1e-4, stale_epochs=0, early_stop_eligible=False)
        def checkpoint(path, epoch, metrics, include_optimizer=False):
            value = {'model': model.state_dict(), 'epoch': epoch, 'configuration': configuration,
                'validation': metrics, 'best_epoch': best_epoch, 'best_validation_loss': best_loss}
            if include_optimizer:
                value.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    noise_generator_state=generator.get_state(), torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state_all())
            temporary = path.with_name(path.name + '.tmp')
            torch.save(value, temporary)
            os.replace(temporary, path)
        checkpoint(run / 'best.pt', 0, baseline)
        row = {'epoch': 0, **{'train_' + key: value for key, value in baseline_train.items()}, **baseline,
            'train_online_loss': baseline_online_loss, 'learning_rate': 1e-4, 'elapsed_seconds': time.perf_counter() - started}
        print(f'BASELINE validation={best_loss:.8f} MSE={baseline["validation_mse"]:.8f} WCC={baseline["validation_wcc"]:.5f}', flush=True)
        with history_path.open('w', encoding='utf-8-sig', newline='') as history_stream:
            writer = csv.DictWriter(history_stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            history_stream.flush()
            reason = 'max_epochs'
            metrics = baseline
            for epoch in range(1, status['max_epochs'] + 1):
                model.train()
                permutation = torch.randperm(len(train['initial']), device='cuda')
                if epoch == 1:
                    stream_check={'permutation_sha256':hashlib.sha256(permutation.cpu().numpy().tobytes()).hexdigest()}
                online_total = 0.0
                used_lr = optimizer.param_groups[0]['lr']
                publish(epoch=epoch, batch=0, learning_rate=used_lr)
                for batch, start in enumerate(range(0, len(permutation), batch_size), 1):
                    index = permutation[start:start + batch_size]
                    noisy_target = noisy_sampler(train, index, generator)
                    if epoch == 1 and batch == 1:
                        stream_check['first_batch_target_sha256']=hashlib.sha256(noisy_target.cpu().numpy().tobytes()).hexdigest()
                        write_json(run/'training_stream_check.json',stream_check)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        prediction = predict_mask(model, train, index)
                    loss = training_risk(prediction, train, index, noisy_target).mean()
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError(f'Non-finite loss at epoch {epoch}, batch {batch}')
                    loss.backward()
                    if args.objective == 'waveform':
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                    optimizer.step()
                    online_total += float(loss.detach()) * len(index)
                    if time.perf_counter() - last_published >= .5:
                        publish(batch=batch)
                training = evaluate_run(model, train, scales, batch_size)
                metrics = {'validation_' + key: value for key, value in evaluate_run(model, validation, scales, batch_size, diagnostics=True).items()}
                scheduler.step(metrics['validation_loss'])
                next_lr = optimizer.param_groups[0]['lr']
                if metrics['validation_loss'] < best_loss:
                    best_loss, best_epoch = metrics['validation_loss'], epoch
                    checkpoint(run / 'best.pt', epoch, metrics)
                improvement_limit = significant_loss * (1 - progress_delta) if progress_mode == 'rel' else significant_loss - progress_delta
                if metrics['validation_loss'] < improvement_limit:
                    significant_loss, stale = metrics['validation_loss'], 0
                else:
                    stale += 1
                if next_lr < used_lr:
                    stale = 0
                row = {'epoch': epoch, **{'train_' + key: value for key, value in training.items()}, **metrics,
                    'train_online_loss': online_total / len(train['initial']), 'learning_rate': used_lr,
                    'elapsed_seconds': time.perf_counter() - started}
                writer.writerow(row)
                history_stream.flush()
                eligible = epoch >= 80 and next_lr <= 1e-6 * (1 + 1e-8)
                publish(latest=row, batch=batch, best_validation_loss=best_loss, best_epoch=best_epoch,
                    stale_epochs=stale, early_stop_eligible=eligible,
                    message='Independent-noise-view mask training; clean metrics are diagnostic only.')
                if epoch % 10 == 0:
                    checkpoint(run / 'last.pt', epoch, metrics, True)
                if epoch == 1 or epoch % 10 == 0:
                    print(f'EPOCH {epoch} train_fixed={training["loss"]:.7f} validation={metrics["validation_loss"]:.7f} MSE={metrics["validation_mse"]:.8f} WCC={metrics["validation_wcc"]:.5f} best={best_epoch}', flush=True)
                if (run / 'STOP_REQUESTED').exists():
                    reason = 'user_stop'
                    break
                if eligible and stale >= 40:
                    reason = 'early_stop'
                    break
        checkpoint(run / 'last.pt', epoch, metrics, True)
        shutil.copy2(history_path, run / 'history.csv')
        selected = torch.load(run / 'best.pt', weights_only=False, map_location='cpu')['validation']
        summary = {'state': 'stopped' if reason == 'user_stop' else 'completed', 'stop_reason': reason,
            'epochs': epoch, 'best_epoch': best_epoch, 'baseline': baseline, 'selected': selected,
            'last': metrics, 'configuration': configuration, 'run_directory': str(run),
            'seconds': time.perf_counter() - started, 'finished_utc': utc_now(), 'test_evaluated': False}
        write_json(run / 'result.json', summary)
        write_json(public / 'local_training_result.json', summary)
        text = f'''# Training report

Epochs {epoch}, best epoch {best_epoch}, reason {reason}.

| Metric | Initial | Selected | Last |
|---|---:|---:|---:|
| Validation loss | {baseline["validation_loss"]:.8f} | {selected["validation_loss"]:.8f} | {metrics["validation_loss"]:.8f} |
| MSE | {baseline['validation_mse']:.8f} | {selected['validation_mse']:.8f} | {metrics['validation_mse']:.8f} |
| WCC | {baseline['validation_wcc']:.6f} | {selected['validation_wcc']:.6f} | {metrics['validation_wcc']:.6f} |
| Mean SNRI (dB) | {baseline["validation_snri"]:.3f} | {selected["validation_snri"]:.3f} | {metrics["validation_snri"]:.3f} |

![Training curves](local_training_curves.png)

See history.csv for the training and validation losses.
'''
        (public / 'local_training_result.md').write_text(text, encoding='utf-8')
        (run / 'result.md').write_text(text, encoding='utf-8')
        publish(state='saving', stop_reason=reason, message='Saving final curves and checkpoints.')
        from local_training_plot import save_curve
        save_curve(history_path, status, public)
        publish(state=summary['state'], stop_reason=reason, result_path=str(public / 'local_training_result.json'), message='Mask training finished; all results saved.')
        print(f'FINISHED {reason} epochs={epoch} best={best_epoch}', flush=True)
    except Exception:
        detail = traceback.format_exc()
        (run / 'failure.txt').write_text(detail, encoding='utf-8')
        publish(state='failed', message=detail.splitlines()[-1], failure_path=str(run / 'failure.txt'))
        raise


if __name__ == '__main__':
    main()
