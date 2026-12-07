"""Audit paired initialization, gate schedule/gradients and validation reloads."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def summarize(directory):
    plan = read(directory / 'plan.json')
    assert len(plan['spec']['seeds']) == 1, 'This summary is explicitly a single-seed pilot'
    assert {r['variant'] for r in plan['runs']} == {'FixedS', 'FixedD', 'GateS', 'GateD', 'GateS0', 'GateD0'}
    rows, traces, initials = {}, {}, []
    for row in plan['runs']:
        assert row['status'] == 'passed'
        name, run = row['variant'], Path(row['run_dir'])
        result, trace = read(run / 'result.json'), read(run / 'epoch-trace.json')
        reload = read(row['reload_report'])
        initial = read(run / 'prototype-initialization.json')
        initials.append(initial)
        config = row['config']
        assert result['stats']['test_batches'] == 0 and result['metrics_split'] == 'validation'
        assert len(trace) == config['num_epochs'] == 12
        assert reload['samples'] == 229 and reload['metric_state_unchanged']
        assert reload['max_prediction_difference'] <= 1e-6
        assert {Path(p).name for p in reload['dataset_reads']} == {'train.pkl', 'dev.pkl'}
        trajectory = []
        gated = config['prototype_gate'] != 'none'
        gate_gradients = []
        for epoch in trace:
            pop = epoch.get('prototype_full_train')
            if not pop:
                continue
            if gated:
                g = pop['gates']
                expected = min(1., max(0., (epoch['epoch'] - config['prototype_gate_start_epoch'] + 1)
                                      / config['prototype_gate_ramp_epochs']))
                assert abs(g['strength'] - expected) < 1e-6
                assert g['active_k'] == len(g['active_indices']) >= 1 and g['active_indices'][0] == 0
                grads = epoch['prototype_first_train_batch_gradient_norms_eta_scaled']
                assert grads['task']['gate_logits'] == 0
                if expected > 0:
                    assert grads['semantic']['gate_logits'] > 0
                    assert (grads['capacity']['gate_logits'] > 0) == (config['prototype_gate_penalty'] > 0)
                    gate_gradients.append({'epoch': epoch['epoch'], **{k: v['gate_logits'] for k, v in grads.items()}})
                trajectory.append({'epoch': epoch['epoch'], **g})
        rows[name] = {
            'validation_mae': result['metrics']['mae'], 'best_epoch': result['metrics']['best_epoch'],
            'last_epoch_validation_mae': trace[-1]['valid_mae'],
            'best_active_k': reload.get('gates', {}).get('active_k', config['k']),
            'best_gates': reload.get('gates'), 'last_gates': trajectory[-1] if trajectory else None,
            'trajectory': trajectory, 'gate_gradients_eta_scaled_first_batch': gate_gradients,
            'best_train_occupancy': reload['train_weighted']['occupancy'],
            'best_train_effective_usage': reload['train_weighted']['effective_usage'],
            'best_train_argmax_modality_predictability': reload['train_argmax']['modality_predictability'],
            'max_reload_prediction_difference': reload['max_prediction_difference'],
            'reload_state_unchanged': reload['metric_state_unchanged'], 'test_batches': 0}
        traces[name] = trace
    assert all(i == initials[0] for i in initials), 'Initialization must match exactly'
    assert initials[0]['train_modality_samples'] == 3 * 1284
    for name in rows:
        assert traces[name][0]['valid_mae'] == traces['FixedS'][0]['valid_mae']
        assert traces[name][0]['train_loss'] == traces['FixedS'][0]['train_loss']
    for suffix in ('S', 'D'):
        reference = traces['Fixed' + suffix]
        for name in ('Gate' + suffix, 'Gate' + suffix + '0'):
            for i in (1, 2):
                for key in ('train_loss', 'valid_mae'):
                    assert traces[name][i][key] == reference[i][key], (name, i, key)
    comparisons = {}
    for suffix in ('S', 'D'):
        for a, b in [('Gate' + suffix, 'Fixed' + suffix), ('Gate' + suffix + '0', 'Fixed' + suffix),
                     ('Gate' + suffix, 'Gate' + suffix + '0')]:
            comparisons[a + '_minus_' + b] = rows[a]['validation_mae'] - rows[b]['validation_mae']
    return {'status': 'passed', 'scope': plan['scope'], 'seed': plan['spec']['seeds'][0],
            'epochs_per_cell': 12, 'train_samples': 1284, 'validation_samples': 229,
            'paired_initialization_exact': True, 'warmup_exact': True,
            'pre_gate_epochs_2_3_exact_within_assignment': True,
            'rows': rows, 'paired_mae_differences': comparisons,
            'interpretation_limits': ['single reused exploratory seed; short training budget',
                                      'best epoch may precede gate activation',
                                      'soft capacity is not the thresholded active count',
                                      'task prediction has no direct gate gradient',
                                      'no test data and no performance/generalization claim']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.runs.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: {k: v for k, v in row.items() if k in
                           ('validation_mae', 'best_epoch', 'best_active_k', 'last_gates')}
                      for key, row in report['rows'].items()}, indent=2))
