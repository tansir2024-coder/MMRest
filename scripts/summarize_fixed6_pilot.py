"""Audit fixed-6 extension, original controls, and distinct best/last snapshots."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checkpoint_audit(path, epoch, rule):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    assert payload['epoch'] == epoch and payload['selection']['rule'] == rule
    assert payload['clusters']['count'] == payload['metric_config']['max_clusters'] == 6
    assert payload['reference_test_predictions'] is payload['reference_test_truths'] is None
    assert payload['optimizer_main']['state'] and payload['optimizer_metric']['matrix']['state']
    assert payload['optimizer_metric']['prototype']['state']
    assert payload['loader_states']['train'] is not None and payload['loader_states']['valid'] is not None
    digest = hashlib.sha256()
    for prefix in ('model', 'metric'):
        for name, value in payload[prefix].items():
            digest.update((prefix + name).encode())
            digest.update(value.contiguous().numpy().tobytes())
    return {'epoch': epoch, 'selection': payload['selection'], 'format_version': payload['format_version'],
            'model_metric_sha256': digest.hexdigest(), 'full_optimizer_and_loader_state_present': True}


def summarize(directory):
    plan = read(directory / 'plan.json')
    reference = read(ROOT / plan['spec']['reference_plan'])
    assert {r['variant'] for r in plan['runs']} == {'Fixed6S', 'Fixed6D'}
    assert plan['spec']['seeds'] == reference['spec']['seeds'] == [1111]
    source_changes = [p for p, h in reference['source_sha256'].items() if plan['source_sha256'].get(p) != h]
    assert {p.replace('\\', '/') for p in source_changes} == {'src/config.py', 'src/solver.py'}
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == h for p,h in plan['source_sha256'].items())
    originals = {r['variant']: r for r in reference['runs']}
    rows, initials = {}, []
    for row in plan['runs']:
        assert row['status'] == 'passed'
        variant, run = row['variant'], Path(row['run_dir'])
        control = originals['Fixed' + variant[-1]]
        original_run = Path(control['run_dir'])
        assert {k:v for k,v in row['config'].items() if k not in ('k','run_dir','save_last_checkpoint')} == {
            k:v for k,v in control['config'].items() if k not in ('k','run_dir')}
        result, trace = read(run/'result.json'), read(run/'epoch-trace.json')
        old_trace = read(original_run/'epoch-trace.json')
        initial, original_initial = read(run/'prototype-initialization.json'), read(original_run/'prototype-initialization.json')
        assert len(trace) == len(old_trace) == 12
        assert initial['feature_sha256'] == original_initial['feature_sha256']
        assert initial['train_modality_samples'] == original_initial['train_modality_samples'] == 3852
        assert initial['centers_sha256'] != original_initial['centers_sha256']
        for key in ('train_loss','valid_mae'):
            assert trace[0][key] == old_trace[0][key]
        initials.append(initial)
        assert result['stats']['train_batches'] == 252 and result['stats']['test_batches'] == 0
        assert result['metrics_split'] == 'validation'
        reloaded = {}
        for role, report_key in (('best','reload_report'), ('last','last_reload_report')):
            reload = read(row[report_key])
            epoch = result['metrics']['best_epoch'] if role == 'best' else 12
            assert reload['status'] == 'passed' and reload['epoch'] == epoch and reload['samples'] == 229
            assert reload['max_prediction_difference'] == 0 and reload['metric_state_unchanged']
            assert {Path(p).name for p in reload['dataset_reads']} == {'train.pkl','dev.pkl'}
            assert abs(reload['mae'] - trace[epoch-1]['valid_mae']) < 1e-6
            snapshot = checkpoint_audit(run/(role+'.pt'), epoch, 'validation' if role=='best' else 'validation_last')
            reloaded[role] = dict(snapshot, validation_mae=trace[epoch-1]['valid_mae'],
                                 acc5=reload['acc5'], acc7=reload['acc7'], max_prediction_difference=0.)
        same = reloaded['best']['model_metric_sha256'] == reloaded['last']['model_metric_sha256']
        assert same == (result['metrics']['best_epoch'] == 12)
        last_meta = read(run/'last-checkpoint.json')
        assert last_meta['epoch'] == 12 and last_meta['best_epoch'] == result['metrics']['best_epoch']
        assert last_meta['last_valid_mae'] == trace[-1]['valid_mae']
        rows[variant] = {'k':6, 'assignment':row['config']['prototype_assignment'],
                         'best':reloaded['best'], 'last':reloaded['last'],
                         'best_and_last_parameters_equal':same,
                         'best_train_argmax_modality_predictability':read(row['reload_report'])['train_argmax']['modality_predictability']}
    assert initials[0] == initials[1], 'Both k=6 controls must share initial centers'
    old_rows = {}
    for name, row in originals.items():
        assert row['status'] == 'passed'
        result = read(Path(row['run_dir'])/'result.json')
        reload = read(row['reload_report'])
        old_rows[name] = {'mae':result['metrics']['mae'], 'epoch':result['metrics']['best_epoch'],
                          'active_k':reload.get('gates',{}).get('active_k',7)}
    comparisons = {
        'Fixed6S_minus_Fixed7S':rows['Fixed6S']['best']['validation_mae']-old_rows['FixedS']['mae'],
        'Fixed6D_minus_Fixed7D':rows['Fixed6D']['best']['validation_mae']-old_rows['FixedD']['mae'],
        'GateS_minus_Fixed6S':old_rows['GateS']['mae']-rows['Fixed6S']['best']['validation_mae']}
    return {'status':'passed', 'scope':plan['scope'], 'seed':1111, 'train_samples':1284, 'validation_samples':229,
            'same_warmup_exact':True, 'same_preinitialization_features_exact':True,
            'same_k6_initial_centers_exact':True, 'k6_vs_k7_initial_centers_differ':True,
            'source_changes_since_reused_controls':source_changes,
            'source_change_scope':'optional final snapshot persistence and CLI; objective/model/optimizers unchanged',
            'new_rows':rows, 'reused_best_controls':old_rows, 'paired_best_validation_mae_differences':comparisons,
            'test_batches':0, 'limits':['single exploratory seed and 12 epochs',
                'k=6 from-scratch initialization differs from k=7 candidate initialization',
                'GateS is the reused selected model with 6 active slots; other gated best models have 7',
                'validation selected results, not generalization evidence',
                'last snapshots retain complete state but this trainer resumes only validation-best snapshots']}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=summarize(args.runs.resolve())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'new_rows':report['new_rows'],'comparisons':report['paired_best_validation_mae_differences']},indent=2))
