"""Audit matched single-seed controls; no test data and no training."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--runs', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def finite(value):
    if isinstance(value, dict):
        for item in value.values(): finite(item)
    elif isinstance(value, list):
        for item in value: finite(item)
    elif isinstance(value, float):
        assert math.isfinite(value)

configs, inits, sources, warmups, summary = [], [], [], [], {}
for name in ('H7', 'S7', 'D7'):
    run = args.runs / name / '1111'
    config, result, trace = [read(run / file) for file in ('config.json', 'result.json', 'epoch-trace.json')]
    assert result['status'] == 'passed' and result['metrics_split'] == 'validation'
    assert result['stats']['test_batches'] == 0 and not list(run.glob('*.test-predictions.pt'))
    assert config['skip_test'] and not result['smoke_only']
    assert config['n_train'] == 1284 and config['n_valid'] == 229
    eligible = [row for row in trace if row['prototype_initialized']]
    best = min(eligible, key=lambda row: row['valid_mae'])
    assert best['epoch'] == result['metrics']['best_epoch']
    assert abs(best['valid_mae'] - result['metrics']['mae']) < 1e-6
    assert len(trace) == best['epoch'] + config['patience'] or len(trace) == config['num_epochs']
    pop = read(run / 'best-prototype-population.json')
    # Restoring weights does not rewind the training loader for inference-only
    # reloads. Different padding/batch order can introduce small FP32 differences.
    for key in ('occupancy', 'sentiment_mean', 'sentiment_std', 'mean_assignment_entropy', 'effective_usage'):
        np.testing.assert_allclose(pop[key], best['prototype_full_train'][key], rtol=1e-5, atol=1e-5)
    assert pop['samples_modalities'] == 3852
    assert abs(sum(pop['occupancy']) - 1) < 1e-5
    reload = read(args.runs / 'reload' / (name + '.json'))
    assert reload['status'] == 'passed' and reload['samples'] == 229
    assert {Path(p).name for p in reload['dataset_reads']} == {'train.pkl', 'dev.pkl'}
    assert reload['train_argmax']['samples_modalities'] == 3852
    finite(trace)
    configs.append({k: v for k, v in config.items() if k not in ('run_dir', 'prototype_assignment')})
    inits.append(read(run / 'prototype-initialization.json'))
    warmups.append(trace[0])
    source = {k: v for k, v in read(run / 'source.json')['sha256'].items() if k.replace('\\', '/').startswith('src/')}
    sources.append(source)
    for path, digest in source.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    # Each ratio compares a single MMC term to the task gradient, not a sum
    # of norms mislabeled as the total MMC gradient.
    grad = best['prototype_first_train_batch_gradient_norms_eta_scaled']
    ratios = {term: {p: values[p] / grad['task'][p] if grad['task'][p] else None
                     for p in values} for term, values in grad.items() if term != 'task'}
    summary[name] = {'best_valid_mae': best['valid_mae'], 'best_epoch': best['epoch'],
                     'validation_acc5': reload['acc5'], 'validation_acc7': reload['acc7'],
                     'last_epoch': trace[-1]['epoch'], 'best_population': pop,
                     'best_epoch_first_batch_gradient_ratios_to_task': ratios,
                     'best_epoch_first_batch_gradients': grad,
                     'max_reload_prediction_difference': reload['max_prediction_difference'],
                     'reload_train_weighted': reload['train_weighted'],
                     'reload_train_argmax': reload['train_argmax'],
                     'test_batches': result['stats']['test_batches']}
    summary[name]['per_term_feature_gradient_ratio_range'] = {}
    for term in ('intra', 'inter', 'semantic', 'compact'):
        values = [row['prototype_first_train_batch_gradient_norms_eta_scaled'][term]['features'] /
                  row['prototype_first_train_batch_gradient_norms_eta_scaled']['task']['features']
                  for row in eligible if row['prototype_first_train_batch_gradient_norms_eta_scaled']['task']['features'] > 0]
        summary[name]['per_term_feature_gradient_ratio_range'][term] = [min(values), max(values)]
assert configs[0] == configs[1] == configs[2]
assert inits[0] == inits[1] == inits[2]
assert warmups[0] == warmups[1] == warmups[2]
assert sources[0] == sources[1] == sources[2]
report = {'status': 'passed', 'scope': 'single_seed_validation_diagnosis_not_test_evidence',
          'seed': 1111, 'matched_config_except_assignment': True,
          'identical_warmup_and_initialization': True, 'identical_training_source': True,
          'initialization': inits[0], 'variants': summary,
          'soft_minus_hard_valid_mae': summary['S7']['best_valid_mae'] - summary['H7']['best_valid_mae'],
          'soft_minus_detached_valid_mae': summary['S7']['best_valid_mae'] - summary['D7']['best_valid_mae']}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
for name, row in summary.items():
    pop = row['best_population']
    print(name, 'MAE', row['best_valid_mae'], 'best/end', row['best_epoch'], row['last_epoch'],
          'usage', pop['effective_usage'], 'entropy', pop['mean_assignment_entropy'],
          'modality predictability', pop['modality_predictability'], 'hard counts', pop['argmax_counts'])
print('PASS: matched configuration, initialization, source, selection, full population, reload and no test evaluation')
