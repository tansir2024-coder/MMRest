"""Paired factorial summaries and provenance checks for the frozen 3-seed study."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import torch

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stats(values):
    return {'values': values, 'mean': statistics.mean(values),
            'std_sample_ddof1': statistics.stdev(values) if len(values) > 1 else None}


def contrasts(table, seeds):
    pairs = {'normalization_with_gradient': ('L2S', 'RawS'),
             'normalization_without_gradient': ('L2D', 'RawD'),
             'gradient_in_raw_space': ('RawS', 'RawD'),
             'gradient_in_l2_space': ('L2S', 'L2D')}
    result = {}
    for name, (a, b) in pairs.items():
        values = [table[a][seed]['mae'] - table[b][seed]['mae'] for seed in seeds]
        result[name] = dict(stats(values), definition=a + ' minus ' + b,
                            improved_seeds=sum(v < 0 for v in values), total_seeds=len(seeds))
    values = [(table['L2S'][s]['mae'] - table['L2D'][s]['mae']) -
              (table['RawS'][s]['mae'] - table['RawD'][s]['mae']) for s in seeds]
    result['interaction'] = dict(stats(values), definition='(L2S-L2D) minus (RawS-RawD)')
    return result


def finite(value):
    if isinstance(value, dict):
        for child in value.values(): finite(child)
    elif isinstance(value, list):
        for child in value: finite(child)
    elif isinstance(value, float):
        assert math.isfinite(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    assert len(plan['runs']) == 12 and all(r['status'] == 'passed' for r in plan['runs'])
    seeds = plan['spec']['seeds']
    assert seeds == [1111, 2222, 3333]
    table = {v: {} for v in plan['spec']['variants']}
    initializations, warmups, configs = {}, {}, {}
    source_differences = {}
    truth_reference = None
    for row in plan['runs']:
        variant, seed = row['variant'], row['seed']
        run = Path(row['run_dir'])
        config = read(run / 'config.json')
        config.setdefault('prototype_route_norm', 'none')
        assert all(config[key] == value for key, value in row['config'].items())
        result, trace, reload = read(run / 'result.json'), read(run / 'epoch-trace.json'), read(row['reload_report'])
        assert result['metrics_split'] == 'validation' and result['stats']['test_batches'] == 0
        assert result['status'] == reload['status'] == 'passed' and not result['smoke_only']
        assert config['skip_test'] and config['n_train'] == 1284 and config['n_valid'] == 229
        assert not list(run.glob('*.test-predictions.pt'))
        assert reload['samples'] == 229 and reload['metric_state_unchanged']
        assert reload['max_prediction_difference'] <= 1e-6
        assert {Path(p).name for p in reload['dataset_reads']} == {'train.pkl', 'dev.pkl'}
        assert reload['train_argmax']['samples_modalities'] == 3852
        finite(trace)
        finite(reload)
        eligible = [r for r in trace if r['prototype_initialized']]
        best = min(eligible, key=lambda r: r['valid_mae'])
        assert best['epoch'] == result['metrics']['best_epoch'] == reload['epoch']
        assert abs(best['valid_mae'] - result['metrics']['mae']) < 1e-6
        assert abs(best['valid_mae'] - reload['mae']) < 1e-6
        assert trace[-1]['epoch'] == best['epoch'] + config['patience'] or trace[-1]['epoch'] == config['num_epochs']
        predictions = torch.load(run / 'best.validation-predictions.pt', map_location='cpu', weights_only=False)
        if truth_reference is None:
            truth_reference = predictions['truths']
        torch.testing.assert_close(predictions['truths'], truth_reference, atol=0, rtol=0)
        source = read(run / 'source.json')['sha256']
        differences = [key for key, value in plan['source_sha256'].items() if source.get(key) != value]
        if not row['reused'] or variant.startswith('L2'):
            assert not differences, differences
        else:
            allowed = {'src/config.py', 'src/solver.py', 'src/checkpoint.py', 'src/soft_prototypes.py'}
            assert {p.replace('\\', '/') for p in differences} <= allowed
        source_differences[variant + '/' + str(seed)] = differences
        initializations.setdefault(seed, []).append(read(run / 'prototype-initialization.json'))
        warmups.setdefault(seed, []).append(trace[0])
        configs.setdefault(seed, []).append({k: v for k, v in config.items() if k not in ('run_dir', 'prototype_assignment', 'prototype_route_norm')})
        table[variant][seed] = {'mae': best['valid_mae'], 'acc5': reload['acc5'], 'acc7': reload['acc7'],
                                'best_epoch': best['epoch'], 'last_epoch': trace[-1]['epoch'],
                                'argmax_modality_predictability': reload['train_argmax']['modality_predictability'],
                                'weighted_modality_predictability': reload['train_weighted']['modality_predictability'],
                                'effective_usage': reload['train_weighted']['effective_usage'],
                                'max_reload_prediction_difference': reload['max_prediction_difference'],
                                'run_dir': str(run), 'reused': row['reused']}
    for seed in seeds:
        for collection in (initializations, warmups, configs):
            assert all(item == collection[seed][0] for item in collection[seed]), (seed, collection)
    for path, digest in plan['source_sha256'].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
    summary = {v: {m: stats([table[v][s][m] for s in seeds]) for m in
                   ('mae', 'acc5', 'acc7', 'argmax_modality_predictability', 'effective_usage')} for v in table}
    report = {'status': 'passed', 'scope': 'validation_only_multiseed', 'seeds': seeds,
              'selection_exploratory_seed': 1111, 'new_replication_seeds': [2222, 3333],
              'all_seeds_summary': summary, 'paired_mae_contrasts': contrasts(table, seeds),
              'new_seeds_only_mae_contrasts': contrasts(table, [2222, 3333]),
              'rows': table, 'test_evaluations': 0, 'identical_initialization_within_each_seed': True,
              'identical_warmup_within_each_seed': True,
              'validation_truth_sha256': hashlib.sha256(truth_reference.numpy().tobytes()).hexdigest(),
              'source_differences_from_frozen_current_code': source_differences,
              'source_note': 'The two reused raw/1111 runs predate optional L2 routing. Default raw formula was equivalence-tested and their complete validation predictions were independently reloaded under current code. Other ten runs use the frozen current src hashes.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for variant, metrics in summary.items():
        print(variant, 'MAE mean/std', metrics['mae']['mean'], metrics['mae']['std_sample_ddof1'], 'values', metrics['mae']['values'])
    for name, effect in report['paired_mae_contrasts'].items():
        print(name, effect['mean'], effect['std_sample_ddof1'], effect['values'])
    print('PASS: 12 complete cells, paired configurations/init/warmup, source audit, selection, 229 matching truths, reload and no test evaluation')


if __name__ == '__main__':
    main()
