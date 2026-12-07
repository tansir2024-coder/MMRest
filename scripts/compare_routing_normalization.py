"""Compare one preregistered L2-routing trial to the prior matched raw controls."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--raw_runs', type=Path, required=True)
parser.add_argument('--l2_runs', type=Path, required=True)
parser.add_argument('--raw_report', type=Path, required=True)
parser.add_argument('--l2_report', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

raw, l2 = read(args.raw_report), read(args.l2_report)
assert raw['status'] == l2['status'] == 'passed'
assert raw['seed'] == l2['seed'] == 1111
rows = {}
for name in ('H7', 'S7', 'D7'):
    runs = [root / name / '1111' for root in (args.raw_runs, args.l2_runs)]
    configs = [read(path / 'config.json') for path in runs]
    configs[0].setdefault('prototype_route_norm', 'none')
    changed = {key for key in set(configs[0]) | set(configs[1]) if configs[0].get(key) != configs[1].get(key)}
    assert changed == {'run_dir', 'prototype_route_norm'}, changed
    assert configs[0]['prototype_route_norm'] == 'none' and configs[1]['prototype_route_norm'] == 'l2'
    assert read(runs[0] / 'prototype-initialization.json') == read(runs[1] / 'prototype-initialization.json')
    assert read(runs[0] / 'epoch-trace.json')[0] == read(runs[1] / 'epoch-trace.json')[0]
    # Historical snapshots independently reloaded using the current code.
    legacy_reload = read(args.l2_runs / 'raw-reload' / (name + '.json'))
    assert legacy_reload['status'] == 'passed' and legacy_reload['samples'] == 229
    assert legacy_reload['max_prediction_difference'] <= 1e-6
    before, after = raw['variants'][name], l2['variants'][name]
    rows[name] = {
        'raw_valid_mae': before['best_valid_mae'], 'l2_valid_mae': after['best_valid_mae'],
        'mae_change_l2_minus_raw': after['best_valid_mae'] - before['best_valid_mae'],
        'raw_acc5': before['validation_acc5'], 'l2_acc5': after['validation_acc5'],
        'raw_acc7': before['validation_acc7'], 'l2_acc7': after['validation_acc7'],
        'raw_argmax_modality_predictability': before['reload_train_argmax']['modality_predictability'],
        'l2_argmax_modality_predictability': after['reload_train_argmax']['modality_predictability'],
        'raw_weighted_modality_predictability': before['reload_train_weighted']['modality_predictability'],
        'l2_weighted_modality_predictability': after['reload_train_weighted']['modality_predictability'],
        'raw_usage': before['best_population']['effective_usage'],
        'l2_usage': after['best_population']['effective_usage'],
        'l2_best_epoch': after['best_epoch'], 'l2_last_epoch': after['last_epoch'],
        'l2_argmax_counts': after['reload_train_argmax']['argmax_counts'],
        'legacy_reload_max_difference': legacy_reload['max_prediction_difference'],
        'l2_reload_max_difference': after['max_reload_prediction_difference']}
report = {'status': 'passed', 'scope': 'single_seed_validation_routing_normalization_trial',
          'seed': 1111, 'config_only_route_norm_changed': True, 'raw_initialization_and_warmup_identical': True,
          'test_evaluations': 0, 'variants': rows}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
for name, row in rows.items():
    print(name, 'MAE', row['raw_valid_mae'], '->', row['l2_valid_mae'], 'delta', row['mae_change_l2_minus_raw'],
          'argmax modality', row['raw_argmax_modality_predictability'], '->', row['l2_argmax_modality_predictability'])
print('PASS: paired configs, initial state, warmup, legacy and normalized reloads; validation only')
