"""Audit completed ABC runs and independent reloads; never start training."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--runs', type=Path, default=ROOT / 'runs/mosi-abc-full')
parser.add_argument('--audit', type=Path, default=ROOT / 'runs/abc-final-audit-20261204')
parser.add_argument('--output', type=Path, default=ROOT / 'reports/mosi-abc-final.json')
args = parser.parse_args()
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
plan = read(args.runs / 'plan-results.json')
assert not plan['smoke_only'] and plan['seeds'] == [1111, 2222, 3333]
assert {(r['variant'], r['seed']) for r in plan['runs']} == {(v, s) for v in 'ABC' for s in plan['seeds']}
assert len(plan['runs']) == 9
rows, sources, configs = [], [], []
for entry in plan['runs']:
    v, seed = entry['variant'], entry['seed']
    folder = args.runs / v / str(seed)
    result, config, source, trace = [read(folder / name) for name in
                                   ['result.json', 'config.json', 'source.json', 'epoch-trace.json']]
    reload_path = args.audit / '{}-{}.json'.format(v, seed)
    reload = read(reload_path)
    assert result['status'] == entry['status'] == reload['status'] == 'passed'
    assert not result['smoke_only'] and result['protocol'] == config['selection_rule'] == 'validation'
    assert config['max_train_batches'] == config['max_eval_batches'] == 0
    assert (config['use_mmc'], config['use_geometry']) == {'A': (False, False), 'B': (True, False), 'C': (True, True)}[v]
    assert reload['samples'] == 686 and reload['geometry_toggle_identity_passed']
    assert reload['checkpoint_format'] == 2 and reload['epoch_resume_state_present']
    assert reload['use_geometry'] == config['use_geometry']
    assert reload['max_absolute_reload_prediction_difference'] <= 1e-5
    for k, value in result['metrics'].items():
        assert value == entry['metrics'][k]
        assert abs(value - reload['metrics'][k]) < 1e-7
    best = min(trace, key=lambda row: row['valid_mae'])
    assert best['epoch'] == reload['epoch']
    assert abs(best['valid_mae'] - reload['selection']['best_valid']) < 1e-12
    assert len(trace) == best['epoch'] + config['patience']
    log = (folder / 'training.log').read_text(encoding='utf-8')
    assert int(re.findall(r'Best epoch: (\d+)', log)[-1]) == best['epoch']
    assert log.count('Test evaluated once after restoring') == 1 and 'Test Loss' not in log
    stats = result['stats']
    assert stats['test_batches'] == 11 and stats['train_batches'] == len(trace) * 21
    assert stats['metric_steps'] == (0 if v == 'A' else stats['main_steps'])
    assert stats['train_geometry'] == (stats['train_batches'] - 1 if v == 'C' else 0)
    assert stats['eval_geometry'] == (stats['valid_batches'] + stats['test_batches'] if v == 'C' else 0)
    if v == 'A':
        assert reload['first_batch_mean_absolute_geometry_effect'] == 0
    rows.append({'variant': v, 'seed': seed, 'selected_epoch': best['epoch'],
                 'epochs_completed': len(trace), 'best_valid_mae': best['valid_mae'],
                 'metrics': result['metrics'], 'reload': reload,
                 'elapsed_seconds': result['elapsed_seconds'], 'stats': stats})
    sources.append(source)
    configs.append({k: val for k, val in config.items() if k not in {'use_mmc', 'use_geometry', 'seed', 'run_dir'}})
assert all(s == sources[0] and not s['dirty_tracked_code'] for s in sources)
assert all(c == configs[0] for c in configs)
summary = {}
for variant in 'ABC':
    group = [r for r in rows if r['variant'] == variant]
    mean = {k: statistics.mean(r['metrics'][k] for r in group) for k in group[0]['metrics']}
    std = {k: statistics.stdev(r['metrics'][k] for r in group) for k in mean}
    assert mean == plan['summary'][variant]['mean'] and std == plan['summary'][variant]['std_sample_ddof1']
    summary[variant] = {'n': 3, 'mean': mean, 'std_sample_ddof1': std}
tests = ['test_checkpoint_a.py', 'test_checkpoint.py', 'test_engineering.py', 'test_triplets.py']
test_records = {}
for test in tests:
    path = args.audit / (test + '.log')
    try:
        content = path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        # Windows child processes may emit localized warnings in the ANSI codepage.
        content = path.read_text(encoding='gb18030')
    assert 'PASS:' in content and 'Traceback (most recent call last)' not in content
    test_records[test] = {'status': 'passed', 'log_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
paper = {'mae': .683, 'corr': .802, 'mult_a5': .5642, 'mult_a7': .4898,
         'acc2': .8464, 'acc_2_non0': .8678, 'f1': .8475, 'f_score_non0': .8689}
report = {'status': 'complete', 'scope': 'MOSI ABC, three fixed seeds, full test and independent checkpoint reload',
          'training_commit': sources[0]['commit'], 'training_config_common': configs[0],
          'audit_parent_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
          'audit_source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                                  ['src/checkpoint.py', 'scripts/test_checkpoint_a.py', 'scripts/verify_geometry_checkpoint.py', 'scripts/finalize_mosi_abc.py']},
          'seeds': plan['seeds'], 'tests': test_records, 'runs': rows, 'summary': summary,
          'paper_mosi_table1': paper, 'paper_source': 'REPRODUCTION.md, previously audited Table 1 transcription',
          'C_mean_minus_paper': {k: summary['C']['mean'][k] - val for k, val in paper.items()},
          'unrun_formula_variants': {k: None for k in ['C_paper', 'C_sum', 'C_eq20']},
          'training_repeated_this_audit': False}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print('PASS: 9 full runs, validation-only selection, complete test reloads, ablation execution and three-seed aggregation')
print(args.output)
