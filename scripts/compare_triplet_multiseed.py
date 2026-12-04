"""Audit the predeclared cluster-versus-paper MOSI comparison; no training."""
import argparse
import json
from pathlib import Path
import statistics
import torch

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--baseline', type=Path, default=ROOT / 'runs/mosi-abc-full')
parser.add_argument('--candidate', type=Path, default=ROOT / 'runs/mosi-c-paper-full-20261204')
parser.add_argument('--output', type=Path, default=ROOT / 'reports/mosi-triplet-multiseed.json')
args = parser.parse_args()
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
old_plan, new_plan = read(args.baseline / 'plan-results.json'), read(args.candidate / 'plan-results.json')
assert old_plan['seeds'] == new_plan['seeds'] == [1111, 2222, 3333]
assert not new_plan['smoke_only'] and len(new_plan['runs']) == 3
rows, sources = [], []
for seed in new_plan['seeds']:
    old, new = args.baseline / 'C' / str(seed), args.candidate / 'C_paper' / str(seed)
    a, b = read(old / 'config.json'), read(new / 'config.json')
    differences = {key: [a.get(key), b.get(key)] for key in set(a) | set(b) if a.get(key) != b.get(key)}
    assert set(differences) == {'run_dir', 'triplet_rule'}
    assert differences['triplet_rule'] == ['cluster', 'paper']
    assert b['gamma'] == .05 and b['eta'] == .01 and b['batch_size'] == 64
    assert b['mmc_reduction'] == 'mean_n' and b['projection'] == 'fig2'
    assert b['max_train_batches'] == b['max_eval_batches'] == 0
    previous, current = read(old / 'result.json'), read(new / 'result.json')
    old_predictions = torch.load(old / 'best.test-predictions.pt', map_location='cpu', weights_only=False)
    new_predictions = torch.load(new / 'best.test-predictions.pt', map_location='cpu', weights_only=False)
    assert torch.equal(old_predictions['truths'], new_predictions['truths'])
    assert len(new_predictions['truths']) == 686 and int((new_predictions['truths'] != 0).sum()) == 656
    reload = read(args.candidate / 'reload' / (str(seed) + '.json'))
    trace = read(new / 'epoch-trace.json')
    best = min(trace, key=lambda x: x['valid_mae'])
    assert current['status'] == reload['status'] == 'passed' and not current['smoke_only']
    assert current['protocol'] == reload['selection']['rule'] == 'validation'
    assert reload['samples'] == 686 and reload['epoch'] == best['epoch']
    assert abs(reload['selection']['best_valid'] - best['valid_mae']) < 1e-12
    assert len(trace) == best['epoch'] + b['patience']
    assert reload['triplet_rule'] == 'paper' and reload['use_geometry']
    assert reload['geometry_toggle_identity_passed'] and reload['max_absolute_reload_prediction_difference'] <= 1e-5
    for k, val in current['metrics'].items():
        assert abs(val - reload['metrics'][k]) < 1e-7
    stats = current['stats']
    assert stats['test_batches'] == 11
    assert stats['train_batches'] == stats['main_steps'] == stats['metric_steps'] == len(trace) * 21
    assert stats['train_geometry'] == stats['train_batches'] - 1
    assert stats['eval_geometry'] == stats['valid_batches'] + stats['test_batches']
    log = (new / 'training.log').read_text(encoding='utf-8')
    assert 'Test Loss' not in log and log.count('Test evaluated once after restoring') == 1
    old_source, new_source = read(old / 'source.json'), read(new / 'source.json')
    assert not new_source['dirty_tracked_code']
    source_differences = [k for k, v in old_source['sha256'].items()
                          if k.replace('\\', '/').startswith('src/') and v != new_source['sha256'].get(k)]
    assert [k.replace('\\', '/') for k in source_differences] == ['src/checkpoint.py']
    sources.append(new_source)
    rows.append({'seed': seed, 'config_differences': differences,
                 'baseline_commit': old_source['commit'], 'candidate_commit': new_source['commit'],
                 'training_source_differences': source_differences,
                 'selected_epoch': best['epoch'], 'epochs_completed': len(trace), 'best_valid_mae': best['valid_mae'],
                 'cluster': previous['metrics'], 'paper': current['metrics'],
                 'paper_minus_cluster': {k: val - previous['metrics'][k] for k, val in current['metrics'].items()},
                 'reload': reload, 'elapsed_seconds': current['elapsed_seconds'],
                 'peak_cuda_allocated_mib': current['peak_cuda_allocated_mib']})
assert all(s == sources[0] for s in sources)
summary = {}
for rule in ['cluster', 'paper', 'paper_minus_cluster']:
    summary[rule] = {
        'mean': {k: statistics.mean(r[rule][k] for r in rows) for k in rows[0][rule]},
        'std_sample_ddof1': {k: statistics.stdev(r[rule][k] for r in rows) for k in rows[0][rule]}}
assert summary['paper']['mean'] == new_plan['summary']['C_paper']['mean']
assert summary['paper']['std_sample_ddof1'] == new_plan['summary']['C_paper']['std_sample_ddof1']
assert summary['cluster']['mean'] == old_plan['summary']['C']['mean']
report = {'status': 'passed', 'scope': 'MOSI, three predeclared paired seeds, one training-objective factor',
          'seeds': new_plan['seeds'], 'identical_ordered_test_labels': True, 'runs': rows, 'summary': summary,
          'source_change_note': 'Only src/checkpoint.py differs: A alias-free repeated-load fix; C checkpoints carry the alias and do not execute the new branch.',
          'runtime_note': 'First run initially shared GPU with two unrelated simulations; later rounds returned to about 8 seconds/epoch. Timing is not a controlled performance comparison.',
          'limitations': ['Only three seeds; descriptive comparisons, no significance claim.',
                          'Fixed eta and mean_n: triplet membership/count changes can alter effective MMC scale.',
                          'No test-driven tuning of eta/gamma; sum and eq20 variants remain unrun.']}
args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print('PASS: paired configs, source, full-test reload, validation selection and three-seed statistics')
print(json.dumps(summary, indent=2))
