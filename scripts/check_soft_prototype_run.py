"""Audit an existing soft-prototype integration run; no training/data loading."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--run', type=Path, required=True)
parser.add_argument('--reload', type=Path, required=True)
parser.add_argument('--resume', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def finite(value):
    if isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)
    elif isinstance(value, float):
        assert math.isfinite(value)


config = read(args.run / 'config.json')
trace = read(args.run / 'epoch-trace.json')
result = read(args.run / 'result.json')
reload = read(args.reload)
assert config['cluster_mode'] == 'soft_prototypes'
assert result['status'] == reload['status'] == 'passed'
assert reload['metric_inference_state_unchanged']
assert reload['max_absolute_reload_prediction_difference'] <= 1e-5
finite(trace)
for row in trace:
    ready = row['epoch'] > config['prototype_warmup_epochs']
    assert row['prototype_initialized'] == ready
    if not ready:
        continue
    stats = row['prototype_last_train_batch']
    assert len(stats['occupancy']) == config['k']
    assert abs(sum(stats['occupancy']) - 1) < 1e-5
    assert 1 - 1e-5 <= stats['effective_usage'] <= config['k'] + 1e-5
    for labels, modalities in zip(stats['sentiment_bin_mass'], stats['modality_mass_LVA']):
        assert abs(sum(labels) - sum(modalities)) < 1e-4
    gradients = row['prototype_first_train_batch_gradient_norms_eta_scaled']
    assert 'task' in gradients
    assert sum(gradients[name]['centers'] for name in ('intra', 'inter', 'semantic', 'compact')) > 0
    if config['prototype_semantic_weight'] > 0:
        assert gradients['semantic']['sentiment_logits'] > 0
assert reload['epoch'] > config['prototype_warmup_epochs']
if config['max_eval_batches'] == 1:
    assert result['stats']['test_batches'] == 1

source = read(args.run / 'source.json')
source_matches = {}
for name, digest in source['sha256'].items():
    if name.replace('\\', '/').startswith('src/'):
        source_matches[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
assert all(source_matches.values()), 'Training source changed since this run'
report = {'status': 'passed', 'scope': 'engineering_only_not_accuracy_evidence',
          'run': str(args.run), 'reload': str(args.reload), 'smoke_only': result['smoke_only'],
          'epochs': len(trace), 'stats': result['stats'],
          'max_reload_prediction_difference': reload['max_absolute_reload_prediction_difference'],
          'source_matches_training': source_matches,
          'last_train_batch': trace[-1]['prototype_last_train_batch'],
          'first_batch_gradients_last_epoch': trace[-1]['prototype_first_train_batch_gradient_norms_eta_scaled']}
if args.resume:
    resumed = read(args.resume / 'result.json')
    resumed_trace = read(args.resume / 'epoch-trace.json')
    assert resumed['status'] == 'passed'
    assert resumed_trace[0]['epoch'] == reload['epoch'] + 1
    assert resumed_trace[0]['prototype_initialized']
    assert 'persistent prototypes from' not in (args.resume / 'training.log').read_text(encoding='utf-8')
    finite(resumed_trace)
    report['resume'] = {'status': 'passed', 'first_epoch': resumed_trace[0]['epoch'],
                        'reinitialized': False, 'stats': resumed['stats']}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print('PASS: initialized phases, finite terms/gradients, occupancies, reload, source provenance and optional resume')
