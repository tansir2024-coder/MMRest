"""Audit the completed MOSI protocol using run counters, logs and reload evidence."""
import argparse
import json
import math
from pathlib import Path

from compare_mosi_runs import parse

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/mosi-validation')
parser.add_argument('--baseline-log', type=Path, default=ROOT / 'runs/mosi-geometry/console.log')
parser.add_argument('--output', type=Path, default=ROOT / 'reports/mosi-validation-protocol.json')
args = parser.parse_args()
run = json.loads((args.run_dir / 'run.json').read_text(encoding='utf-8'))
reload = json.loads((args.run_dir / 'reload-check.json').read_text(encoding='utf-8'))
candidate = parse(args.run_dir / 'console.log')
baseline = parse(args.baseline_log)
epochs = candidate['epochs']
assert epochs, 'No completed epochs'
assert run['status'] == reload['status'] == 'passed'
assert run['loader_passes'] == {'train': len(epochs), 'valid': len(epochs), 'test': 1}
assert run['train_batches'] == len(epochs) * math.ceil(1284 / 64)
assert run['eval_batches'] == len(epochs) * math.ceil(229 / 64) + math.ceil(686 / 64)
assert run['eval_with_metric_cache'] == run['eval_batches']
assert all(e['test_mae'] is None for e in epochs), 'Test metrics appeared during training'
minimum_epoch = min(epochs, key=lambda e: e['valid_mae'])['epoch']
assert candidate['selected_epoch'] == reload['epoch'] == minimum_epoch
assert reload['selection']['rule'] == 'validation'
assert not reload['reference_in_checkpoint'], 'Training checkpoint contained test predictions'
assert reload['samples'] == 686
assert 0 <= reload['max_absolute_reload_prediction_difference'] <= 1e-5
assert candidate['geometry_fallback_warnings'] == 0
assert round(reload['selection']['best_valid'], 4) == min(e['valid_mae'] for e in epochs)
same_curve = ([e['valid_mae'] for e in epochs] ==
              [e['valid_mae'] for e in baseline['epochs']])
report = {'status': 'passed', 'epochs_completed': len(epochs),
          'selected_epoch': minimum_epoch, 'test_loader_passes_during_run': 1,
          'test_metrics_during_epochs': False,
          'validation_curve_matches_previous_run_at_log_precision': same_curve,
          'log_precision_decimal_places': 4,
          'reload_max_absolute_difference': reload['max_absolute_reload_prediction_difference'],
          'note': 'The separate reload verification repeats inference only; it does not select a model.'}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
