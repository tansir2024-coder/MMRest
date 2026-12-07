"""Reload a full checkpoint and reproduce its saved test predictions offline."""
import json
import argparse
import os
import sys
import itertools
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT / 'src'))
from config import get_config
from data_loader import get_loader
from model import MMRest
from PyMMLCNLoss import PyMMLCNLoss
from soft_prototypes import metric_from_config
from checkpoint import restore_checkpoint
from utils.eval_metrics import eval_mosi

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', type=Path, default=ROOT / 'pre_trained_models/mosi_geometry_full.pt')
parser.add_argument('--output', type=Path, default=ROOT / 'runs/mosi-geometry/reload-check.json')
options = parser.parse_args()
path = options.checkpoint
payload = torch.load(path, map_location='cpu', weights_only=False)
args = SimpleNamespace(**payload['config'])
if getattr(args, 'skip_test', False):
    raise ValueError('Validation-only checkpoint: use verify_prototype_validation.py; do not load test data')
args.word2id = None
metric_config = payload['metric_config']
metric_type = payload.get('metric_type', 'kmeans')
expected = payload['reference_test_predictions']
truths = payload['reference_test_truths']
epoch = payload['epoch']
checkpoint_format = payload['format_version']
resume_supported = bool(payload.get('loader_states'))
selection = payload['selection']
reference_in_checkpoint = expected is not None
del payload
if expected is None:
    reference = torch.load(path.with_suffix('.test-predictions.pt'), map_location='cpu', weights_only=False)
    assert reference['epoch'] == epoch
    expected, truths = reference['predictions'], reference['truths']
    del reference
torch.cuda.set_device(0)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.set_default_tensor_type('torch.cuda.FloatTensor')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
test_config = get_config(args.dataset, 'test', args.batch_size)
if checkpoint_format >= 2 and getattr(args, 'data_path', None):
    test_config.dataset_dir = test_config.data_dir = Path(args.data_path).resolve() / args.dataset.upper()
elif checkpoint_format == 1 and getattr(args, 'data_path', None):
    print('V1 data_path was an inactive legacy argument; using the original local dataset mapping.')
loader = get_loader(args, test_config, shuffle=False)
model = MMRest(args).cuda().eval()
metric = metric_from_config(metric_config, metric_type).cuda().eval()
payload = restore_checkpoint(path, model, metric, torch.device('cuda:0'))
assert payload['epoch'] == epoch
del payload
outputs, labels = [], []
first_difference = None
metric_state_before = {key: value.detach().clone() for key, value in metric.state_dict().items()}
with torch.no_grad():
    for batch in itertools.islice(loader, getattr(args, 'max_eval_batches', 0) or len(loader)):
        text, vision, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
        inputs = (text.cuda(), vision.cuda(), audio.cuda(), vlens, alens,
                  tokens.cuda(), types.cuda(), mask.cuda())
        preds = model(*inputs, c_sim_loss=metric)[0]
        if first_difference is None:
            enabled = getattr(model.hp, 'use_geometry', True)
            model.hp.use_geometry = False
            without = model(*inputs, c_sim_loss=metric)[0]
            assert not model.geometry_executed
            model.hp.use_geometry = True
            with_geometry = model(*inputs, c_sim_loss=metric)[0]
            if metric._cached_K > 0:
                assert model.geometry_executed
                torch.testing.assert_close(with_geometry, without + getattr(args, 'gamma', .05) * model.last_geometry_bias)
            else:
                assert not model.geometry_executed
                torch.testing.assert_close(with_geometry, without, atol=0, rtol=0)
            model.hp.use_geometry = enabled
            torch.testing.assert_close(preds, with_geometry if enabled else without)
            first_difference = (with_geometry - without).abs().mean().item()
        outputs.append(preds.cpu())
        labels.append(y.cpu())
actual = torch.cat(outputs)
actual_truths = torch.cat(labels)
for key, value in metric.state_dict().items():
    torch.testing.assert_close(value, metric_state_before[key], atol=0, rtol=0)
torch.testing.assert_close(actual_truths, truths, atol=0, rtol=0)
torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
if metric._cached_K == 1 and getattr(metric, 'gate_mode', 'none') != 'none':
    assert first_difference == 0, 'Single active prototype must have zero geometry correction'
elif metric._cached_K > 0 and getattr(args, 'gamma', .05) > 0:
    assert first_difference > 0, 'Geometry did not change predictions'
metrics = eval_mosi(actual, actual_truths)
report = {'epoch': epoch, 'samples': len(actual),
          'checkpoint_format': checkpoint_format, 'epoch_resume_state_present': resume_supported,
          'triplet_rule': metric.triplet_rule, 'metric_type': metric_type,
          'use_geometry': getattr(args, 'use_geometry', True),
          'geometry_toggle_identity_passed': True,
          'metric_inference_state_unchanged': True,
          'selection': selection, 'reference_in_checkpoint': reference_in_checkpoint,
          'max_absolute_reload_prediction_difference': (actual - expected).abs().max().item(),
          'first_batch_mean_absolute_geometry_effect': first_difference,
          'metrics': {key: float(value) for key, value in metrics.items()},
          'status': 'passed'}
options.output.parent.mkdir(parents=True, exist_ok=True)
options.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
