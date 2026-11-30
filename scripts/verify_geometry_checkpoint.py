"""Reload a full checkpoint and reproduce its saved test predictions offline."""
import json
import os
import sys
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
from checkpoint import restore_checkpoint
from utils.eval_metrics import eval_mosi

path = ROOT / 'pre_trained_models/mosi_geometry_full.pt'
payload = torch.load(path, map_location='cpu', weights_only=False)
args = SimpleNamespace(**payload['config'])
args.word2id = None
metric_config = payload['metric_config']
expected = payload['reference_test_predictions']
truths = payload['reference_test_truths']
epoch = payload['epoch']
del payload
torch.cuda.set_device(0)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.set_default_tensor_type('torch.cuda.FloatTensor')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
loader = get_loader(args, get_config('mosi', 'test', args.batch_size), shuffle=False)
model = MMRest(args).cuda().eval()
metric = PyMMLCNLoss(**metric_config).cuda().eval()
payload = restore_checkpoint(path, model, metric, torch.device('cuda:0'))
assert payload['epoch'] == epoch
del payload
outputs, labels = [], []
first_difference = None
with torch.no_grad():
    for batch in loader:
        text, vision, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
        inputs = (text.cuda(), vision.cuda(), audio.cuda(), vlens, alens,
                  tokens.cuda(), types.cuda(), mask.cuda())
        preds = model(*inputs, c_sim_loss=metric)[0]
        if first_difference is None:
            without = model(*inputs)[0]
            first_difference = (preds - without).abs().mean().item()
        outputs.append(preds.cpu())
        labels.append(y.cpu())
actual = torch.cat(outputs)
actual_truths = torch.cat(labels)
torch.testing.assert_close(actual_truths, truths, atol=0, rtol=0)
torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
assert first_difference > 0, 'Geometry did not change predictions'
metrics = eval_mosi(actual, actual_truths)
report = {'epoch': epoch, 'samples': len(actual),
          'max_absolute_reload_prediction_difference': (actual - expected).abs().max().item(),
          'first_batch_mean_absolute_geometry_effect': first_difference,
          'metrics': {key: float(value) for key, value in metrics.items()},
          'status': 'passed'}
(ROOT / 'runs/mosi-geometry/reload-check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
