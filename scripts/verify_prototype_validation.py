"""Independent full-validation reload, with a guard against other data splits."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT / 'src'))
from config import get_config
from data_loader import get_loader
import create_dataset
from model import MMRest
from checkpoint import restore_checkpoint
from soft_prototypes import metric_from_config
from prototype_diagnostics import summarize_memberships

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--diagnose_train', action='store_true')
args = parser.parse_args()
payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
hp = SimpleNamespace(**payload['config'])
assert hp.skip_test and hp.selection_rule == 'validation'
metric_config, metric_type = payload['metric_config'], payload['metric_type']
epoch = payload['epoch']
del payload
calls = []
original = create_dataset.load_pickle
def guarded(path):
    allowed = ('dev.pkl', 'train.pkl') if args.diagnose_train else ('dev.pkl',)
    assert Path(path).name in allowed, 'Unexpected dataset access'
    calls.append(str(path))
    return original(path)
create_dataset.load_pickle = guarded
torch.cuda.set_device(0)
torch.set_default_tensor_type('torch.cuda.FloatTensor')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
config = get_config(hp.dataset, 'valid', hp.batch_size)
if hp.data_path:
    config.dataset_dir = config.data_dir = Path(hp.data_path).resolve() / hp.dataset.upper()
loader = get_loader(hp, config, shuffle=False)
model = MMRest(hp).cuda().eval()
metric = metric_from_config(metric_config, metric_type).cuda().eval()
restore_checkpoint(args.checkpoint, model, metric, torch.device('cuda:0'))
before = {k: v.clone() for k, v in metric.state_dict().items()}
predictions, labels = [], []
with torch.no_grad():
    for batch in loader:
        text, visual, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
        pred = model(text.cuda(), visual.cuda(), audio.cuda(), vlens, alens,
                     tokens.cuda(), types.cuda(), mask.cuda(), c_sim_loss=metric)[0]
        predictions.append(pred.cpu())
        labels.append(y.cpu())
predictions, labels = torch.cat(predictions), torch.cat(labels)
ref = torch.load(args.checkpoint.with_suffix('.validation-predictions.pt'), map_location='cpu', weights_only=False)
assert ref['epoch'] == epoch
torch.testing.assert_close(labels, ref['truths'], atol=0, rtol=0)
torch.testing.assert_close(predictions, ref['predictions'], atol=1e-6, rtol=1e-6)
for name, value in metric.state_dict().items():
    torch.testing.assert_close(value, before[name], atol=0, rtol=0)
report = {'status': 'passed', 'split': 'validation', 'samples': len(labels), 'epoch': epoch,
          'assignment': metric.assignment_mode, 'dataset_reads': calls, 'metric_state_unchanged': True,
          'max_prediction_difference': float((predictions - ref['predictions']).abs().max()),
          'mae': float((predictions - labels).abs().mean())}
if metric.gate_mode != 'none':
    report['gates'] = metric.gate_diagnostics()
for level in (5, 7):
    limit = (level - 1) // 2
    report['acc' + str(level)] = float(np.mean(
        np.round(np.clip(predictions.numpy(), -limit, limit)) ==
        np.round(np.clip(labels.numpy(), -limit, limit))))
if args.diagnose_train:
    config = get_config(hp.dataset, 'train', hp.batch_size)
    if hp.data_path:
        config.dataset_dir = config.data_dir = Path(hp.data_path).resolve() / hp.dataset.upper()
    train_loader = get_loader(hp, config, shuffle=False)
    qs, ys, modalities = [], [], []
    with torch.no_grad():
        for batch in train_loader:
            text, visual, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
            _, ct, cv, ca = model(text.cuda(), visual.cuda(), audio.cuda(), vlens, alens,
                                 tokens.cuda(), types.cuda(), mask.cuda())
            q, _ = metric.assignments(torch.cat([ct, cv, ca]))
            qs.append(q.cpu().numpy())
            ys.append(np.tile(y.cpu().numpy().reshape(-1), 3))
            modalities.append(np.repeat(np.arange(3), len(y)))
    q, y, modality = np.concatenate(qs), np.concatenate(ys), np.concatenate(modalities)
    for name, weights in [('weighted', q), ('argmax', np.eye(metric.max_clusters)[q.argmax(1)])]:
        report['train_' + name] = summarize_memberships(
            weights, y, modality, metric.routing_features(metric.centers).detach().cpu().numpy(),
            float(metric.routing_scale), metric.sentiments.detach().cpu().numpy())
    for name, value in metric.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
