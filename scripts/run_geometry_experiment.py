"""Observe a full MOSI run under an explicitly selected evaluation protocol."""
import json
import argparse
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--selection-rule', choices=['official_joint', 'validation'], default='official_joint')
parser.add_argument('--triplet-rule', choices=['cluster', 'paper'], default='cluster')
options = parser.parse_args()
os.chdir(ROOT)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT / 'src'))
import torch
from model import MMRest
import data_loader
from PyMMLCNLoss import PyMMLCNLoss

stats = {'train_batches': 0, 'eval_batches': 0, 'eval_with_metric_cache': 0,
         'loader_passes': {'train': 0, 'valid': 0, 'test': 0}}
forward = MMRest.forward
get_loader = data_loader.get_loader
metric_forward = PyMMLCNLoss.forward
stats['metric_batches'] = 0
stats['triplet_rule'] = options.triplet_rule


def observe_metric(self, *args, **kwargs):
    assert self.triplet_rule == options.triplet_rule
    loss = metric_forward(self, *args, **kwargs)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite MMC loss')
    stats['metric_batches'] += 1
    return loss


PyMMLCNLoss.forward = observe_metric


class ObservedLoader:
    def __init__(self, loader, mode):
        self.loader, self.mode = loader, mode

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        stats['loader_passes'][self.mode] += 1
        return iter(self.loader)


def observed_loader(hp, config, shuffle=True):
    return ObservedLoader(get_loader(hp, config, shuffle), config.mode)


data_loader.get_loader = observed_loader


def observe(self, *args, **kwargs):
    result = forward(self, *args, **kwargs)
    if not torch.isfinite(result[0]).all():
        raise RuntimeError('Nonfinite predictions')
    if self.training:
        stats['train_batches'] += 1
    else:
        stats['eval_batches'] += 1
        metric = kwargs.get('c_sim_loss', args[9] if len(args) > 9 else None)
        stats['eval_with_metric_cache'] += int(metric is not None and getattr(metric, '_cached_K', 0) > 0)
    return result


MMRest.forward = observe
sys.argv = ['src/main.py', '--dataset', 'mosi', '--batch_size', '64',
            '--num_epochs', '200', '--patience', '10', '--seed', '1111',
            '--selection_rule', options.selection_rule, '--triplet_rule', options.triplet_rule]
stats['command_arguments'] = sys.argv[:]
started = time.time()
torch.cuda.reset_peak_memory_stats()
try:
    runpy.run_path(str(ROOT / 'src/main.py'), run_name='__main__')
    if options.selection_rule == 'validation':
        assert stats['loader_passes']['test'] == 1, 'Test set must be evaluated only once'
    assert stats['eval_batches'] == stats['eval_with_metric_cache']
    assert stats['metric_batches'] == stats['train_batches']
    stats['status'] = 'passed'
except Exception as error:
    stats['status'] = 'failed'
    stats['error'] = repr(error)
    raise
finally:
    stats['seconds'] = time.time() - started
    stats['peak_cuda_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
    out = ROOT / ('runs/mosi-validation' if options.selection_rule == 'validation' else 'runs/mosi-geometry')
    if options.triplet_rule == 'paper':
        out = out.with_name(out.name + '-paper')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print('[geometry experiment] ' + json.dumps(stats), flush=True)
