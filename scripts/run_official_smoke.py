"""Historical observer, now running current source; not an untouched official baseline."""
import json
import os
import runpy
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'runs' / ('observed-smoke-' + str(time.time_ns()))
sys.path.insert(0, str(ROOT / 'src'))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
from model import MMRest
from PyMMLCNLoss import PyMMLCNLoss
from optimizers import PSDAdam

started = time.time()
stats = {'train_forward_batches': 0, 'eval_forward_batches': 0,
         'train_geometry_batches': 0, 'eval_geometry_batches': 0,
         'mmc_batches': 0, 'main_optimizer_steps': 0, 'metric_optimizer_steps': 0,
         'batch_size': 64, 'epochs': 1}
original_forward = MMRest.forward
original_metric = PyMMLCNLoss.forward
original_main_step = torch.optim.Adam.step
original_metric_step = PSDAdam.step


def observe_main_step(self, *args, **kwargs):
    result = original_main_step(self, *args, **kwargs)
    stats['main_optimizer_steps'] += 1
    return result


def observe_metric_step(self, *args, **kwargs):
    result = original_metric_step(self, *args, **kwargs)
    stats['metric_optimizer_steps'] += 1
    return result


def observe_forward(self, *args, **kwargs):
    phase = 'train' if self.training else 'eval'
    # Match the actual official signature; do not correct positional arguments.
    metric = kwargs.get('c_sim_loss', args[9] if len(args) > 9 else None)
    has_geometry = metric is not None and getattr(metric, '_cached_K', 0) > 0
    output = original_forward(self, *args, **kwargs)
    if not torch.isfinite(output[0]).all():
        raise RuntimeError('Nonfinite predictions')
    stats[phase + '_forward_batches'] += 1
    stats[phase + '_geometry_batches'] += int(has_geometry)
    batch = stats[phase + '_forward_batches']
    if batch == 1 or batch % 5 == 0:
        print('[smoke] {} batch={} geometry={} elapsed={:.1f}s'.format(
            phase, batch, has_geometry, time.time() - started), flush=True)
    return output


def observe_metric(self, *args, **kwargs):
    loss = original_metric(self, *args, **kwargs)
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite MMC loss')
    stats['mmc_batches'] += 1
    stats['last_mmc_loss'] = float(loss.detach())
    return loss


MMRest.forward = observe_forward
PyMMLCNLoss.forward = observe_metric
torch.optim.Adam.step = observe_main_step
PSDAdam.step = observe_metric_step
torch.cuda.reset_peak_memory_stats()
sys.argv = ['src/main.py', '--dataset', 'mosi', '--batch_size', '64', '--num_epochs', '1', '--seed', '1111', '--run_dir', str(out)]
try:
    runpy.run_path(str(ROOT / 'src/main.py'), run_name='__main__')
    stats['status'] = 'passed'
except Exception as exc:
    stats['status'] = 'failed'
    stats['error'] = '{}: {}'.format(type(exc).__name__, exc)
    raise
finally:
    stats['elapsed_seconds'] = round(time.time() - started, 2)
    stats['peak_cuda_allocated_mib'] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    stats['peak_cuda_reserved_mib'] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'latest.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print('[smoke] ' + json.dumps(stats), flush=True)
