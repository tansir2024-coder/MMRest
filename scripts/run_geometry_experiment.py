"""Full MOSI run with observation only; keep official training/selection defaults."""
import json
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT / 'src'))
import torch
from model import MMRest

stats = {'train_batches': 0, 'eval_batches': 0, 'eval_with_metric_cache': 0}
forward = MMRest.forward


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
            '--num_epochs', '200', '--patience', '10', '--seed', '1111']
stats['command_arguments'] = sys.argv[:]
started = time.time()
torch.cuda.reset_peak_memory_stats()
try:
    runpy.run_path(str(ROOT / 'src/main.py'), run_name='__main__')
    stats['status'] = 'passed'
except Exception as error:
    stats['status'] = 'failed'
    stats['error'] = repr(error)
    raise
finally:
    stats['seconds'] = time.time() - started
    stats['peak_cuda_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
    out = ROOT / 'runs/mosi-geometry'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'run.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print('[geometry experiment] ' + json.dumps(stats), flush=True)
