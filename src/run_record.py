"""Small, explicit experiment records; no external publication."""
import hashlib
import json
import subprocess
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else str(x)), encoding='utf-8')


def record_config(args):
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k != 'word2id'}
    write_json(run / 'config.json', config)
    write_json(run / 'environment.json', {'python': sys.version, 'torch': torch.__version__,
               'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
               'cudnn_deterministic': torch.backends.cudnn.deterministic,
               'requirements_lock_sha256': hashlib.sha256((ROOT / 'requirements-lock.txt').read_bytes()).hexdigest()})
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(['git', 'diff', 'HEAD', '--', 'src', 'scripts'], cwd=ROOT)
    (run / 'source.patch').write_bytes(diff)
    write_json(run / 'source.json', {'commit': commit, 'dirty_tracked_code': bool(diff),
               'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for directory in ('src', 'scripts') for p in (ROOT / directory).rglob('*.py')}})
