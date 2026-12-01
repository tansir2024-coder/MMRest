"""Prepare first; train only with --execute. Empty cells remain null until complete."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--config', type=Path, default=ROOT / 'experiments/mosi_minimal.json')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--variants', nargs='+', default=['A', 'B', 'C'])
parser.add_argument('--seeds', nargs='+', type=int)
parser.add_argument('--execute', action='store_true')
parser.add_argument('--smoke', action='store_true')
args = parser.parse_args()
spec = json.loads(args.config.read_text(encoding='utf-8'))
seeds = args.seeds or spec['seeds']
if len(set(seeds)) != len(seeds):
    parser.error('Seeds must be unique')
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
plan = {'smoke_only': args.smoke, 'seeds': seeds, 'runs': [], 'summary': {}}
for variant in args.variants:
    if variant not in spec['variants']:
        parser.error('Unknown variant: ' + variant)
    for seed in seeds:
        config = dict(spec['base'], **spec['variants'][variant])
        config.update(seed=seed, run_dir=str(out / variant / str(seed)))
        if args.smoke:
            config.update(num_epochs=2, max_train_batches=3, max_eval_batches=1, update_batch=2)
        command = [sys.executable, '-u', str(ROOT / 'src/main.py')]
        for key, value in config.items():
            command += ['--' + key, str(value)]
        plan['runs'].append({'variant': variant, 'seed': seed, 'config': config,
                             'command': command, 'status': 'pending', 'metrics': None})


def save():
    for variant in args.variants:
        rows = [r for r in plan['runs'] if r['variant'] == variant]
        done = [r for r in rows if r['status'] == 'passed']
        summary = {'completed': len(done), 'planned': len(rows), 'mean': None, 'std_sample_ddof1': None}
        if len(done) == len(rows):
            metrics = done[0]['metrics']
            summary['mean'] = {k: statistics.mean(float(r['metrics'][k]) for r in done) for k in metrics}
            if len(done) > 1:
                summary['std_sample_ddof1'] = {k: statistics.stdev(float(r['metrics'][k]) for r in done) for k in metrics}
        plan['summary'][variant] = summary
    (out / 'plan-results.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')


save()
if args.execute:
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for row in plan['runs']:
        parent = Path(row['config']['run_dir']).parent
        parent.mkdir(parents=True, exist_ok=True)
        with (parent / (str(row['seed']) + '-console.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(row['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row['status'] = 'failed' if result.returncode else 'passed'
        if not result.returncode:
            data = json.loads((Path(row['config']['run_dir']) / 'result.json').read_text(encoding='utf-8'))
            row['metrics'] = data['metrics']
        save()
        print(row['variant'], row['seed'], row['status'], flush=True)
        if result.returncode:
            sys.exit(result.returncode)
else:
    print('Prepared {} runs; no training started. See {}'.format(len(plan['runs']), out / 'plan-results.json'))
