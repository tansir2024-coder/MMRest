"""Freeze pilot source/config before training; independently reload every cell."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / 'src').rglob('*.py')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/mosi_adaptive_k_pilot.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    spec = json.loads(args.config.read_text(encoding='utf-8'))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan = {'scope': spec['scope'], 'spec': spec, 'source_sha256': hashes(), 'runs': []}
    for folder in ('src', 'scripts'):
        for path in (ROOT / folder).rglob('*.py'):
            target = output / 'source-snapshot' / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for seed in spec['seeds']:
        for variant, options in spec['variants'].items():
            run = output / variant / str(seed)
            config = dict(spec['base'], **options, seed=seed, run_dir=str(run))
            assert config['skip_test'] and config['selection_rule'] == 'validation'
            plan['runs'].append({'variant': variant, 'seed': seed, 'config': config,
                                 'run_dir': str(run), 'status': 'pending',
                                 'reload_report': str(output / 'reload' / (variant + '-' + str(seed) + '.json'))})

    def save():
        tmp = output / 'plan.tmp'
        tmp.write_text(json.dumps(plan, indent=2), encoding='utf-8')
        os.replace(tmp, output / 'plan.json')

    save()
    if not args.execute:
        print('Prepared pilot; training not started.')
        return
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for row in plan['runs']:
        assert plan['source_sha256'] == hashes(), 'Source changed during frozen pilot'
        run = Path(row['run_dir'])
        log_dir = output / 'console' / row['variant']
        log_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', str(ROOT / 'src/main.py')]
        for key, value in row['config'].items():
            command += ['--' + key, str(value)]
        row['status'] = 'training'
        save()
        with (log_dir / 'train.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            row['status'] = 'failed_training'
            save()
            raise SystemExit(result.returncode)
        row['status'] = 'reloading'
        save()
        command = [sys.executable, str(ROOT / 'scripts/verify_prototype_validation.py'),
                   '--checkpoint', str(run / 'best.pt'), '--output', row['reload_report'], '--diagnose_train']
        with (log_dir / 'reload.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row['status'] = 'passed' if result.returncode == 0 else 'failed_reload'
        if result.returncode == 0 and row['config'].get('save_last_checkpoint', False):
            row['status'] = 'reloading_last'
            row['last_reload_report'] = str(output / 'reload' / (row['variant'] + '-' + str(row['seed']) + '-last.json'))
            save()
            command = [sys.executable, str(ROOT / 'scripts/verify_prototype_validation.py'),
                       '--checkpoint', str(run / 'last.pt'), '--output', row['last_reload_report'], '--diagnose_train']
            with (log_dir / 'reload-last.log').open('w', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            row['status'] = 'passed' if result.returncode == 0 else 'failed_last_reload'
        if result.returncode == 0:
            metrics = json.loads((run / 'result.json').read_text(encoding='utf-8'))
            assert metrics['stats']['test_batches'] == 0 and metrics['metrics_split'] == 'validation'
            row['metrics'] = metrics['metrics']
        save()
        print(row['variant'], row['seed'], row['status'], flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
