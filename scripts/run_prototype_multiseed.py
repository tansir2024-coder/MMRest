"""Frozen twelve-cell validation study; reuse four existing seed-1111 artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def hashes():
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (ROOT / 'src').rglob('*.py')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/mosi_prototype_multiseed.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume_plan', action='store_true', help='continue pending rows after an external interruption')
    args = parser.parse_args()
    output = args.output.resolve()
    spec = read(args.config)
    plan_path = output / 'plan.json'
    if args.resume_plan:
        plan = read(plan_path)
        assert plan['spec'] == spec and plan['source_sha256'] == hashes()
        assert all(row['status'] not in ('training', 'reloading') for row in plan['runs']), 'Inspect interrupted rows before resuming'
    else:
        output.mkdir(parents=True, exist_ok=False)
        plan = {'scope': 'validation_only', 'spec': spec, 'source_sha256': hashes(), 'runs': []}
        # Keep exact local source, including currently uncommitted prototype code.
        for folder in ('src', 'scripts'):
            for path in (ROOT / folder).rglob('*.py'):
                target = output / 'source-snapshot' / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        for seed in spec['seeds']:
            for variant, options in spec['variants'].items():
                reused = seed == 1111
                run = ROOT / spec['reuse_1111'][variant] if reused else output / variant / str(seed)
                config = dict(spec['base'], **options, seed=seed, run_dir=str(run))
                if reused:
                    saved = read(run / 'config.json')
                    saved.setdefault('prototype_route_norm', 'none')
                    assert all(saved[key] == value for key, value in config.items()), (variant, seed)
                    assert read(run / 'result.json')['metrics_split'] == 'validation'
                plan['runs'].append({'variant': variant, 'seed': seed, 'reused': reused,
                                     'run_dir': str(run), 'config': config, 'status': 'pending',
                                     'reload_report': str(output / 'reload' / variant / (str(seed) + '.json'))})

    def save():
        temporary = plan_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(plan, indent=2), encoding='utf-8')
        os.replace(temporary, plan_path)

    save()
    if not args.execute:
        print('Prepared 12 cells: 4 reused and 8 new; no training started.')
        return
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for row in plan['runs']:
        if row['status'] == 'passed':
            continue
        assert row['status'] == 'pending', 'Inspect failed rows instead of silently retrying'
        assert plan['source_sha256'] == hashes(), 'Training source changed during this frozen study'
        run = Path(row['run_dir'])
        log_dir = output / 'console' / row['variant']
        log_dir.mkdir(parents=True, exist_ok=True)
        if not row['reused']:
            row['status'] = 'training'
            save()
            command = [sys.executable, '-u', str(ROOT / 'src/main.py')]
            for key, value in row['config'].items():
                command += ['--' + key, str(value)]
            with (log_dir / (str(row['seed']) + '-train.log')).open('w', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                row['status'] = 'failed_training'
                save()
                raise SystemExit(result.returncode)
        row['status'] = 'reloading'
        save()
        command = [sys.executable, str(ROOT / 'scripts/verify_prototype_validation.py'),
                   '--checkpoint', str(run / 'best.pt'), '--output', row['reload_report'], '--diagnose_train']
        with (log_dir / (str(row['seed']) + '-reload.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row['status'] = 'passed' if result.returncode == 0 else 'failed_reload'
        if result.returncode == 0:
            metrics = read(run / 'result.json')
            assert metrics['stats']['test_batches'] == 0 and metrics['metrics_split'] == 'validation'
            row['metrics'] = metrics['metrics']
        save()
        print(row['variant'], row['seed'], row['status'], flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
