"""Frozen matched study: three reused exploratory cells, six new replications."""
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
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'src').rglob('*.py')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT/'experiments/mosi_adaptive_k_multiseed.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume_plan', action='store_true', help='continue pending cells after inspecting any interrupted state')
    args = parser.parse_args()
    output, spec = args.output.resolve(), read(args.config)
    plan_path = output/'plan.json'
    if args.resume_plan:
        plan = read(plan_path)
        assert plan['spec'] == spec and plan['source_sha256'] == hashes()
        assert all(r['status'] in ('pending', 'passed') for r in plan['runs']), 'Inspect interrupted/failed cells before resuming'
    else:
        # Six new best/last pairs plus one atomic-save working file and margin.
        largest = max((ROOT/p/'best.pt').stat().st_size for p in spec['reuse_1111'].values())
        required = (2 * len(spec['new_seeds']) * len(spec['variants']) + 1) * largest + 2 * 1024**3
        assert shutil.disk_usage(output.parent).free > required, 'Insufficient checkpoint space'
        output.mkdir(parents=True, exist_ok=False)
        plan = {'scope': spec['scope'], 'spec': spec, 'source_sha256': hashes(), 'runs': [],
                'required_free_bytes_estimate': required}
        for folder in ('src', 'scripts'):
            for path in (ROOT/folder).rglob('*.py'):
                target = output/'source-snapshot'/path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        for seed in spec['seeds']:
            for variant, options in spec['variants'].items():
                reused = seed == 1111
                run = ROOT/spec['reuse_1111'][variant] if reused else output/variant/str(seed)
                requested = dict(spec['base'], **options, seed=seed, run_dir=str(run))
                if reused:
                    saved = read(run/'config.json')
                    assert all(saved.get(k) == v for k,v in requested.items() if k != 'save_last_checkpoint'), (variant,seed)
                    requested['save_last_checkpoint'] = saved.get('save_last_checkpoint', False)
                    assert read(run/'result.json')['metrics_split'] == 'validation'
                roles = ['best', 'last'] if requested['save_last_checkpoint'] else ['best']
                plan['runs'].append({'variant':variant, 'seed':seed, 'reused':reused, 'run_dir':str(run),
                                     'config':requested, 'status':'pending',
                                     'reload_reports':{role:str(output/'reload'/variant/str(seed)/(role+'.json')) for role in roles}})

    def save():
        tmp = plan_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(plan, indent=2), encoding='utf-8')
        os.replace(tmp,plan_path)

    save()
    if not args.execute:
        print('Prepared three reused and six new cells; no training started.')
        return
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for row in plan['runs']:
        if row['status'] == 'passed':
            continue
        assert row['status'] == 'pending' and plan['source_sha256'] == hashes()
        run = Path(row['run_dir'])
        log_dir = output/'console'/row['variant']/str(row['seed'])
        log_dir.mkdir(parents=True, exist_ok=True)
        if not row['reused']:
            row['status'] = 'training'
            save()
            command = [sys.executable, '-u', str(ROOT/'src/main.py')]
            for key,value in row['config'].items():
                command += ['--'+key, str(value)]
            with (log_dir/'train.log').open('w',encoding='utf-8') as log:
                result = subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                row['status'] = 'failed_training'
                save()
                raise SystemExit(result.returncode)
        for role,path in row['reload_reports'].items():
            row['status'] = 'reloading_'+role
            save()
            command = [sys.executable,str(ROOT/'scripts/verify_prototype_validation.py'),
                       '--checkpoint',str(run/(role+'.pt')),'--output',path,'--diagnose_train']
            with (log_dir/('reload-'+role+'.log')).open('w',encoding='utf-8') as log:
                result = subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                row['status'] = 'failed_reload_'+role
                save()
                raise SystemExit(result.returncode)
        metrics = read(run/'result.json')
        assert metrics['stats']['test_batches'] == 0 and metrics['metrics_split'] == 'validation'
        row['metrics'],row['status'] = metrics['metrics'],'passed'
        save()
        print(row['variant'],row['seed'],'passed',flush=True)


if __name__ == '__main__':
    main()
