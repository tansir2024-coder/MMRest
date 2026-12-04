"""Fixed C checkpoints, validation only, gamma=.05 versus geometry disabled."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def summarize(y, base, on, eps=1e-7):
    y, base, on = [np.asarray(a, dtype=np.float64).reshape(-1) for a in (y, base, on)]
    assert len(y) == len(base) == len(on) and len(y) > 0
    assert all(np.isfinite(a).all() for a in (y, base, on))
    delta, residual = on - base, y - base
    change = np.abs(on - y) - np.abs(base - y)
    active = (np.abs(delta) > eps) & (np.abs(residual) > eps)
    aligned = active & (delta * residual > 0)
    opposed = active & (delta * residual < 0)
    report = {'samples': len(y), 'mae_off': float(np.abs(base-y).mean()),
              'mae_on': float(np.abs(on-y).mean()), 'mae_change_on_minus_off': float(change.mean()),
              'absolute_error_reduced': int((change < -eps).sum()),
              'absolute_error_increased': int((change > eps).sum()),
              'absolute_error_unchanged': int((np.abs(change) <= eps).sum()),
              'mean_signed_prediction_shift': float(delta.mean()),
              'mean_absolute_prediction_shift': float(np.abs(delta).mean()),
              'direction': {'definition': 'delta=prediction_on-base; desired correction=y-base; aligned iff product>0',
                            'tolerance': eps, 'eligible': int(active.sum()),
                            'aligned': int(aligned.sum()), 'opposed': int(opposed.sum()),
                            'aligned_fraction': float(aligned.sum()/active.sum()) if active.any() else None,
                            'zero_shift': int((np.abs(delta)<=eps).sum()),
                            'base_already_exact': int((np.abs(residual)<=eps).sum()),
                            'aligned_but_error_increased': int((aligned & (change > eps)).sum())}}
    for n, limit in [(5, 2), (7, 3)]:
        truth, before, after = [np.round(np.clip(a, -limit, limit)) for a in (y, base, on)]
        correct_before, correct_after = before == truth, after == truth
        corrected = int((~correct_before & correct_after).sum())
        harmed = int((correct_before & ~correct_after).sum())
        report['acc'+str(n)] = {'off': float(correct_before.mean()), 'on': float(correct_after.mean()),
                               'corrected': corrected, 'new_errors': harmed, 'net_corrected': corrected-harmed,
                               'both_correct': int((correct_before & correct_after).sum()),
                               'both_wrong': int((~correct_before & ~correct_after).sum())}
    return report


def state_hash(model, metric):
    digest = hashlib.sha256()
    for prefix, module in [('model', model), ('metric', metric)]:
        for name, tensor in module.state_dict().items():
            digest.update((prefix + name).encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    digest.update(metric._cached_centers.tobytes())
    digest.update(json.dumps([metric._cached_K, list(metric._cached_centers_bins)]).encode())
    return digest.hexdigest()


def worker(path, output):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT / 'src'))
    from config import get_config
    from data_loader import get_loader
    from model import MMRest
    from PyMMLCNLoss import PyMMLCNLoss
    from checkpoint import restore_checkpoint

    payload = torch.load(path, map_location='cpu', weights_only=False)
    hp = SimpleNamespace(**payload['config'])
    hp.word2id = None
    assert hp.dataset == 'mosi' and hp.use_mmc and hp.use_geometry and hp.gamma == .05
    assert hp.triplet_rule == 'cluster' and hp.mmc_reduction == 'mean_n' and hp.projection == 'fig2'
    assert hp.max_eval_batches == hp.max_train_batches == 0
    assert payload['selection']['rule'] == 'validation'
    epoch, selected_mae = payload['epoch'], payload['selection']['best_valid']
    metric_config = payload['metric_config']
    del payload
    torch.cuda.set_device(0)
    torch.manual_seed(hp.seed)
    torch.cuda.manual_seed_all(hp.seed)
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config = get_config('mosi', 'valid', hp.batch_size)
    if hp.data_path:
        config.dataset_dir = config.data_dir = Path(hp.data_path).resolve() / 'MOSI'
    loader = get_loader(hp, config, shuffle=False)
    model = MMRest(hp).cuda().eval()
    metric = PyMMLCNLoss(**metric_config).cuda().eval()
    payload = restore_checkpoint(path, model, metric, torch.device('cuda:0'))
    del payload
    assert metric._cached_K > 0
    # Fail immediately if a future edit accidentally invokes clustering/loss.
    def forbid_metric_forward(*args):
        raise AssertionError('Validation diagnostic must never update MMC/cluster state')
    hook = metric.register_forward_pre_hook(forbid_metric_forward)
    before_hash = state_hash(model, metric)
    records = []
    with torch.no_grad():
        for batch in loader:
            text, vision, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
            inputs = (text.cuda(), vision.cuda(), audio.cuda(), vlens, alens, tokens.cuda(), types.cuda(), mask.cuda())
            model.hp.use_geometry = False
            base = model(*inputs, c_sim_loss=metric)[0]
            assert not model.geometry_executed
            model.hp.use_geometry = True
            on = model(*inputs, c_sim_loss=metric)[0]
            assert model.geometry_executed
            bias = model.last_geometry_bias
            torch.testing.assert_close(on, base + .05*bias, atol=1e-6, rtol=1e-6)
            values = [a.detach().cpu().view(-1).numpy() for a in [y, base, on, bias]]
            for i, (truth, b, o, raw_bias) in enumerate(zip(*values)):
                records.append({'id': str(ids[i]), 'y': float(truth), 'base': float(b),
                                'on': float(o), 'bias': float(raw_bias), 'gamma_bias': .05*float(raw_bias)})
    after_hash = state_hash(model, metric)
    assert before_hash == after_hash
    hook.remove()
    assert len(records) == len(loader.dataset)
    result = summarize([r['y'] for r in records], [r['base'] for r in records], [r['on'] for r in records])
    assert abs(result['mae_on'] - selected_mae) < 1e-6
    result.update(seed=hp.seed, checkpoint=str(path), epoch=epoch, split='valid', gamma=.05,
                  best_valid_mae_recorded=selected_mae, state_sha256_before=before_hash,
                  state_sha256_after=after_hash, state_unchanged=True, mmc_forward_calls=0,
                  cluster_count=metric._cached_K, status='passed', samples_detail=records)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(hp.seed, result['mae_off'], result['mae_on'], result['mae_change_on_minus_off'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs/mosi-abc-full/C')
    args = parser.parse_args()
    if args.checkpoint:
        worker(args.checkpoint, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    reports = []
    for seed in [1111, 2222, 3333]:
        output = args.output / (str(seed) + '.json')
        with (args.output / (str(seed) + '.log')).open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--checkpoint',
                            str(args.runs / str(seed) / 'best.pt'), '--output', str(output)],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        report = json.loads(output.read_text(encoding='utf-8'))
        reports.append(report)
        print('PASS', seed, 'MAE change', report['mae_change_on_minus_off'], flush=True)
    labels = [[(r['id'], r['y']) for r in item['samples_detail']] for item in reports]
    assert labels[0] == labels[1] == labels[2]
    summary = {'protocol': 'fixed C model, validation-only, gamma=.05 vs disabled; no retraining or gamma search',
               'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'seeds': [1111, 2222, 3333], 'runs': reports,
               'seed_mean': {key: statistics.mean(r[key] for r in reports) for key in
                             ['mae_off', 'mae_on', 'mae_change_on_minus_off']},
               'paired_mae_change_sample_std': statistics.stdev(r['mae_change_on_minus_off'] for r in reports),
               'limitation': 'Selected C checkpoints already used validation MAE with geometry on; diagnostic, not independent evidence of generalization or a B-vs-C training effect.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
