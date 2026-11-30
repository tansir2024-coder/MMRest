"""Read-only, paired loss/gradient diagnostics on frozen training-set batches.

No optimizer steps. Both rules share features, centers, metrics and task output.
Gradients are at the MMC representation interface and metric parameters, before
clipping; they are not whole-network gradient norms or historical training traces.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT / 'src'))
from config import get_config
from data_loader import get_loader
from model import MMRest
from PyMMLCNLoss import PyMMLCNLoss
from checkpoint import restore_checkpoint


def gradients(loss, targets):
    values = (torch.autograd.grad(loss, targets, retain_graph=True, allow_unused=True)
              if loss.requires_grad else [None] * len(targets))
    flat = [(torch.zeros_like(t) if g is None else g).detach().reshape(-1)
            for t, g in zip(targets, values)]
    return {'features': torch.cat(flat[:3]), 'M0': flat[3], 'Delta': flat[4],
            'metrics': torch.cat(flat[3:])}


def norms(grads):
    return {k: v.norm().item() for k, v in grads.items()}


def add_gradients(parts):
    return {k: sum(p[k] for p in parts) for k in parts[0]}


def cosine(a, b):
    denominator = a.norm() * b.norm()
    return (a @ b / denominator).item() if denominator > 0 else None


def decompose(metric, feats, labels, rule):
    """Reconstruct actual reduction and pairing conventions, audit against forward."""
    X = feats.t()
    N, D = feats.shape
    bins = metric._label_bin(labels.detach().cpu().numpy())
    centers = torch.as_tensor(metric._cached_centers, device=feats.device).t()
    votes = metric._cached_centers_bins
    groups = metric._cached_assignments
    assigned = metric._cached_labels_per_sample
    K = len(votes)
    similar, dissimilar = metric._build_pairs(groups, bins, K)
    matrices = metric.M_0.unsqueeze(0) + metric.Delta_M[:K]
    eye = torch.eye(D, device=feats.device)
    intra, inter = feats.new_zeros(()), feats.new_zeros(())
    selected = torch.zeros((N, K, K), dtype=torch.bool, device=feats.device)
    stats = {'triplets': 0, 'active_triplets': 0, 'intra_hinges': 0,
             'active_intra_hinges': 0, 'similar_pairs': 0, 'dissimilar_pairs': 0,
             'positive_label_mismatches': 0, 'negative_same_label': 0}
    for i in range(K):
        Mi = matrices[i] + metric.beta * eye
        sums = []
        for pairs in (similar[i], dissimilar[i]):
            if len(pairs):
                p = torch.as_tensor(pairs[:, 0], device=feats.device)
                q = torch.as_tensor(pairs[:, 1], device=feats.device)
                difference = X[:, p] - X[:, q]
                sums.append((difference * (Mi @ difference)).sum())
            else:
                sums.append(feats.new_zeros(()))
        stats['similar_pairs'] += len(similar[i])
        stats['dissimilar_pairs'] += len(dissimilar[i])
        if len(similar[i]) or len(dissimilar[i]):
            hinge = sums[0] - sums[1] + metric.xi
            intra = intra + torch.relu(hinge)
            stats['intra_hinges'] += 1
            stats['active_intra_hinges'] += int(hinge.item() > 0)
        indices = np.flatnonzero(assigned == i if rule == 'cluster' else bins == votes[i])
        ni = torch.as_tensor(indices, device=feats.device)
        for j in range(K):
            if i == j or (rule == 'paper' and votes[i] == votes[j]) or not len(indices):
                continue
            Mj = matrices[j] + metric.beta * eye
            pos, neg = X[:, ni] - centers[:, i:i+1], X[:, ni] - centers[:, j:j+1]
            dp, dn = (pos * (Mi @ pos)).sum(0), (neg * (Mj @ neg)).sum(0)
            margin = metric.alpha_ * torch.norm(centers[:, i] - centers[:, j]).pow(2)
            hinge = -(dn - dp - margin)
            inter = inter + torch.relu(hinge).sum()
            selected[ni, i, j] = True
            stats['triplets'] += len(indices)
            stats['active_triplets'] += int((hinge > 0).sum())
            stats['positive_label_mismatches'] += int((bins[indices] != votes[i]).sum())
            stats['negative_same_label'] += int((bins[indices] == votes[j]).sum())
    regularizer = torch.norm(metric.M_0, p='fro').pow(2)
    return {'intra': intra, 'inter': inter, 'regularizer': regularizer}, stats, selected


def summarize(rows):
    result = {}
    for rule in ('cluster', 'paper'):
        data = [row['rules'][rule] for row in rows]
        counts = {k: sum(d['counts'][k] for d in data) for k in data[0]['counts']}
        result[rule] = {
            'counts': counts,
            'active_triplet_fraction': counts['active_triplets'] / counts['triplets'] if counts['triplets'] else None,
            'mean_positive_inter_hinge': sum(d['raw_loss']['inter'] for d in data) / counts['active_triplets'] if counts['active_triplets'] else None,
            'mean_raw_loss': {k: float(np.mean([d['raw_loss'][k] for d in data])) for k in data[0]['raw_loss']},
            'mean_effective_loss': {k: float(np.mean([d['effective_loss'][k] for d in data])) for k in data[0]['effective_loss']},
            'mean_effective_gradient_norm': {part: {group: float(np.mean([d['effective_gradient_norm'][part][group] for d in data]))
                                                    for group in ('features', 'M0', 'Delta', 'metrics')}
                                             for part in data[0]['effective_gradient_norm']},
            'mean_cosine_to_task': {group: float(np.mean([d['cosine_mmc_task'][group] for d in data
                                                         if d['cosine_mmc_task'][group] is not None]))
                                    for group in ('features', 'metrics')},
        }
    return result


def run_anchor(path, out):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    args = SimpleNamespace(**payload['config'])
    args.word2id = None
    metric_config, epoch = payload['metric_config'], payload['epoch']
    del payload
    gc.collect()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    loader = get_loader(args, get_config('mosi', 'train', 64), shuffle=False)
    model = MMRest(args).cuda().eval().requires_grad_(False)
    metric = PyMMLCNLoss(**metric_config).cuda().eval()
    payload = restore_checkpoint(path, model, metric, torch.device('cuda:0'))
    frozen_cache = payload['clusters']
    del payload
    gc.collect()
    metric_start = {k: v.detach().clone() for k, v in metric.state_dict().items()}
    model.clus_text.register_forward_hook(lambda m, a, y: y.detach().requires_grad_())
    for module in (model.visual_enc, model.acoustic_enc):
        module.register_forward_hook(lambda m, a, y: (y[0].detach().requires_grad_(), y[1]))
    original_kmeans = metric._kmeans_cpu
    rows, snapshots = [], []
    for batch_index, batch in enumerate(loader):
        text, vision, vlens, audio, alens, y, lengths, tokens, types, mask, ids = batch
        metric._cached_centers = frozen_cache['centers'].copy()
        metric._cached_K = frozen_cache['count']
        metric._cached_centers_bins = list(frozen_cache['bins'])
        preds, ft, fv, fa = model(text.cuda(), vision.cuda(), audio.cuda(), vlens, alens,
                                  tokens.cuda(), types.cuda(), mask.cuda(), c_sim_loss=metric)
        feats = torch.cat([ft, fv, fa], dim=0)
        labels = y.cuda().repeat(3, 1).view(-1)
        targets = (ft, fv, fa, metric.M_0, metric.Delta_M)
        task_loss = torch.nn.functional.l1_loss(preds, y.cuda())
        task_grads = gradients(task_loss, targets)
        assignments, centers = original_kmeans(feats.detach().cpu().numpy(), k=metric.max_clusters,
                                               random_state=metric.random_state)
        metric._kmeans_cpu = lambda *a, **kw: (assignments, centers)
        row = {'batch': batch_index, 'batch_size': len(y), 'representations': len(feats),
               'sample_ids_sha256': hashlib.sha256(repr(ids).encode()).hexdigest(),
               'rules': {}}
        masks = {}
        for rule in ('cluster', 'paper'):
            metric.triplet_rule = rule
            actual = metric(feats, labels)
            raw, counts, masks[rule] = decompose(metric, feats, labels, rule)
            factors = {'intra': 1.0, 'inter': metric.v1, 'regularizer': metric.v2}
            rebuilt = sum(raw[k] * factors[k] for k in raw) / len(feats)
            torch.testing.assert_close(rebuilt, actual, atol=1e-5, rtol=1e-4)
            actual_grads = gradients(actual, targets)
            rebuilt_grads = gradients(rebuilt, targets)
            gradient_errors = {}
            for group in actual_grads:
                torch.testing.assert_close(rebuilt_grads[group], actual_grads[group], atol=1e-5, rtol=1e-3)
                gradient_errors[group] = (rebuilt_grads[group] - actual_grads[group]).abs().max().item()
            raw_grads = {k: gradients(value, targets) for k, value in raw.items()}
            effective_grads = {k: {g: vector * (0.01 * factors[k] / len(feats)) for g, vector in grad.items()}
                               for k, grad in raw_grads.items()}
            effective_grads['mmc'] = add_gradients(list(effective_grads.values()))
            effective_grads['task'] = task_grads
            effective_grads['total'] = add_gradients([effective_grads['mmc'], task_grads])
            effective_loss = {k: raw[k].item() * 0.01 * factors[k] / len(feats) for k in raw}
            effective_loss['mmc'] = sum(effective_loss.values())
            effective_loss['task'] = task_loss.item()
            effective_loss['total'] = effective_loss['mmc'] + effective_loss['task']
            assert all(np.isfinite(v) for v in effective_loss.values())
            row['rules'][rule] = {'counts': counts, 'raw_loss': {k: v.item() for k, v in raw.items()},
                                  'mmc_reduced_before_eta': actual.item(), 'effective_loss': effective_loss,
                                  'raw_gradient_norm': {k: norms(v) for k, v in raw_grads.items()},
                                  'effective_gradient_norm': {k: norms(v) for k, v in effective_grads.items()},
                                  'cosine_mmc_task': {g: cosine(effective_grads['mmc'][g], task_grads[g]) for g in ('features', 'metrics')},
                                  'forward_reconstruction_error': abs(actual.item() - rebuilt.item()),
                                  'gradient_reconstruction_max_error': gradient_errors}
        row['triplet_overlap'] = int((masks['cluster'] & masks['paper']).sum())
        for part in ('intra', 'regularizer'):
            assert row['rules']['cluster']['raw_loss'][part] == row['rules']['paper']['raw_loss'][part]
        assert row['rules']['cluster']['effective_loss']['task'] == row['rules']['paper']['effective_loss']['task']
        row['centers'] = {'count': metric._cached_K, 'vote_bins': metric._cached_centers_bins,
                          'sizes': [len(c) for c in metric._cached_assignments]}
        rows.append(row)
        snapshots.append({'features_LVA': feats.detach().cpu(), 'labels': labels.detach().cpu(),
                          'predictions': preds.detach().cpu(), 'kmeans_assignments': assignments.copy(),
                          'centers': centers.copy(), 'task_gradients': {k: v.cpu() for k, v in task_grads.items()}})
        print('{} batch {}/{} passed'.format(path.stem, batch_index + 1, len(loader)), flush=True)
    for key, value in metric.state_dict().items():
        torch.testing.assert_close(value, metric_start[key], atol=0, rtol=0)
    assert len(rows) == 21 and sum(r['batch_size'] for r in rows) == 1284
    torch.save({'metric_config': metric_config, 'metric_state': {k: v.cpu() for k, v in metric_start.items()},
                'prediction_cache': frozen_cache, 'batches': snapshots}, out / (path.stem + '-fixed-inputs.pt'))
    result = {'checkpoint': str(path.relative_to(ROOT)), 'epoch': epoch, 'metric_config': metric_config,
              'full_batch_summary': summarize([r for r in rows if r['batch_size'] == 64]),
              'tail_batch_summary': summarize([r for r in rows if r['batch_size'] < 64]), 'batches': rows}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/triplet-diagnostics.json')
    options = parser.parse_args()
    out = ROOT / 'runs/triplet-diagnostics'
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    report = {'status': 'running', 'split': 'train', 'shuffle': False, 'model_mode': 'eval',
              'optimizer_steps': 0, 'eta': 0.01, 'gradient_scope': 'MMC features and metric parameters, pre-clipping',
              'summary_convention': 'Arithmetic mean across 20 full batches; final 4-sample batch reported separately',
              'anchors': {}}
    for name in ('mosi_validation_full.pt', 'mosi_validation_paper_full.pt'):
        report['anchors'][name] = run_anchor(ROOT / 'pre_trained_models' / name, out)
        gc.collect()
        torch.cuda.empty_cache()
    anchors = list(report['anchors'].values())
    assert [r['sample_ids_sha256'] for r in anchors[0]['batches']] == [r['sample_ids_sha256'] for r in anchors[1]['batches']]
    report['same_ordered_training_batches_across_anchors'] = True
    report['status'] = 'passed'
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print('PASS: all paired batches reconstruct actual forward losses and gradients; no parameter updates.')
