"""Complete MMRest snapshots, including the independent metric and cluster cache."""
import os
import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, model, metric, args, epoch, optimizer_main,
                    optimizer_metric, scheduler, selection, predictions, truths):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'format_version': 1,
        'model': model.state_dict(),
        'metric': metric.state_dict(),
        'metric_config': {key: getattr(metric, key) for key in
                          ('v1', 'v2', 'alpha_', 'beta', 'max_clusters',
                           'max_pairs_per_cluster', 'random_state', 'xi', 'triplet_rule')},
        'feature_dim': metric._feat_dim,
        'clusters': {'centers': np.array(metric._cached_centers, copy=True),
                     'count': metric._cached_K,
                     'bins': list(metric._cached_centers_bins)},
        'config': {key: value for key, value in vars(args).items() if key != 'word2id'},
        'epoch': epoch,
        'selection': selection,
        'optimizer_main': optimizer_main.state_dict(),
        'optimizer_metric': optimizer_metric.state_dict(),
        'scheduler': scheduler.state_dict(),
        'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()},
        'reference_test_predictions': None if predictions is None else predictions.detach().cpu(),
        'reference_test_truths': None if truths is None else truths.detach().cpu(),
    }
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore_checkpoint(path, model, metric, device, optimizer_main=None,
                       optimizer_metric=None, scheduler=None, restore_rng=False):
    # Only load trusted local training artifacts.
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('format_version') != 1:
        raise ValueError('Expected a complete MMRest checkpoint, not a legacy model-only file')
    for key, value in payload['metric_config'].items():
        setattr(metric, key, value)
    metric.triplet_rule = payload['metric_config'].get('triplet_rule', 'cluster')
    metric._ensure_params(payload['feature_dim'], device)
    # Official forward registers this Parameter alias on its first call.
    # A fresh metric has not run forward yet, so create it before strict loading.
    if '_M_0' in payload['metric']:
        metric._M_0 = metric.M_0
    metric.load_state_dict(payload['metric'])
    metric._cached_centers = payload['clusters']['centers'].copy()
    metric._cached_K = payload['clusters']['count']
    metric._cached_centers_bins = list(payload['clusters']['bins'])
    metric._M_0 = metric.M_0
    model.load_state_dict(payload['model'])
    model.to(device)
    for target, key in [(optimizer_main, 'optimizer_main'),
                        (optimizer_metric, 'optimizer_metric'), (scheduler, 'scheduler')]:
        if target is not None:
            target.load_state_dict(payload[key])
    if restore_rng:
        random.setstate(payload['rng']['python'])
        np.random.set_state(payload['rng']['numpy'])
        torch.set_rng_state(payload['rng']['torch'])
        torch.cuda.set_rng_state_all(payload['rng']['cuda'])
    return payload
