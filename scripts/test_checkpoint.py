"""Exercise full checkpoint restoration with real metric state and optimizers."""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from checkpoint import save_checkpoint, restore_checkpoint
from PyMMLCNLoss import PyMMLCNLoss
from optimizers import PSDAdam

torch.manual_seed(1111)
model = torch.nn.Linear(4, 1)
metric = PyMMLCNLoss(max_clusters=2)
metric._ensure_params(4, torch.device('cpu'))
main_opt = torch.optim.Adam(model.parameters(), lr=1e-4)
metric_opt = PSDAdam(metric.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(main_opt)
x = torch.randn(8, 4)
y = torch.linspace(-3, 3, 8)
loss = model(x).square().mean() + metric(x, y)
loss.backward()
main_opt.step()
metric_opt.step()
prediction = model(x).detach().clone()
expected_metric = {k: v.detach().clone() for k, v in metric.state_dict().items()}
centers = metric._cached_centers.copy()
bins = list(metric._cached_centers_bins)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'checkpoint.pt'
    save_checkpoint(path, model, metric, argparse.Namespace(seed=1111), 1,
                    main_opt, metric_opt, scheduler, {'best_mae': 1.0}, prediction, y)
    expected_random = torch.rand(3)
    with torch.no_grad():
        for p in list(model.parameters()) + list(metric.parameters()):
            p.zero_()
    metric._cached_centers[:] = 0
    metric._cached_centers_bins = []
    restore_checkpoint(path, model, metric, torch.device('cpu'), main_opt,
                       metric_opt, scheduler, restore_rng=True)
    torch.testing.assert_close(model(x), prediction, rtol=0, atol=0)
    for k, v in metric.state_dict().items():
        torch.testing.assert_close(v, expected_metric[k], rtol=0, atol=0)
    np.testing.assert_array_equal(metric._cached_centers, centers)
    assert metric._cached_centers_bins == bins and metric._M_0 is metric.M_0
    torch.testing.assert_close(torch.rand(3), expected_random, rtol=0, atol=0)
    assert main_opt.state and metric_opt.state
    fresh_model = torch.nn.Linear(4, 1)
    fresh_metric = PyMMLCNLoss(max_clusters=2)
    restore_checkpoint(path, fresh_model, fresh_metric, torch.device('cpu'))
    torch.testing.assert_close(fresh_model(x), prediction, rtol=0, atol=0)
    for k, v in fresh_metric.state_dict().items():
        torch.testing.assert_close(v, expected_metric[k], rtol=0, atol=0)
    assert fresh_metric._M_0 is fresh_metric.M_0
    metric.triplet_rule = 'paper'
    save_checkpoint(path, model, metric, argparse.Namespace(seed=1111), 1,
                    main_opt, metric_opt, scheduler, {'rule': 'validation'}, None, None)
    payload = restore_checkpoint(path, fresh_model, fresh_metric, torch.device('cpu'))
    assert payload['reference_test_predictions'] is None
    assert payload['reference_test_truths'] is None
    assert fresh_metric.triplet_rule == 'paper'
    # Old checkpoints predate this option and always used cluster assignments.
    del payload['metric_config']['triplet_rule']
    torch.save(payload, path)
    restore_checkpoint(path, fresh_model, fresh_metric, torch.device('cpu'))
    assert fresh_metric.triplet_rule == 'cluster'
print('PASS: predictions, metrics, cluster cache, optimizer state and RNG restoration')
