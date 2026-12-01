"""Numerical checks for reductions, formula variants, accumulation and metrics."""
import argparse
import contextlib
import io
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from config import get_args
from PyMMLCNLoss import PyMMLCNLoss
from geometry import project_bias
from training_utils import average_accumulated_gradients
from checkpoint import restore_checkpoint
from utils.eval_metrics import eval_mosi

with patch.object(sys, 'argv', ['test', '--dataset', 'mosei', '--v1', '.65']):
    cfg = get_args()
assert (cfg.k, cfg.v1, cfg.v2, cfg.xi, cfg.alpha_, cfg.batch_size) == (10, .65, .5, 70., .7, 128)
with patch.object(sys, 'argv', ['test', '--contrast', 'False']):
    cfg = get_args()
assert not cfg.use_mmc and cfg.use_geometry and cfg.mmc_reduction == 'mean_n'

x = torch.tensor([-1., 1., 9., 11., 19., 21.]).view(-1, 1).requires_grad_()
y = torch.tensor([1., 1., 1., 1., -1., -1.])
for rule, expected_sum in [('cluster', 34.12), ('paper', 674.12)]:
    loss_and_grad = {}
    for reduction in ('mean_n', 'sum'):
        metric = PyMMLCNLoss(max_clusters=3, v1=.8, v2=1, xi=3, alpha_=1,
                             triplet_rule=rule, reduction=reduction)
        metric._kmeans_cpu = lambda *a, **kw: (np.array([0, 0, 1, 1, 2, 2]), np.array([[0.], [10.], [20.]], dtype=np.float32))
        loss = metric(x, y)
        torch.testing.assert_close(loss, torch.tensor(expected_sum / (6 if reduction == 'mean_n' else 1)), atol=1e-4, rtol=1e-5)
        loss_and_grad[reduction] = (loss, torch.autograd.grad(loss, (x, metric.M_0, metric.Delta_M)))
    for mean, total in zip(loss_and_grad['mean_n'][1], loss_and_grad['sum'][1]):
        torch.testing.assert_close(total, 6 * mean, atol=1e-4, rtol=1e-5)

u, v, M = torch.tensor([[1., 0.]]), torch.tensor([[0., 2.]]), torch.diag(torch.tensor([2., 1.]))
torch.testing.assert_close(project_bias(u, v, M, 'fig2'), torch.tensor([0.]))
torch.testing.assert_close(project_bias(u, v, M, 'eq20'), torch.tensor([1.]))
assert torch.isfinite(project_bias(u, torch.zeros_like(v), M)).all()

# Two windows: sizes 2+2, then 1. Compare SGD updates to each joined window.
w = torch.nn.Parameter(torch.tensor([.5]))
ref = torch.nn.Parameter(w.detach().clone())
opt, refopt = torch.optim.SGD([w], lr=.1), torch.optim.SGD([ref], lr=.1)
xs = [torch.tensor([1., 2.]), torch.tensor([3., 4.]), torch.tensor([5.])]
for window in [xs[:2], xs[2:]]:
    opt.zero_grad()
    for values in window:
        ((w * values).square().mean() * len(values)).backward()
    average_accumulated_gradients([w], sum(map(len, window)))
    opt.step()
    refopt.zero_grad()
    (ref * torch.cat(window)).square().mean().backward()
    refopt.step()
    torch.testing.assert_close(w, ref)

with contextlib.redirect_stdout(io.StringIO()):
    values = eval_mosi(torch.tensor([-4., 0., -.1, .5, 4.]), torch.tensor([-3., -1., 0., 1., 3.]))
for key, expected in {'mae': .72, 'mult_a7': .6, 'mult_a5': .6, 'acc2': .6,
                      'acc_2_non0': 1., 'f1': .6, 'f_score_non0': 1.}.items():
    assert abs(values[key] - expected) < 1e-6, (key, values[key])

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'old.pt'
    model = torch.nn.Linear(2, 1)
    torch.save(model.state_dict(), path)
    try:
        restore_checkpoint(path, model, PyMMLCNLoss(), torch.device('cpu'))
    except ValueError as error:
        assert 'missing MMC' in str(error)
    else:
        raise AssertionError('Legacy network-only checkpoint was silently accepted')
print('PASS: dataset defaults, float CLI, switches, MMC terms/reductions/gradients, projections, accumulation tail, metrics and legacy rejection')
